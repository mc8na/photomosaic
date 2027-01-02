import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import numpy as np
import photomosaic
from photomosaic import cli
from photomosaic import assignment


class T7CliTests(unittest.TestCase):
    def setUp(self):
        self.cache_directory = tempfile.TemporaryDirectory()
        previous = os.environ.get("PHOTOMOSAIC_CACHE_DIR")
        os.environ["PHOTOMOSAIC_CACHE_DIR"] = self.cache_directory.name
        self.addCleanup(self._restore_cache_environment, previous)
        self.addCleanup(self.cache_directory.cleanup)

    @staticmethod
    def _restore_cache_environment(previous):
        if previous is None:
            os.environ.pop("PHOTOMOSAIC_CACHE_DIR", None)
        else:
            os.environ["PHOTOMOSAIC_CACHE_DIR"] = previous

    def make_sources(self, root, colors=((20, 40, 60), (140, 80, 30), (90, 150, 200), (30, 180, 90))):
        sources = []
        for index, color in enumerate(colors):
            path = root / f"source-{index}.png"
            Image.new("RGB", (12, 8), color).save(path)
            sources.append(path)
        return sources

    def compare_arguments(self, sources, candidates, *options):
        arguments = ["compare", "--width", "8", "--height", "8",
                     "--tile-shape", "square", "--cell-limit", "1"]
        for candidate in candidates:
            arguments.extend(("--candidate", str(candidate)))
        arguments.extend(map(str, options))
        arguments.extend(map(str, sources))
        return cli._parser().parse_args(arguments)

    def test_matching_algorithm_defaults_and_sparse_parsing(self):
        score = cli._parser().parse_args([
            "score", "--target", "source.png", "--width", "8", "--height", "8", "source.png",
        ])
        self.assertEqual(score.matching_algorithm, "exact")
        self.assertEqual(score.source_reuse_limit, "one")
        self.assertEqual(score.sparse_candidate_count, 20)
        self.assertEqual(score.sparse_fallback, "greedy_swaps")
        self.assertEqual(score.descriptor_mode, "4x4")
        self.assertEqual(score.image_mode, "full_color")

        sparse = cli._parser().parse_args([
            "compare", "--candidate", "target.png", "--width", "8", "--height", "8",
            "--matching-algorithm", "sparse", "--source-reuse-limit", "one",
            "--swap-iteration-limit", "25", "--sparse-candidate-count", "30",
            "--sparse-fallback", "none", "--descriptor-mode", "4x4",
            "--image-mode", "full_color", "--blend", "0", "target.png", "source.png",
        ])
        self.assertEqual(sparse.matching_algorithm, "sparse")
        self.assertEqual(sparse.source_reuse_limit, "one")
        self.assertEqual(sparse.swap_iteration_limit, 25)
        self.assertEqual(sparse.sparse_candidate_count, 30)
        self.assertEqual(sparse.sparse_fallback, "none")
        self.assertEqual(sparse.descriptor_mode, "4x4")
        self.assertEqual(sparse.image_mode, "full_color")

    def test_ranked_grayscale_options_and_early_validation(self):
        for command, target_option in (("score", "--target"), ("compare", "--candidate")):
            args = cli._parser().parse_args([
                command, target_option, "target.png", "--width", "8", "--height", "8",
                "--matching-algorithm", "ranked_grayscale", "--ranked-candidate-window", "7",
                "target.png",
            ])
            self.assertEqual(args.ranked_candidate_window, 7)
            with self.assertRaisesRegex(ValueError, "requires --image-mode grayscale"):
                cli._run(args)
            args.image_mode = "grayscale"
            args.blend = 0.1
            with self.assertRaisesRegex(ValueError, "requires --blend 0"):
                cli._run(args)
            args.blend = 0
            args.descriptor_mode = "multiscale"
            with self.assertRaisesRegex(ValueError, "requires --descriptor-mode 4x4"):
                cli._run(args)
            args.descriptor_mode = "4x4"
            for window in (0, 257):
                args.ranked_candidate_window = window
                with self.assertRaisesRegex(ValueError, "--ranked-candidate-window must be between"):
                    cli._run(args)

    def test_sparse_settings_propagate_to_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            original = cli.build_preview_data_from_items
            captured = {}

            def capture(layout, target_id, target, eligible, settings, **kwargs):
                captured.update(
                    matching_algorithm=settings.matching_algorithm,
                    source_reuse_limit=settings.source_reuse_limit,
                    swap_iteration_limit=settings.swap_iteration_limit,
                    sparse_candidate_count=settings.sparse_candidate_count,
                    sparse_fallback=settings.sparse_fallback,
                    descriptor_mode=settings.descriptor_mode,
                    image_mode=settings.image_mode,
                    blend_strength=settings.blend_strength,
                )
                return original(layout, target_id, target, eligible, settings, **kwargs)

            arguments = ["score", "--target", str(sources[0]), "--width", "8", "--height", "8",
                         "--matching-algorithm", "sparse", "--source-reuse-limit", "one",
                         "--swap-iteration-limit", "25", "--sparse-candidate-count", "30",
                         "--sparse-fallback", "none", "--descriptor-mode", "4x4",
                         "--image-mode", "grayscale", "--blend", "0", *map(str, sources)]
            with patch.object(cli, "build_preview_data_from_items", side_effect=capture):
                cli._run(cli._parser().parse_args(arguments))

            self.assertEqual(captured, {
                "matching_algorithm": "sparse",
                "source_reuse_limit": "one",
                "swap_iteration_limit": 25,
                "sparse_candidate_count": 30,
                "sparse_fallback": "none",
                "descriptor_mode": "4x4",
                "image_mode": "grayscale",
                "blend_strength": 0.0,
            })

    def test_synthetic_workflow_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root, ((20, 40, 60), (140, 80, 30), (90, 150, 200)))
            originals = {path: path.read_bytes() for path in sources}

            def run(*arguments):
                completed = subprocess.run(
                    [sys.executable, "-m", "photomosaic", *map(str, arguments), *map(str, sources)],
                    capture_output=True, text=True, env=os.environ.copy(), check=True,
                )
                return json.loads(completed.stdout)

            inventory = run("import")
            self.assertEqual(inventory["usable_count"], 3)
            preview = root / "preview.png"
            output = root / "print.png"
            candidates = []
            for candidate in sources:
                candidates.extend(("--candidate", candidate))
            scored = run("compare", "--width", 24, "--height", 16, "--cell-limit", 2,
                         *candidates, "--target", sources[0], "--preview", preview,
                         "--compression-level", 2)
            result = run("compare", "--width", 24, "--height", 16, "--cell-limit", 2,
                         *candidates, "--target", sources[0], "--output", output,
                         "--compression-level", 2,
                         "--expected-job-id", scored["job_id"], "--approve-grid-mismatch")
            self.assertTrue(result["assignment_id"])
            self.assertEqual(scored["preview"]["assignment_id"], result["assignment_id"])
            self.assertEqual(scored["job_id"], result["job_id"])
            self.assertEqual(result["render"]["assignment_id"], result["assignment_id"])
            self.assertEqual(result["render"]["compression_level"], 2)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["results"]), 3)
            self.assertEqual(result["chosen_target_id"], scored["chosen_target_id"])
            self.assertEqual(result["rmse_warning_threshold"], cli.PROVISIONAL_RMSE_WARNING_THRESHOLD)
            self.assertEqual(result["rmse_warning_state"], "provisional")
            with Image.open(output) as image:
                self.assertEqual(image.size, (24, 16))
                self.assertEqual(image.info.get("srgb"), 0)
            with Image.open(preview) as image:
                self.assertEqual(image.format, "PNG")
            self.assertEqual(originals, {path: path.read_bytes() for path in sources})

    def test_clear_cache_command_removes_persistent_entries(self):
        cache = photomosaic.PrivateAnalysisCache(
            persistent_root=photomosaic.default_persistent_cache_dir(),
            storage_limit=1024 * 1024,
        )
        self.assertTrue(cache.put_descriptor(("cli-clear",), b"x" * 128, "hash"))
        cache.cleanup()
        output = io.StringIO()
        with patch("sys.stdout", output):
            self.assertEqual(cli.main(["clear-cache"]), 0)
        result = json.loads(output.getvalue())
        self.assertGreaterEqual(result["entries_removed"], 1)
        self.assertGreater(result["bytes_removed"], 0)

    def test_cli_accepts_supported_landscape_and_portrait_tile_shapes(self):
        for shape in ("3:4", "4:3"):
            with self.subTest(shape=shape):
                args = cli._parser().parse_args([
                    "compare", "--width", "8", "--height", "6", "--tile-shape", shape,
                    "--candidate", "target.png", "source.png",
                ])
                self.assertEqual(args.tile_shape, shape)

    def test_one_two_and_three_candidates_share_entire_pool_and_fit_only_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            for candidate_count in (1, 2, 3):
                candidates = sources[:candidate_count]
                calls = []
                original_fit = cli.build_preview_data_from_items

                def record_fit(layout, target_id, target, items, settings=None, **kwargs):
                    calls.append((target_id, tuple(cli.source_item_id(item) for item in items)))
                    return original_fit(layout, target_id, target, items, settings, **kwargs)

                with self.subTest(candidate_count=candidate_count), patch.object(
                        cli, "build_preview_data_from_items", side_effect=record_fit):
                    result = cli._run(self.compare_arguments(sources, candidates))

                pool_ids = set(result["pool_source_ids"])
                candidate_ids = {item["target_id"] for item in result["results"]}
                self.assertEqual(result["candidate_count"], candidate_count)
                self.assertEqual(len(calls), candidate_count)
                self.assertEqual(candidate_ids, {target_id for target_id, _ in calls})
                self.assertTrue(candidate_ids.issubset(pool_ids))
                self.assertTrue(all(set(eligible_ids) == pool_ids for _, eligible_ids in calls))
                self.assertTrue(all(set(item["eligible_source_ids"]) == pool_ids
                                    for item in result["results"]))
                self.assertTrue(all("mean_assignment_error" in item and "rmse" in item
                                    for item in result["results"]))
                self.assertTrue(all(abs(item["rmse"] ** 2 - item["mean_assignment_error"]) < 1e-10
                                    for item in result["results"]))

    def test_candidate_order_uses_exact_error_then_stable_target_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for index, width in enumerate((8, 9, 10)):
                path = root / f"equal-{index}.png"
                Image.new("RGB", (width, 8), (77, 77, 77)).save(path)
                sources.append(path)
            first = cli._run(self.compare_arguments(sources, sources))
            second = cli._run(self.compare_arguments(sources, tuple(reversed(sources))))

            first_ids = [item["target_id"] for item in first["results"]]
            second_ids = [item["target_id"] for item in second["results"]]
            self.assertEqual(first_ids, sorted(first_ids))
            self.assertEqual(first_ids, second_ids)
            self.assertEqual({item["mean_assignment_error"] for item in first["results"]}, {0.0})

    def test_replacing_candidates_recompares_only_new_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            first = cli._run(self.compare_arguments(sources, sources[:2], "--target", sources[0]))
            replacement = cli._run(self.compare_arguments(
                sources, (sources[0], sources[2]), "--target", sources[0],
            ))

            self.assertEqual(first["candidate_count"], 2)
            self.assertEqual(replacement["candidate_count"], 2)
            self.assertEqual(first["chosen_target_id"], replacement["chosen_target_id"])
            self.assertEqual(first["assignment_id"], replacement["assignment_id"])
            self.assertNotEqual(first["job_id"], replacement["job_id"])
            self.assertNotEqual(
                {item["target_path"] for item in first["results"]},
                {item["target_path"] for item in replacement["results"]},
            )
            self.assertEqual(first["pool_source_ids"], replacement["pool_source_ids"])

    def test_four_candidates_and_non_candidate_choice_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            with self.assertRaisesRegex(ValueError, "one and three"):
                cli._run(self.compare_arguments(sources, sources))
            args = self.compare_arguments(sources, sources[:2], "--target", sources[2])
            with self.assertRaisesRegex(ValueError, "one of the compared candidates"):
                cli._run(args)

    def test_compare_cancellation_is_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root, ((20, 40, 60), (140, 80, 30)))
            original_fit = cli.build_preview_data_from_items

            def cancel_after_first(*arguments, **options):
                import signal
                result = original_fit(*arguments, **options)
                signal.raise_signal(signal.SIGINT)
                return result

            with patch.object(cli, "build_preview_data_from_items", side_effect=cancel_after_first):
                result = cli._run(self.compare_arguments(sources, sources))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["completed_candidates"], 1)

    def test_inventory_reports_duplicate_and_bad_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.png"
            duplicate = root / "duplicate.png"
            bad = root / "bad.png"
            Image.new("RGB", (5, 5), (25, 50, 75)).save(first)
            duplicate.write_bytes(first.read_bytes())
            bad.write_bytes(b"not an image")
            args = cli._parser().parse_args(["import", str(first), str(duplicate), str(bad)])
            result = cli._run(args)
            self.assertEqual(result["usable_count"], 1)
            self.assertTrue(result["inventory"][1]["duplicate"])
            self.assertFalse(result["inventory"][1]["included"])
            self.assertIsNotNone(result["inventory"][2]["error"])
            args.include_duplicates = True
            self.assertEqual(cli._run(args)["usable_count"], 2)

    def test_mismatch_and_input_destinations_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "output.png"
            Image.new("RGB", (8, 8), (20, 40, 60)).save(source)
            original = source.read_bytes()
            base = ["score", "--target", str(source), "--width", "24", "--height", "8"]
            scored = cli._run(cli._parser().parse_args(base + [str(source)]))
            args = cli._parser().parse_args(base + ["--output", str(output), "--expected-job-id",
                                                    scored["job_id"], str(source)])
            with self.assertRaisesRegex(ValueError, "deviation"):
                cli._run(args)
            self.assertFalse(output.exists())
            args = cli._parser().parse_args(base + ["--preview", str(source), str(source)])
            with self.assertRaisesRegex(ValueError, "input file"):
                cli._run(args)
            self.assertEqual(source.read_bytes(), original)

    def test_export_without_review_matches_reviewed_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            for command in ("score", "compare"):
                with self.subTest(command=command):
                    base = [command, "--width", "8", "--height", "8", "--cell-limit", "1"]
                    if command == "score":
                        base += ["--target", str(sources[0])]
                    else:
                        base += ["--candidate", str(sources[0]), "--candidate", str(sources[1]),
                                 "--target", str(sources[0])]
                    files = list(map(str, sources))
                    reviewed = cli._run(cli._parser().parse_args(base + files))
                    reviewed_output = root / f"{command}-reviewed.png"
                    one_pass_output = root / f"{command}-one-pass.png"
                    one_pass_preview = root / f"{command}-preview.png"
                    normal = cli._run(cli._parser().parse_args(
                        base + ["--output", str(reviewed_output),
                                "--expected-job-id", reviewed["job_id"]] + files))
                    with patch.object(assignment, "solve_assignment",
                                      wraps=assignment.solve_assignment) as solve:
                        one_pass = cli._run(cli._parser().parse_args(
                            base + ["--output", str(one_pass_output), "--preview", str(one_pass_preview),
                                    "--export-without-review"] + files))
                    self.assertEqual(solve.call_count, 1 if command == "score" else 2)
                    self.assertEqual(normal["job_id"], one_pass["job_id"])
                    self.assertEqual(normal["assignment_id"], one_pass["assignment_id"])
                    self.assertEqual(one_pass["render"]["assignment_id"], one_pass["assignment_id"])
                    self.assertEqual(one_pass["preview"]["assignment_id"], one_pass["assignment_id"])
                    with Image.open(reviewed_output) as expected, Image.open(one_pass_output) as actual:
                        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))

    def test_export_without_review_validation_and_safeguards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            files = list(map(str, sources))
            for command in ("score", "compare"):
                with self.subTest(command=command):
                    base = [command, "--width", "24", "--height", "8", "--cell-limit", "1"]
                    if command == "score":
                        base += ["--target", str(sources[0])]
                    else:
                        base += ["--candidate", str(sources[0]), "--target", str(sources[0])]
                    output = root / f"{command}.png"
                    def run(*options):
                        return cli._run(cli._parser().parse_args(base + list(options) + files))
                    with self.assertRaisesRegex(ValueError, "requires --output"):
                        run("--export-without-review")
                    with self.assertRaisesRegex(ValueError, "cannot be combined"):
                        run("--output", str(output), "--export-without-review", "--expected-job-id", "id")
                    with self.assertRaisesRegex(ValueError, "expected-job-id"):
                        run("--output", str(output))
                    with self.assertRaisesRegex(ValueError, "expected-job-id"):
                        run("--output", str(output), "--expected-job-id", "wrong")
                    with self.assertRaisesRegex(ValueError, "deviation"):
                        run("--output", str(output), "--export-without-review")
                    with self.assertRaisesRegex(ValueError, "input file"):
                        run("--output", str(sources[0]), "--export-without-review")
                    output.write_bytes(b"existing")
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        run("--output", str(output), "--export-without-review", "--approve-grid-mismatch")
                    self.assertEqual(output.read_bytes(), b"existing")
            args = self.compare_arguments(sources, sources[:1], "--output", root / "no-target.png",
                                          "--export-without-review")
            with self.assertRaisesRegex(ValueError, "Select a compared candidate"):
                cli._run(args)

    def test_compare_protects_sources_and_existing_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root, ((20, 40, 60), (140, 80, 30)))
            with self.assertRaisesRegex(ValueError, "input file"):
                cli._run(self.compare_arguments(sources, sources, "--target", sources[0],
                                                "--preview", sources[0]))
            existing = root / "existing.png"
            existing.write_bytes(b"keep")
            scored = cli._run(self.compare_arguments(sources, sources, "--target", sources[0]))
            with self.assertRaisesRegex(ValueError, "already exists"):
                cli._run(self.compare_arguments(sources, sources, "--target", sources[0],
                                                 "--output", existing,
                                                 "--expected-job-id", scored["job_id"]))
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_blending_exclusion_and_job_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target.png"
            tile = Path(directory) / "tile.png"
            preview = Path(directory) / "preview.png"
            output = Path(directory) / "output.png"
            Image.new("RGB", (8, 8), (240, 40, 20)).save(target)
            Image.new("RGB", (8, 8), (20, 40, 200)).save(tile)
            base = ["score", "--target", str(target), "--width", "8", "--height", "8",
                    "--blend", "0.5", "--exclude-target"]
            files = [str(target), str(tile)]
            scored = cli._run(cli._parser().parse_args(base + ["--preview", str(preview)] + files))
            self.assertEqual(len(scored["cells"]), 1)
            self.assertEqual(scored["cells"][0]["source_id"], scored["inventory"][1]["id"])
            args = cli._parser().parse_args(base + ["--output", str(output),
                                                    "--expected-job-id", scored["job_id"],
                                                    "--dpi", "150"] + files)
            with self.assertRaisesRegex(ValueError, "expected-job-id"):
                cli._run(args)
            self.assertFalse(output.exists())
            args.dpi = 300
            printed = cli._run(args)
            self.assertEqual(printed["job_id"], scored["job_id"])
            with Image.open(preview) as image:
                preview_pixels = np.asarray(image).copy()
            with Image.open(output) as image:
                output_pixels = np.asarray(image).copy()
            target_mean = photomosaic.srgb_to_linear(np.array([240, 40, 20], dtype=np.uint8))
            expected = photomosaic.blend_rgb(np.array([[[20, 40, 200]]], dtype=np.uint8),
                                            target_mean, 0.5)[0, 0]
            np.testing.assert_array_equal(preview_pixels, output_pixels)
            np.testing.assert_array_equal(output_pixels[0, 0], expected)

    def test_existing_destination_and_invalid_dpi_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "output.png"
            Image.new("RGB", (8, 8), (20, 40, 60)).save(source)
            output.write_bytes(b"existing")
            base = ["score", "--target", str(source), "--width", "8", "--height", "8"]
            scored = cli._run(cli._parser().parse_args(base + [str(source)]))
            args = cli._parser().parse_args(base + ["--output", str(output), str(source)])
            with self.assertRaisesRegex(ValueError, "expected-job-id"):
                cli._run(args)
            args = cli._parser().parse_args(base + ["--output", str(output), "--expected-job-id",
                                                    scored["job_id"], str(source)])
            with self.assertRaisesRegex(ValueError, "already exists"):
                cli._run(args)
            self.assertEqual(output.read_bytes(), b"existing")
            args = cli._parser().parse_args(base + ["--dpi", "0", str(source)])
            with self.assertRaisesRegex(ValueError, "DPI"):
                cli._run(args)

    def test_score_cli_still_supports_single_target(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            Image.new("RGB", (8, 8), (20, 40, 60)).save(source)
            args = cli._parser().parse_args(["score", "--target", str(source), "--width", "8",
                                             "--height", "8", str(source)])
            result = cli._run(args)
            self.assertEqual(result["target_id"], result["cells"][0]["source_id"])


if __name__ == "__main__":
    unittest.main()