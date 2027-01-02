import shutil
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photomosaic import cli


class OklabCliIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(f".test-cli-oklab-{uuid.uuid4().hex}")
        self.root.mkdir(exist_ok=False)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.paths = [self.root / "a.png", self.root / "b.png"]
        for path, color in zip(self.paths, ((30, 60, 200), (210, 80, 20))):
            Image.new("RGB", (8, 8), color).save(path)

    def arguments(self, command, *options):
        target = ["--target", str(self.paths[0])] if command == "score" else ["--candidate", str(self.paths[0])]
        return cli._parser().parse_args([
            command, "--width", "8", "--height", "8", "--cell-limit", "1",
            "--matching-algorithm", "mean_oklab_pca", "--oklab-candidate-window", "2",
            *target, *options, *(str(path) for path in self.paths),
        ])

    def test_invalid_mode_window_and_correction_are_rejected_before_import(self):
        for options, message in (
            (("--image-mode", "grayscale"), "full_color"),
            (("--oklab-candidate-window", "0"), "candidate-window"),
            (("--oklab-candidate-window", "257"), "candidate-window"),
            (("--blend", "0.2"), "render_only"),
        ):
            for command in ("score", "compare"):
                with self.subTest(command=command, options=options):
                    with patch.object(cli.ImagePool, "import_files", side_effect=AssertionError("imported")):
                        with self.assertRaisesRegex(ValueError, message):
                            cli._run(self.arguments(command, *options))

    def test_capacity_checks_respect_each_reuse_limit(self):
        for limit, cells, valid in (("one", 3, False), ("two", 4, True),
                                    ("two", 5, False), ("three", 6, True),
                                    ("three", 7, False), ("unlimited", 7, True)):
            settings = SimpleNamespace(matching_algorithm="mean_oklab_pca", source_reuse_limit=limit)
            with self.subTest(limit=limit, cells=cells):
                if valid:
                    cli._validate_oklab_capacity(settings, 2, cells)
                else:
                    with self.assertRaisesRegex(ValueError, "reuse limit"):
                        cli._validate_oklab_capacity(settings, 2, cells)

    def test_infeasible_layout_is_rejected_before_descriptor_extraction(self):
        layout = SimpleNamespace(cells=[None] * 3)
        with patch.object(cli, "default_persistent_cache_dir", return_value=self.root / "cache"):
            for command in ("score", "compare"):
                with self.subTest(command=command), \
                     patch.object(cli, "build_layout", return_value=layout), \
                     patch.object(cli, "_build_cli_preview_data") as extract:
                    with self.assertRaisesRegex(ValueError, "reuse limit"):
                        cli._run(self.arguments(command))
                    extract.assert_not_called()

    def test_score_and_compare_report_independent_window_and_reuse(self):
        with patch.object(cli, "default_persistent_cache_dir", return_value=self.root / "cache"):
            for command in ("score", "compare"):
                with self.subTest(command=command):
                    result = cli._run(self.arguments(
                        command, "--ranked-candidate-window", "4",
                        "--sparse-candidate-count", "5", "--blend", "0.1",
                        "--correction-scope", "render_only",
                    ))
                    summary = result if command == "score" else result["results"][0]
                    self.assertEqual(summary["matching_algorithm"], "mean_oklab_pca")
                    self.assertEqual(summary["oklab_candidate_window"], 2)
                    self.assertEqual(summary["source_count"], 2)
                    self.assertEqual(summary["target_cell_count"], 1)
                    self.assertEqual(summary["source_reuse_limit"], "one")
                    self.assertEqual(summary["correction_scope"], "render_only")
                    self.assertEqual(summary["optimality_scope"], "heuristic_mean_oklab_rank_assignment")
                    self.assertEqual(summary["score_version"], 2)
                    if command == "compare":
                        self.assertEqual(result["rmse_warning_state"], "unconfigured")
                        self.assertIsNone(result["rmse_warning_threshold"])
                        self.assertIsNone(summary["rmse_warning"])
