import json
import shutil
import subprocess
import sys
import unittest
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import photomosaic
from photomosaic import cli
from photomosaic.pool import PoolItem


def _assignment_items(root, *, decoded=True):
    colors = ((220, 30, 20), (20, 180, 60), (30, 50, 220))
    items = []
    class Item:
        def __init__(self, record, rgb, index):
            self.record = record
            self.rgb = rgb
            self.content_hash = f"cache-test-hash-{index}"
            self.included = True
            self.normalization = None
            self.decode_calls = 0

        def load_full_resolution(self):
            self.decode_calls += 1
            self.record.rgb_srgb = self.rgb.copy()
            return self.record.rgb_srgb

        def release_full_resolution(self):
            self.record.rgb_srgb = None

        def crop_orientation_metadata(self):
            return {}

    for index, color in enumerate(colors):
        rgb = np.full((8, 8, 3), color, dtype=np.uint8)
        metadata = SimpleNamespace(
            original_size=(8, 8), original_mode="RGB", selected_frame=0,
            frame_count=1, exif_orientation=None, icc_profile_present=False,
            nclx_profile_present=False, nclx_profile=None,
        )
        record = SimpleNamespace(
            success=True, rgb_srgb=rgb.copy() if decoded else None,
            path=str(Path(root) / f"cached-source-{index}.png"), size=(8, 8),
            metadata=metadata, policy=None,
        )
        items.append(Item(record, rgb, index))
    return items


def _preview_summary(preview):
    assignment = preview.assignment
    return {
        "assignment_id": assignment.assignment_id,
        "total_cost": assignment.total_cost,
        "rmse": assignment.rmse,
        "relative_match_score": assignment.relative_match_score,
        "cells": [
            {"source_id": cell.source_id, "crop": asdict(cell.crop)}
            for cell in preview.cell_assignments
        ],
    }


def _warm_process_worker(cache_root, mode):
    target = np.zeros((8, 16, 3), dtype=np.uint8)
    items = _assignment_items(Path(cache_root).parent, decoded=False)
    layout = photomosaic.build_layout(
        target, [(8, 8)] * len(items), 16, 8,
        photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
    )
    settings = photomosaic.AssignmentSettings(
        matching_algorithm=mode,
        sparse_candidate_count=len(items),
    )
    with photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024) as cache:
        with patch("photomosaic.assignment._actual_crop_descriptor",
                   side_effect=AssertionError("warm cache rebuilt a source descriptor")):
            preview = photomosaic.build_preview_data_from_items(
                layout, "cache-target", target, items, settings,
                descriptor_cache={}, persistent_descriptor_cache=cache,
            )
    return {
        "preview": _preview_summary(preview),
        "decode_calls": sum(item.decode_calls for item in items),
    }


class CliDescriptorReuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / f".cli-descriptor-reuse-{uuid.uuid4().hex}"
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def make_sources(self):
        colors = ((220, 30, 20), (20, 180, 60), (30, 50, 220))
        paths = []
        for index, color in enumerate(colors):
            path = self.root / f"source-{index}.png"
            Image.new("RGB", (8, 8), color).save(path)
            paths.append(path)
        return paths

    def make_item(self, rgb, path, *, selected_frame=0, frame_count=1):
        metadata = SimpleNamespace(
            original_size=(8, 8), original_mode="RGB", selected_frame=selected_frame,
            frame_count=frame_count, exif_orientation=None, icc_profile_present=False,
            nclx_profile_present=False, nclx_profile=None,
        )
        record = SimpleNamespace(
            success=True, rgb_srgb=rgb, path=str(path), size=(8, 8),
            metadata=metadata, policy=None,
        )
        return SimpleNamespace(
            record=record, content_hash="same-content-hash", included=True,
            normalization=None, crop_orientation_metadata=lambda: {},
        )

    def test_dense_item_cache_rejects_malformed_persistent_payloads(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        item = self.make_item(target.copy(), self.root / "source.png")
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8, photomosaic.LayoutSettings(tile_shape="square"),
        )

        class InvalidPersistentCache:
            def __init__(self, payload):
                self.payload = payload

            def get_descriptor(self, key):
                return self.payload

        payloads = (b"\x00" * 127, np.full(48, np.nan, dtype=np.float64).tobytes())
        for payload in payloads:
            with self.subTest(payload_size=len(payload)), self.assertRaises(
                    photomosaic.LayoutError):
                photomosaic.calculate_costs_from_items(
                    layout, target, [item], descriptor_cache={},
                    persistent_descriptor_cache=InvalidPersistentCache(payload),
                )

    def test_dense_item_cache_key_includes_frame_metadata(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8, photomosaic.LayoutSettings(tile_shape="square"),
        )
        cache = {}
        first = self.make_item(target.copy(), self.root / "source.png")
        photomosaic.calculate_costs_from_items(
            layout, target, [first], descriptor_cache=cache,
        )
        initial_entries = len(cache)

        second = self.make_item(target.copy(), self.root / "source.png",
                                selected_frame=1, frame_count=2)
        photomosaic.calculate_costs_from_items(
            layout, target, [second], descriptor_cache=cache,
        )
        self.assertGreater(len(cache), initial_entries)

    def test_exact_and_sparse_persistent_cache_survive_process_restart(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        for mode in ("exact", "sparse"):
            with self.subTest(mode=mode):
                cache_root = self.root / f"{mode}-persistent-cache"
                items = _assignment_items(self.root)
                layout = photomosaic.build_layout(
                    target, [(8, 8)] * len(items), 16, 8,
                    photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
                )
                settings = photomosaic.AssignmentSettings(
                    matching_algorithm=mode,
                    sparse_candidate_count=len(items),
                )
                with photomosaic.PrivateAnalysisCache(
                        persistent_root=cache_root, storage_limit=1024 * 1024) as cache:
                    cold = photomosaic.build_preview_data_from_items(
                        layout, "cache-target", target, items, settings,
                        descriptor_cache={}, persistent_descriptor_cache=cache,
                    )

                sources = tuple(
                    photomosaic.SourceImage(
                        photomosaic.source_item_id(item),
                        np.full((8, 8, 3), color, dtype=np.uint8),
                    )
                    for item, color in zip(items, ((220, 30, 20), (20, 180, 60), (30, 50, 220)))
                )
                direct = photomosaic.build_preview_data(
                    layout, "cache-target", target, sources, settings,
                )
                self.assertEqual(_preview_summary(cold), _preview_summary(direct))

                script = (
                    "import json, sys; "
                    "from tests.test_cli_descriptor_reuse import _warm_process_worker; "
                    "print(json.dumps(_warm_process_worker(sys.argv[1], sys.argv[2])))"
                )
                completed = subprocess.run(
                    [sys.executable, "-c", script, str(cache_root), mode],
                    cwd=Path.cwd(), check=True, capture_output=True, text=True,
                )
                warm = json.loads(completed.stdout)
                self.assertEqual(warm["preview"], _preview_summary(cold))
                if mode == "sparse":
                    self.assertEqual(warm["decode_calls"], 0)
                else:
                    self.assertGreater(warm["decode_calls"], 0)

    def test_blend_change_invalidates_persistent_descriptor_key(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        items = _assignment_items(self.root)[:1]
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8, photomosaic.LayoutSettings(tile_shape="square"),
        )
        with photomosaic.PrivateAnalysisCache(
                persistent_root=self.root / "blend-cache", storage_limit=1024 * 1024) as cache:
            photomosaic.calculate_costs_from_items(
                layout, target, items,
                photomosaic.AssignmentSettings(blend_strength=0.0),
                descriptor_cache={}, persistent_descriptor_cache=cache,
            )
            original = photomosaic.assignment._actual_crop_descriptor
            with patch("photomosaic.assignment._actual_crop_descriptor",
                       wraps=original) as rebuilt:
                photomosaic.calculate_costs_from_items(
                    layout, target, items,
                    photomosaic.AssignmentSettings(blend_strength=0.25),
                    descriptor_cache={}, persistent_descriptor_cache=cache,
                )
            self.assertGreater(rebuilt.call_count, 0)
            with patch("photomosaic.assignment._actual_crop_descriptor",
                       wraps=original) as rebuilt:
                photomosaic.calculate_costs_from_items(
                    layout, target, items,
                    photomosaic.AssignmentSettings(descriptor_mode="multiscale"),
                    descriptor_cache={}, persistent_descriptor_cache=cache,
                )
            self.assertGreater(rebuilt.call_count, 0)

    def test_compare_reuses_item_descriptors_across_candidates_and_preserves_score(self):
        paths = self.make_sources()
        candidates = paths[:2]
        args = cli._parser().parse_args([
            "compare", "--width", "16", "--height", "8", "--tile-shape", "square",
            "--cell-limit", "2",
            *[value for path in candidates for value in ("--candidate", str(path))],
            *map(str, paths),
        ])
        original = cli.build_preview_data_from_items
        caches = []
        sizes_after_build = []

        def capture(*arguments, **options):
            cache = options["descriptor_cache"]
            caches.append(cache)
            result = original(*arguments, **options)
            sizes_after_build.append(len(cache))
            return result

        with patch.object(cli, "build_preview_data_from_items", side_effect=capture):
            compared = cli._run(args)

        self.assertEqual(len(caches), 2)
        self.assertIs(caches[0], caches[1])
        self.assertGreater(sizes_after_build[0], 0)
        self.assertEqual(sizes_after_build[1], sizes_after_build[0])

        first_target_id = next(
            item["id"] for item in compared["inventory"]
            if Path(item["path"]).resolve() == paths[0].resolve()
        )
        first_result = next(
            item for item in compared["results"] if item["target_id"] == first_target_id
        )
        target = np.asarray(Image.open(paths[0]).convert("RGB"))
        sources = tuple(
            photomosaic.SourceImage(record["id"],
                                    np.asarray(Image.open(record["path"]).convert("RGB")))
            for record in compared["inventory"] if record["success"] and record["included"]
        )
        layout = photomosaic.build_layout(
            target, [(8, 8)] * len(sources), 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        reference = photomosaic.build_preview_data(
            layout, first_target_id, target, sources,
            photomosaic.AssignmentSettings(),
        )
        self.assertEqual(first_result["assignment_id"],
                         reference.assignment.assignment_id)

    def test_score_uses_item_builder_and_persistent_cache(self):
        source = self.make_sources()[0]
        args = cli._parser().parse_args([
            "score", "--target", str(source), "--width", "8", "--height", "8",
            str(source),
        ])
        original = cli.build_preview_data_from_items
        cache_arguments = []

        def capture(*arguments, **options):
            cache_arguments.append(options)
            return original(*arguments, **options)

        with patch.object(cli, "build_preview_data_from_items", side_effect=capture):
            result = cli._run(args)

        self.assertEqual(result["target_id"], result["cells"][0]["source_id"])
        self.assertEqual(len(cache_arguments), 1)
        self.assertIsInstance(cache_arguments[0]["descriptor_cache"], dict)
        self.assertIsNotNone(cache_arguments[0]["persistent_descriptor_cache"])

    def test_exact_and_sparse_cli_cold_warm_runs_preserve_scores_and_reuse_descriptors(self):
        paths = self.make_sources()
        for algorithm in ("exact", "sparse"):
            with self.subTest(algorithm=algorithm):
                cache_root = self.root / f"cli-{algorithm}-cache"
                args = cli._parser().parse_args([
                    "score", "--target", str(paths[0]), "--exclude-target",
                    "--width", "16", "--height", "8", "--tile-shape", "square",
                    "--cell-limit", "2", "--matching-algorithm", algorithm,
                    "--sparse-candidate-count", "3", *map(str, paths),
                ])
                original_load = PoolItem.load_full_resolution
                loaded_paths = []

                def count_load(item):
                    loaded_paths.append(Path(item.path).resolve())
                    return original_load(item)

                with patch.object(cli, "default_persistent_cache_dir",
                                  return_value=cache_root), patch.object(
                        PoolItem, "load_full_resolution", count_load):
                    cold = cli._run(args)
                cold_loaded_paths = tuple(loaded_paths)
                self.assertGreater(len(cold_loaded_paths), 0)
                loaded_paths.clear()

                with patch.object(cli, "default_persistent_cache_dir",
                                  return_value=cache_root), patch.object(
                        PoolItem, "load_full_resolution", count_load), patch(
                        "photomosaic.assignment._actual_crop_descriptor",
                        side_effect=AssertionError("warm CLI run rebuilt a cached descriptor")):
                    warm = cli._run(args)

                for key in ("assignment_id", "target_id", "cells",
                            "mean_assignment_error", "rmse", "relative_match_score"):
                    self.assertEqual(warm[key], cold[key], key)
                if algorithm == "sparse":
                    self.assertEqual(set(loaded_paths), {paths[0].resolve()})
                    self.assertTrue(set(cold_loaded_paths) - {paths[0].resolve()})

    def test_pad_cli_exact_and_sparse_match_legacy_preview_and_job_ids(self):
        paths = []
        for index, (size, color) in enumerate((
                ((12, 8), (220, 30, 20)),
                ((8, 12), (20, 180, 60)),
                ((9, 8), (30, 50, 220)))):
            path = self.root / f"pad-{index}.png"
            Image.new("RGB", size, color).save(path)
            paths.append(path)

        def legacy_builder(layout, target_id, target, items, settings, **kwargs):
            sources = [photomosaic.source_from_pool_item(item) for item in items]
            return photomosaic.build_preview_data(layout, target_id, target, sources, settings)

        for algorithm in ("exact", "sparse"):
            for command in ("score", "compare"):
                with self.subTest(algorithm=algorithm, command=command):
                    cache_root = self.root / f"pad-cache-{command}-{algorithm}"
                    common = [
                        "--width", "16", "--height", "8", "--tile-shape", "square",
                        "--tile-fit", "pad", "--cell-limit", "2",
                        "--matching-algorithm", algorithm, "--sparse-candidate-count", "3",
                    ]
                    target_args = (["--target", str(paths[0])] if command == "score"
                                   else ["--candidate", str(paths[0]),
                                         "--candidate", str(paths[1]),
                                         "--target", str(paths[0])])
                    args = cli._parser().parse_args(
                        [command, *common, *target_args, *map(str, paths)]
                    )
                    with patch.object(cli, "default_persistent_cache_dir",
                                      return_value=cache_root), patch.object(
                            cli, "build_preview_data_from_items", side_effect=legacy_builder):
                        legacy = cli._run(args)
                    with patch.object(cli, "default_persistent_cache_dir",
                                      return_value=cache_root):
                        cold = cli._run(args)
                        warm = cli._run(args)
                    self.assertEqual(cold, legacy)
                    self.assertEqual(warm, legacy)

    def test_pad_browser_item_builder_preserves_its_crop_metadata(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        item = self.make_item(target.copy(), self.root / "source.png")
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode="pad"),
        )
        preview = photomosaic.build_preview_data_from_items(layout, "target", target, [item])
        self.assertEqual(preview.source_crop_metadata[0]["crop_mode"], "pad")
        self.assertEqual(preview.cost_calculation.source_crop_metadata,
                         preview.source_crop_metadata)


if __name__ == "__main__":
    unittest.main()
