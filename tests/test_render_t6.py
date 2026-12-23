import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import photomosaic
from photomosaic.cli import _small_preview
from photomosaic.layout import resize_fitted_tile


class T6RenderTests(unittest.TestCase):
    def _lazy_item(self, source, dimensions=None, on_release=None):
        counts = {"verify": 0, "load": 0, "release": 0}
        height, width = source.rgb.shape[:2]
        source_width, source_height = dimensions or (width, height)
        record = SimpleNamespace(
            path=None,
            success=True,
            size=(source_width, source_height),
            metadata=SimpleNamespace(original_size=(source_width, source_height)),
            rgb_srgb=None,
        )
        item = SimpleNamespace(record=record, source_id=source.source_id, included=True)

        def verify():
            counts["verify"] += 1

        def load():
            counts["load"] += 1
            record.rgb_srgb = source.rgb
            return record.rgb_srgb

        def release():
            counts["release"] += 1
            record.rgb_srgb = None
            if on_release is not None:
                on_release()

        item.verify = verify
        item.load_full_resolution = load
        item.release_full_resolution = release
        return item, counts

    def make_reused_preview(self):
        target = np.empty((16, 16, 3), dtype=np.uint8)
        target[:, :, 0] = np.arange(16, dtype=np.uint8)[None, :] * 10
        target[:, :, 1] = np.arange(16, dtype=np.uint8)[:, None] * 10
        target[:, :, 2] = 100
        source = photomosaic.SourceImage(
            "assigned", np.full((12, 10, 3), (30, 80, 140), dtype=np.uint8),
        )
        sources = (source,) + tuple(
            photomosaic.SourceImage(f"unused-{index}", source.rgb.copy())
            for index in range(3)
        )
        layout = photomosaic.build_layout(
            target, [(10, 12)] * len(sources), 16, 16,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=4),
        )
        preview = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(source_reuse_limit="unlimited",
                                           blend_strength=0.25),
        )
        return preview, source, sources

    def test_greedy_and_exact_equal_assignment_renders_equal_pixels(self):
        exact, target, sources = self.make_preview(12, 8)
        greedy = photomosaic.build_preview_data(
            exact.layout, "target", target, sources,
            photomosaic.AssignmentSettings(matching_algorithm="greedy"),
        )
        self.assertEqual(exact.cell_assignments, greedy.cell_assignments)
        with tempfile.TemporaryDirectory() as directory:
            exact_path = Path(directory) / "exact.png"
            greedy_path = Path(directory) / "greedy.png"
            photomosaic.render_print(exact, sources, exact_path)
            photomosaic.render_print(greedy, sources, greedy_path)
            with Image.open(exact_path) as exact_image, Image.open(greedy_path) as greedy_image:
                np.testing.assert_array_equal(np.asarray(exact_image), np.asarray(greedy_image))

    def make_preview(self, width=12, height=8, blend=0.0, source_colors=((20, 40, 60), (180, 100, 40)),
                     tile_fit_mode="fill"):
        target = np.empty((height, width, 3), dtype=np.uint8)
        target[:, :, 0] = 100
        target[:, :, 1] = 120
        target[:, :, 2] = 140
        sources = tuple(
            photomosaic.SourceImage(
                f"source-{index}",
                np.full((height, width, 3), color, dtype=np.uint8),
            )
            for index, color in enumerate(source_colors)
        )
        layout = photomosaic.build_layout(
            target,
            [(item.rgb.shape[1], item.rgb.shape[0]) for item in sources],
            width,
            height,
            settings=photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode=tile_fit_mode),
        )
        preview = photomosaic.build_preview_data(
            layout,
            "target",
            target,
            sources,
            photomosaic.AssignmentSettings(blend_strength=blend,
                                           descriptor_chunk_pixels=16),
        )
        return preview, target, sources

    def test_render_decodes_dimensions_rgb_orientation_dpi_srgb_and_full_coverage(self):
        preview, _, sources = self.make_preview(13, 9)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            profile = {}
            result = photomosaic.render_print(preview, sources, destination,
                                              settings=photomosaic.RenderSettings(dpi=300,
                                                                                strip_height=3),
                                              profile=profile)
            with Image.open(destination) as image:
                image.verify()
            with Image.open(destination) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (13, 9))
                pixels = np.asarray(image)
                self.assertEqual(pixels.shape, (9, 13, 3))
                self.assertTrue(np.any(pixels != 0))
                self.assertIn("dpi", image.info)
                dpi = image.info["dpi"]
                self.assertAlmostEqual(dpi[0], 300.0, delta=0.02)
                self.assertAlmostEqual(dpi[1], 300.0, delta=0.02)
                self.assertEqual(image.info.get("srgb"), 0)
            self.assertEqual(result.width, 13)
            self.assertEqual(result.height, 9)
            self.assertEqual(result.compression_level, 1)
            self.assertGreater(result.png_bytes, 0)
            self.assertGreater(profile["row_generation_seconds"], 0)
            self.assertGreater(profile["png_encode_seconds"], 0)
            self.assertGreater(profile["png_validation_seconds"], 0)
            self.assertAlmostEqual(
                profile["png_write_seconds"],
                profile["row_generation_seconds"] + profile["png_encode_seconds"],
            )

    def test_four_three_render_applies_fill_crop_and_pad_preservation(self):
        target = np.zeros((6, 8, 3), dtype=np.uint8)
        source = photomosaic.SourceImage(
            "wide-source", np.full((6, 12, 3), 90, dtype=np.uint8),
        )
        rendered = {}
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("fill", "pad"):
                layout = photomosaic.build_layout(
                    target, [(12, 6)], 8, 6,
                    photomosaic.LayoutSettings(
                        tile_shape="4:3", tile_fit_mode=mode, cell_limit=1,
                    ),
                )
                preview = photomosaic.build_preview_data(
                    layout, "target", target, (source,),
                    photomosaic.AssignmentSettings(),
                )
                destination = Path(directory) / f"{mode}.png"
                photomosaic.render_print(preview, (source,), destination)
                with Image.open(destination) as image:
                    rendered[mode] = np.asarray(image).copy()

        self.assertEqual(rendered["fill"].shape, (6, 8, 3))
        self.assertEqual(rendered["pad"].shape, (6, 8, 3))
        self.assertTrue(np.all(rendered["fill"] == 90))
        self.assertTrue(np.any(rendered["pad"] > 90))
        self.assertTrue(np.any(rendered["pad"] < 128))

    def test_strip_height_and_compression_variants_preserve_exact_pixels(self):
        for fit_mode in ("fill", "pad"):
            for blend in (0.0, 0.25):
                with self.subTest(fit_mode=fit_mode, blend=blend):
                    preview, _, sources = self.make_preview(
                        13, 9, blend=blend, tile_fit_mode=fit_mode,
                        source_colors=((20, 40, 60), (180, 100, 40)),
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        baseline_path = Path(directory) / "baseline.png"
                        photomosaic.render_print(
                            preview, sources, baseline_path,
                            settings=photomosaic.RenderSettings(strip_height=9,
                                                               compression_level=3),
                        )
                        baseline = np.asarray(Image.open(baseline_path).convert("RGB"))
                        for strip_height in (1, 3, 6):
                            for compression_level in (1, 2, 3):
                                destination = Path(directory) / f"render-{strip_height}-{compression_level}.png"
                                photomosaic.render_print(
                                    preview, sources, destination,
                                    settings=photomosaic.RenderSettings(
                                        strip_height=strip_height,
                                        compression_level=compression_level,
                                    ),
                                )
                                output = np.asarray(Image.open(destination).convert("RGB"))
                                np.testing.assert_array_equal(output, baseline)

    def test_solid_tiles_match_preview_blending_with_declared_tolerance(self):
        preview, _, sources = self.make_preview(10, 8, blend=0.25)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            photomosaic.render_print(preview, sources, destination,
                                     settings=photomosaic.RenderSettings(dpi=150,
                                                                       strip_height=2))
            output = np.asarray(Image.open(destination).convert("RGB"))
            for assignment in preview.cell_assignments:
                cell = preview.layout.cells[assignment.cell_index]
                source = next(item for item in sources if item.source_id == assignment.source_id)
                crop = photomosaic._cover_resize if False else None
                native = source.rgb[assignment.crop.bounds.y0:assignment.crop.bounds.y1,
                                    assignment.crop.bounds.x0:assignment.crop.bounds.x1]
                blended = photomosaic.blend_rgb(native,
                                                assignment.target_cell_mean_linear,
                                                0.25)
                expected = blended[0, 0]
                rendered = output[cell.y0:cell.y1, cell.x0:cell.x1]
                self.assertLess(np.max(np.abs(rendered.mean(axis=(0, 1)) - expected)), 8)

    def test_resized_random_blend_preserves_exact_render_pixels(self):
        rng = np.random.default_rng(20261221)
        target = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        source = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8)
        for fit_mode in ("fill", "pad"):
            for blend in (0.25, 0.5):
                with self.subTest(fit_mode=fit_mode, blend=blend):
                    layout = photomosaic.build_layout(
                        target, [(20, 12)], 8, 8,
                        photomosaic.LayoutSettings(tile_shape="square",
                                                   tile_fit_mode=fit_mode,
                                                   cell_limit=1),
                    )
                    sources = [photomosaic.SourceImage("source", source)]
                    preview = photomosaic.build_preview_data(
                        layout, "target", target, sources,
                        photomosaic.AssignmentSettings(blend_strength=blend),
                    )
                    assignment = preview.cell_assignments[0]
                    prepared = (photomosaic.pad_tile_rgb(source, layout.grid.nominal_aspect)
                                if fit_mode == "pad"
                                else photomosaic.rotate_tile_for_shape(source, layout.grid.nominal_aspect))
                    bounds = assignment.crop.bounds
                    crop = prepared[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
                    expected = resize_fitted_tile(
                        photomosaic.blend_rgb(crop, assignment.target_cell_mean_linear, blend),
                        layout.cells[0].width, layout.cells[0].height, fit_mode,
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        destination = Path(directory) / "mosaic.png"
                        photomosaic.render_print(
                            preview, sources, destination,
                            settings=photomosaic.RenderSettings(strip_height=8),
                        )
                        actual = np.asarray(Image.open(destination).convert("RGB"))
                    np.testing.assert_array_equal(actual, expected)

    def test_grayscale_preview_render_is_achromatic_at_blend_boundaries(self):
        target = np.full((8, 8, 3), (0, 0, 255), dtype=np.uint8)
        source = photomosaic.SourceImage(
            "red", np.full((8, 8, 3), (255, 0, 0), dtype=np.uint8),
        )
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        outputs = []
        for blend in (0.0, 0.5):
            with self.subTest(blend=blend), tempfile.TemporaryDirectory() as directory:
                preview = photomosaic.build_preview_data(
                    layout, "target", target, [source],
                    photomosaic.AssignmentSettings(image_mode="grayscale",
                                                   blend_strength=blend),
                )
                self.assertEqual(preview.image_mode, "grayscale")
                destination = Path(directory) / "gray.png"
                photomosaic.render_print(preview, [source], destination)
                pixels = np.asarray(Image.open(destination).convert("RGB"))
                np.testing.assert_array_equal(pixels[..., 0], pixels[..., 1])
                np.testing.assert_array_equal(pixels[..., 1], pixels[..., 2])
                outputs.append(pixels)
        self.assertTrue(np.all(outputs[0] == 127))
        self.assertFalse(np.array_equal(outputs[0], outputs[1]))

    def test_grayscale_preview_tiles_match_final_render_pixels(self):
        rng = np.random.default_rng(20261221)
        target = rng.integers(0, 256, (8, 16, 3), dtype=np.uint8)
        sources = [
            photomosaic.SourceImage(f"source-{index}",
                                    rng.integers(0, 256, (8, 16, 3), dtype=np.uint8))
            for index in range(3)
        ]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * len(sources), 2048, 1024,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        preview = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(image_mode="grayscale", blend_strength=0.25),
        )
        reduced_preview = _small_preview(preview)
        self.assertEqual((reduced_preview.layout.output_width,
                          reduced_preview.layout.output_height), (1024, 512))
        final_layout = photomosaic.build_layout(
            target, [(16, 8)] * len(sources), 1024, 512,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        final_preview = photomosaic.build_preview_data(
            final_layout, "target", target, sources,
            photomosaic.AssignmentSettings(image_mode="grayscale", blend_strength=0.25),
        )
        with tempfile.TemporaryDirectory() as directory:
            preview_path = Path(directory) / "gray-preview.png"
            final_path = Path(directory) / "gray-final.png"
            photomosaic.render_print(reduced_preview, sources, preview_path)
            photomosaic.render_print(final_preview, sources, final_path)
            with Image.open(preview_path) as preview_image, Image.open(final_path) as final_image:
                preview_pixels = np.asarray(preview_image.convert("RGB"))
                final_pixels = np.asarray(final_image.convert("RGB"))
        self.assertEqual(preview_pixels.shape, final_pixels.shape)
        np.testing.assert_array_equal(preview_pixels, final_pixels)

    def test_full_color_default_matches_explicit_mode_render(self):
        default, target, sources = self.make_preview(12, 8)
        explicit = photomosaic.build_preview_data(
            default.layout, "target", target, sources,
            photomosaic.AssignmentSettings(image_mode="full_color"),
        )
        with tempfile.TemporaryDirectory() as directory:
            default_path = Path(directory) / "default.png"
            explicit_path = Path(directory) / "explicit.png"
            photomosaic.render_print(default, sources, default_path)
            photomosaic.render_print(explicit, sources, explicit_path)
            np.testing.assert_array_equal(
                np.asarray(Image.open(default_path).convert("RGB")),
                np.asarray(Image.open(explicit_path).convert("RGB")),
            )

    def test_existing_destination_requires_no_replace_and_replace_is_disabled(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            original = b"existing"
            destination.write_bytes(original)
            with self.assertRaises(photomosaic.DestinationCollisionError):
                photomosaic.render_print(preview, sources, destination)

            snapshot = photomosaic.snapshot_destination(destination)
            with self.assertRaises(photomosaic.ReplacementDisabledError):
                photomosaic.render_print(preview, sources, destination,
                                         replace=True,
                                         expected_destination=snapshot)
            self.assertEqual(destination.read_bytes(), original)

    def test_publish_png_rejects_replace_before_destination_changes(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            destination.write_bytes(b"existing")
            temp = Path(directory) / "pending.png"
            temp.write_bytes(b"pending")
            with self.assertRaises(photomosaic.ReplacementDisabledError):
                photomosaic.publish_png(temp, destination, replace=True)
            self.assertEqual(destination.read_bytes(), b"existing")

    def test_cross_filesystem_publish_is_completed_via_destination_temporary_file(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as session, tempfile.TemporaryDirectory() as destination:
            result = photomosaic.render_print(preview, sources,
                                              Path(destination) / "mosaic.png",
                                              session_temp_dir=session,
                                              settings=photomosaic.RenderSettings(strip_height=2))
            self.assertTrue(Path(result.destination).is_file())
            self.assertEqual(list(Path(session).glob("*.tmp.png")), [])

    def test_source_file_is_never_destination_and_original_bytes_are_preserved(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.png"
            source_path.write_bytes(b"original-source")
            record = SimpleNamespace(path=str(source_path), success=True,
                                     rgb_srgb=sources[0].rgb)
            pool_item = SimpleNamespace(record=record, source_id=sources[0].source_id,
                                        included=True)
            with self.assertRaises(photomosaic.DestinationSourceError):
                photomosaic.render_print(preview, (pool_item,), source_path)
            self.assertEqual(source_path.read_bytes(), b"original-source")

    def test_cancellation_removes_temporary_files(self):
        preview, _, sources = self.make_preview()
        cancel = threading.Event()
        cancel.set()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            with self.assertRaises(photomosaic.CancelledRenderError):
                photomosaic.render_print(preview, sources, destination,
                                         cancel_event=cancel)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(directory).glob(".photomosaic-*")), [])

    def test_disk_full_is_actionable_and_leaves_no_temp(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            with patch("photomosaic.renderer._check_disk_free",
                       side_effect=photomosaic.DiskFullError("Disk is full")):
                with self.assertRaises(photomosaic.DiskFullError):
                    photomosaic.render_print(preview, sources,
                                             Path(directory) / "mosaic.png")
            self.assertEqual(list(Path(directory).glob(".photomosaic-*")), [])

    def test_output_limits_resource_limits_and_invalid_settings_are_rejected(self):
        preview, _, sources = self.make_preview()
        preview.layout.output_width
        with self.assertRaises(photomosaic.RenderError):
            photomosaic.RenderSettings(dpi=0)
        preview.layout.output_width
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(photomosaic.ResourceLimitError):
                photomosaic.render_print(preview, sources,
                                         Path(directory) / "mosaic.png",
                                         settings=photomosaic.RenderSettings(
                                             strip_height=1,
                                             max_render_memory_bytes=1,
                                         ))

    def test_fast_png_compression_levels_are_limited_to_one_through_three(self):
        for compression_level in (1, 2, 3):
            self.assertEqual(
                photomosaic.RenderSettings(compression_level=compression_level).compression_level,
                compression_level,
            )
        for compression_level in (0, 4, 6, 9):
            with self.subTest(compression_level=compression_level):
                with self.assertRaises(photomosaic.RenderError):
                    photomosaic.RenderSettings(compression_level=compression_level)

    def test_only_assigned_sources_are_group_decoded_once_and_released(self):
        preview, _, sources = self.make_reused_preview()
        assigned_ids = {item.source_id for item in preview.cell_assignments}
        counts_by_id = {}
        lazy_items = []
        for source in sources:
            item, counts = self._lazy_item(source)
            lazy_items.append(item)
            counts_by_id[source.source_id] = counts
        self.assertGreater(len(preview.cell_assignments), 1)
        self.assertLess(len(assigned_ids), len(preview.cell_assignments))
        resource_estimate = photomosaic.estimate_render_resources(
            preview, photomosaic.RenderSettings(max_render_memory_bytes=1024 * 1024 * 1024),
            sources,
        )
        self.assertEqual(
            resource_estimate.resident_source_bytes,
            sum(item.rgb.nbytes for item in sources if item.source_id in assigned_ids),
        )
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.png"
            lazy = Path(directory) / "lazy.png"
            photomosaic.render_print(preview, sources, reference)
            photomosaic.render_print(preview, lazy_items, lazy)
            np.testing.assert_array_equal(
                np.asarray(Image.open(reference)), np.asarray(Image.open(lazy)),
            )
        for source_id, counts in counts_by_id.items():
            expected = {"verify": 1, "load": 1, "release": 1} if source_id in assigned_ids else {
                "verify": 0, "load": 0, "release": 0,
            }
            self.assertEqual(counts, expected)

    def test_memory_preflight_uses_frozen_dimensions_and_rejects_before_decode(self):
        preview, _, sources = self.make_preview()
        estimate = photomosaic.estimate_render_resources(
            preview, photomosaic.RenderSettings(),
        )
        self.assertLess(estimate.source_working_set_bytes,
                        photomosaic.RenderSettings().max_render_memory_bytes)
        source_id = preview.cell_assignments[0].source_id
        source = next(item for item in sources if item.source_id == source_id)
        lazy_item, counts = self._lazy_item(source, dimensions=(10_000, 10_000))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(photomosaic.ResourceLimitError):
                photomosaic.render_print(
                    preview, [lazy_item], Path(directory) / "rejected.png",
                )
            self.assertEqual(counts["load"], 0)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_print_dimensions_have_a_bounded_resource_estimate(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        sources = tuple(
            photomosaic.SourceImage(
                f"source-{index}",
                np.full((8, 8, 3), (index * 40, index * 30, index * 20), dtype=np.uint8),
            )
            for index in range(4)
        )
        layout = photomosaic.build_layout(
            target, [(8, 8)] * len(sources), 7200, 10800,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=4),
        )
        preview = photomosaic.build_preview_data(
            layout, "target", target, sources,
        )
        settings = photomosaic.RenderSettings(dpi=300)
        estimate = photomosaic.estimate_render_resources(preview, settings, sources)
        self.assertEqual((estimate.width, estimate.height), (7200, 10800))
        self.assertEqual(estimate.prepared_tile_bytes, 7200 * 10800 * 3)
        self.assertLessEqual(
            estimate.fixed_render_bytes + estimate.source_working_set_bytes
            + estimate.tile_cache_bytes,
            settings.max_render_memory_bytes,
        )
        self.assertLessEqual(estimate.spill_bytes, settings.max_render_spill_bytes)

    def test_spilled_tiles_match_reference_and_are_cleaned(self):
        preview, _, sources = self.make_reused_preview()
        roomy = photomosaic.RenderSettings(
            strip_height=2, max_render_memory_bytes=1024 * 1024 * 1024,
        )
        initial = photomosaic.estimate_render_resources(preview, roomy, sources)
        constrained_settings = photomosaic.RenderSettings(
            strip_height=2,
            max_render_memory_bytes=(initial.fixed_render_bytes
                                     + initial.source_working_set_bytes),
            max_render_spill_bytes=initial.prepared_tile_bytes,
            compression_level=3,
        )
        constrained = photomosaic.estimate_render_resources(
            preview, constrained_settings, sources,
        )
        self.assertEqual(constrained.tile_cache_bytes, 0)
        self.assertGreater(constrained.spill_bytes, 0)
        self.assertEqual(
            constrained.prepared_tile_bytes,
            constrained.tile_cache_bytes + constrained.spill_bytes,
        )
        self.assertLessEqual(
            constrained.fixed_render_bytes + constrained.source_working_set_bytes
            + constrained.tile_cache_bytes,
            constrained_settings.max_render_memory_bytes,
        )
        self.assertEqual(
            constrained.estimated_temp_disk_bytes,
            constrained.estimated_png_bytes * 2 + constrained.spill_bytes,
        )
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.png"
            spilled = Path(directory) / "spilled.png"
            photomosaic.render_print(preview, sources, baseline)
            profile = {}
            result = photomosaic.render_print(
                preview, sources, spilled, settings=constrained_settings,
                profile=profile,
            )
            np.testing.assert_array_equal(
                np.asarray(Image.open(baseline)), np.asarray(Image.open(spilled)),
            )
            self.assertEqual(result.compression_level, 3)
            self.assertEqual(profile["tile_spill_bytes"], constrained.spill_bytes)
            self.assertEqual(list(Path(directory).glob(".photomosaic-render-*")), [])

    def test_prepared_tiles_are_not_rebuilt_for_each_output_strip(self):
        preview, _, sources = self.make_preview(13, 9)
        expected_keys = {
            photomosaic.renderer._tile_key(
                preview, assignment, preview.layout.cells[assignment.cell_index],
            )
            for assignment in preview.cell_assignments
        }
        original_prepare = photomosaic.renderer._prepare_assigned_tile
        with tempfile.TemporaryDirectory() as directory:
            with patch("photomosaic.renderer._prepare_assigned_tile",
                       wraps=original_prepare) as prepare:
                photomosaic.render_print(
                    preview, sources, Path(directory) / "strips.png",
                    settings=photomosaic.RenderSettings(strip_height=1),
                )
        self.assertGreater(preview.layout.output_height, 1)
        self.assertEqual(prepare.call_count, len(expected_keys))

    def test_spill_limit_rejects_before_decode_and_cancellation_cleans_spill(self):
        preview, _, sources = self.make_reused_preview()
        source_id = preview.cell_assignments[0].source_id
        source = next(item for item in sources if item.source_id == source_id)
        initial = photomosaic.estimate_render_resources(
            preview, photomosaic.RenderSettings(max_render_memory_bytes=1024 * 1024 * 1024),
            sources,
        )
        no_cache_limit = initial.fixed_render_bytes + initial.source_working_set_bytes
        with tempfile.TemporaryDirectory() as directory:
            rejected_item, rejected_counts = self._lazy_item(source)
            with self.assertRaises(photomosaic.ResourceLimitError):
                photomosaic.render_print(
                    preview, [rejected_item], Path(directory) / "rejected.png",
                    settings=photomosaic.RenderSettings(
                        max_render_memory_bytes=no_cache_limit,
                        max_render_spill_bytes=0,
                    ),
                )
            self.assertEqual(rejected_counts["load"], 0)

            cancellation = threading.Event()
            cancel_item, _ = self._lazy_item(
                source, on_release=cancellation.set,
            )
            with self.assertRaises(photomosaic.CancelledRenderError):
                photomosaic.render_print(
                    preview, [cancel_item], Path(directory) / "cancelled.png",
                    settings=photomosaic.RenderSettings(
                        max_render_memory_bytes=no_cache_limit,
                        max_render_spill_bytes=initial.prepared_tile_bytes,
                    ),
                    cancel_event=cancellation,
                )
            self.assertEqual(list(Path(directory).glob(".photomosaic-render-*")), [])
            self.assertFalse((Path(directory) / "cancelled.png").exists())

    def test_disk_full_during_spill_cleans_private_temporary_files(self):
        preview, _, sources = self.make_reused_preview()
        roomy = photomosaic.RenderSettings(
            strip_height=2, max_render_memory_bytes=1024 * 1024 * 1024,
        )
        estimate = photomosaic.estimate_render_resources(preview, roomy, sources)
        settings = photomosaic.RenderSettings(
            strip_height=2,
            max_render_memory_bytes=(estimate.fixed_render_bytes
                                     + estimate.source_working_set_bytes),
            max_render_spill_bytes=estimate.prepared_tile_bytes,
        )
        real_fdopen = os.fdopen

        class FullSpill:
            def __init__(self, stream):
                self.stream = stream

            def write(self, data):
                raise OSError(28, "No space left on device")

            def close(self):
                self.stream.close()

        with tempfile.TemporaryDirectory() as directory:
            with patch("photomosaic.renderer.os.fdopen",
                       side_effect=lambda fd, mode: FullSpill(real_fdopen(fd, mode))):
                with self.assertRaises(photomosaic.DiskFullError):
                    photomosaic.render_print(
                        preview, sources, Path(directory) / "full.png",
                        settings=settings,
                    )
            self.assertEqual(list(Path(directory).glob(".photomosaic-*")), [])
            self.assertFalse((Path(directory) / "full.png").exists())

    def test_temporary_png_validation_requires_srgb_and_dpi(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            untagged = Path(directory) / "untagged.png"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(
                untagged, format="PNG"
            )
            with self.assertRaisesRegex(photomosaic.RenderError,
                                        "sRGB|SRGB"):
                photomosaic.renderer._validate_temp_png(untagged, 2, 2, 300)

    def test_absent_destination_is_not_created_by_disabled_replace(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            temp = Path(directory) / "pending.png"
            temp.write_bytes(b"pending")
            calls = 0

            def snapshot_with_race(path):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return None
                destination.write_bytes(b"created-during-render")
                return photomosaic.snapshot_destination(destination)

            with patch("photomosaic.renderer.snapshot_destination",
                       side_effect=snapshot_with_race):
                with self.assertRaises(photomosaic.ReplacementDisabledError):
                    photomosaic.publish_png(temp,
                                            destination,
                                            replace=True,
                                            expected_destination=None)
            self.assertFalse(destination.exists())
            self.assertEqual(calls, 0)

    def test_disk_full_during_temporary_file_setup_is_actionable(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            with patch("photomosaic.renderer.tempfile.mkstemp",
                       side_effect=OSError(28, "No space left on device")):
                with self.assertRaises(photomosaic.DiskFullError):
                    photomosaic.render_print(preview, sources,
                                             Path(directory) / "mosaic.png")

    def test_replace_refuses_changed_destination_before_publish(self):
        preview, _, sources = self.make_preview()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "mosaic.png"
            destination.write_bytes(b"one")
            snapshot = photomosaic.snapshot_destination(destination)
            destination.write_bytes(b"two")
            temp = Path(directory) / "pending.png"
            temp.write_bytes(b"pending")
            with self.assertRaises(photomosaic.ReplacementDisabledError):
                photomosaic.publish_png(temp,
                                        destination,
                                        replace=True,
                                        expected_destination=snapshot)


if __name__ == "__main__":
    unittest.main()
