import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import photomosaic
import photomosaic.assignment as assignment_module


class Stage7CorrectionTests(unittest.TestCase):
    def make_layout(self, target):
        sources = [np.full_like(target, 80), np.full_like(target, 160)]
        return photomosaic.build_layout(
            target,
            [(source.shape[1], source.shape[0]) for source in sources],
            target.shape[1],
            target.shape[0],
            photomosaic.LayoutSettings(tile_shape="square"),
        )

    def test_lab_inverse_roundtrip_gamut_and_strength_defaults(self):
        rgb = np.array([[[64, 64, 64], [128, 128, 128]]], dtype=np.uint8)
        linear = photomosaic.layout.srgb_to_linear(rgb.astype(np.float64) / 255.0)
        lab = photomosaic.layout.linear_srgb_to_lab(linear)
        roundtrip = photomosaic.lab_to_srgb(lab)
        self.assertLessEqual(np.max(np.abs(roundtrip.astype(np.int16) - rgb.astype(np.int16))), 2)

        shifted = photomosaic.lab_mean_shift_rgb(rgb, (50.0, 0.0, 0.0), 1.0)
        self.assertEqual(shifted.dtype, np.uint8)
        self.assertEqual(shifted.shape, rgb.shape)

        self.assertTrue(np.array_equal(
            photomosaic.lab_mean_shift_rgb(rgb, (50.0, 0.0, 0.0), 0.0), rgb
        ))
        self.assertTrue(np.array_equal(
            photomosaic.blend_rgb(rgb, (1.0, 1.0, 1.0), 0.0), rgb
        ))

    def test_strength_validation_and_quantization(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        for invalid in (True, np.bool_(False), -0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(photomosaic.LayoutError):
                    photomosaic.lab_mean_shift_rgb(rgb, (50.0, 0.0, 0.0), invalid)
        for invalid in (True, np.bool_(False), float("nan"), float("inf"), -1.0, 2.0):
            with self.subTest(setting=invalid):
                with self.assertRaises(photomosaic.LayoutError):
                    photomosaic.AssignmentSettings(blend_strength=invalid)
        self.assertEqual(photomosaic.AssignmentSettings(blend_strength=0.51).blend_strength, 0.51)

    def test_preview_metadata_and_matching_render_only_identity(self):
        target = np.full((8, 8, 3), 100, dtype=np.uint8)
        sources = [
            photomosaic.SourceImage("a", np.full_like(target, 40)),
            photomosaic.SourceImage("b", np.full_like(target, 160)),
        ]
        layout = self.make_layout(target)

        matching = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(
                blend_strength=0.5,
                correction_method="lab_mean_shift",
                correction_scope="matching",
            ),
        )
        render_only = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(
                blend_strength=0.5,
                correction_method="lab_mean_shift",
                correction_scope="render_only",
            ),
        )
        baseline = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(
                blend_strength=0.5,
                correction_method="linear_blend",
                correction_scope="render_only",
            ),
        )

        self.assertEqual(matching.correction_method, "lab_mean_shift")
        self.assertEqual(matching.correction_scope, "matching")
        self.assertEqual(matching.correction_version, photomosaic.CORRECTION_VERSION)
        self.assertEqual(render_only.correction_method, "lab_mean_shift")
        self.assertEqual(render_only.correction_scope, "render_only")
        self.assertTrue(all(len(cell.target_cell_mean_lab) == 3 for cell in matching.cell_assignments))
        self.assertEqual(matching.assignment.correction_method, "lab_mean_shift")
        self.assertEqual(matching.assignment.correction_scope, "matching")

        # Render-only correction changes preview/render metadata, but not matching costs.
        self.assertTrue(np.array_equal(render_only.cost_calculation.costs,
                                       baseline.cost_calculation.costs))
        self.assertEqual(render_only.assignment.assignment_id,
                         baseline.assignment.assignment_id)

    def test_direct_cost_construction_preserves_lab_means_and_fields(self):
        target = np.full((8, 8, 3), 120, dtype=np.uint8)
        layout = self.make_layout(target)
        sources = [
            photomosaic.SourceImage("a", np.full_like(target, 40)),
            photomosaic.SourceImage("b", np.full_like(target, 160)),
        ]
        calculation = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(
                blend_strength=0.5,
                correction_method="lab_mean_shift",
                correction_scope="matching",
            ),
        )
        self.assertEqual(calculation.target_cell_mean_lab.shape,
                         (len(calculation.cell_bounds), 3))
        preview = photomosaic.build_preview_data(layout, "target", target, sources,
                                                 photomosaic.AssignmentSettings(
                                                     blend_strength=0.5,
                                                     correction_method="lab_mean_shift",
                                                     correction_scope="matching",
                                                 ))
        self.assertIsNotNone(preview.cost_calculation)
        self.assertTrue(all(np.isfinite(cell.cost) for cell in preview.cell_assignments))

    def test_actual_lab_quantization_and_gamut_clipping(self):
        lab = np.array([[[50.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]], dtype=np.float64)
        linear = photomosaic.lab_to_linear_srgb(lab)
        encoded = np.where(linear <= 0.0031308, linear * 12.92,
                           1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
        expected = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(photomosaic.lab_to_srgb(lab), expected)

        controlled = np.array([[[53.38896474111432, 0.0, 0.0]]], dtype=np.float64)
        controlled_linear = photomosaic.lab_to_linear_srgb(controlled)
        controlled_encoded = (1.055 * np.power(controlled_linear, 1.0 / 2.4) - 0.055) * 255.0
        self.assertTrue(np.all(np.abs(controlled_encoded - 127.5) < 0.00002))
        np.testing.assert_array_equal(
            photomosaic.lab_to_srgb(controlled),
            np.clip(np.rint(controlled_encoded), 0, 255).astype(np.uint8),
        )

        clipped = photomosaic.lab_to_linear_srgb(np.array([
            [[-100.0, 0.0, 0.0]], [[1000.0, 0.0, 0.0]],
        ], dtype=np.float64))
        np.testing.assert_array_equal(clipped[0, 0], np.zeros(3, dtype=np.float64))
        np.testing.assert_array_equal(clipped[1, 0], np.ones(3, dtype=np.float64))
        np.testing.assert_array_equal(photomosaic.lab_to_srgb(np.array([[[1000.0, 0.0, 0.0]]], dtype=np.float64)), [[[255, 255, 255]]])

    def test_strengths_retain_detail_below_one_and_preserve_zero(self):
        source = np.array([
            [[20, 220, 180], [220, 20, 80]],
            [[10, 230, 170], [230, 10, 90]],
        ], dtype=np.uint8)
        target_mean_lab = (50.0, 0.0, 0.0)

        zero = photomosaic.lab_mean_shift_rgb(source, target_mean_lab, 0.0)
        half = photomosaic.lab_mean_shift_rgb(source, target_mean_lab, 0.5)
        intermediate = photomosaic.lab_mean_shift_rgb(source, target_mean_lab, 0.25)
        full = photomosaic.lab_mean_shift_rgb(source, target_mean_lab, 1.0)

        np.testing.assert_array_equal(zero, source)
        self.assertFalse(np.array_equal(full, source))
        self.assertGreater(len(np.unique(full.reshape(-1, 3), axis=0)), 1)
        self.assertGreater(len(np.unique(half.reshape(-1, 3), axis=0)), 1)
        self.assertGreater(len(np.unique(intermediate.reshape(-1, 3), axis=0)), 1)
        self.assertFalse(np.array_equal(intermediate, half))
        self.assertFalse(np.array_equal(half, full))

    def test_matching_lab_descriptor_matches_rendered_corrected_pixels(self):
        target = np.full((8, 8, 3), (100, 130, 160), dtype=np.uint8)
        rng = np.random.default_rng(7)
        source = rng.integers(0, 256, (8, 16, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(source.shape[1], source.shape[0])], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        sources = [photomosaic.SourceImage("source", source)]
        settings = photomosaic.AssignmentSettings(
            blend_strength=0.5,
            correction_method="lab_mean_shift",
            correction_scope="matching",
        )
        direct = photomosaic.calculate_costs(layout, target, sources, settings)
        preview = photomosaic.build_preview_data(layout, "target", target, sources, settings)

        np.testing.assert_array_equal(direct.costs, preview.cost_calculation.costs)
        np.testing.assert_array_equal(direct.target_cell_mean_lab,
                                      preview.cost_calculation.target_cell_mean_lab)

        cell = preview.cell_assignments[0]
        rendered = photomosaic.lab_mean_shift_rgb(source[cell.crop.bounds.y0:cell.crop.bounds.y1,
                                                           cell.crop.bounds.x0:cell.crop.bounds.x1],
                                                  cell.target_cell_mean_lab, 0.5)
        rendered_descriptor = photomosaic.spatial_descriptor(rendered)
        difference = preview.cost_calculation.target_descriptors[0] - rendered_descriptor
        expected_cost = np.mean(2 * difference[..., 0] ** 2
                                + difference[..., 1] ** 2
                                + difference[..., 2] ** 2)
        self.assertAlmostEqual(cell.cost, expected_cost, places=10)

    def test_direct_lazy_parity_and_lab_descriptor_cache_invalidation(self):
        target = np.full((8, 8, 3), (100, 130, 160), dtype=np.uint8)
        rng = np.random.default_rng(19)
        source = rng.integers(0, 256, (8, 16, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(source.shape[1], source.shape[0])], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=source,
                                   path="/tmp/stage7-source.jpg"),
            content_hash="stage7-source-hash",
            included=True,
        )
        sources = [photomosaic.SourceImage("source", source)]
        settings = photomosaic.AssignmentSettings(
            blend_strength=0.5,
            correction_method="lab_mean_shift",
            correction_scope="matching",
            descriptor_chunk_pixels=64,
        )

        direct = photomosaic.calculate_costs(layout, target, sources, settings)
        lazy = photomosaic.calculate_costs_from_items(layout, target, [item], settings)
        np.testing.assert_array_equal(direct.costs, lazy.costs)
        np.testing.assert_array_equal(direct.target_descriptors, lazy.target_descriptors)
        np.testing.assert_array_equal(direct.target_cell_mean_lab, lazy.target_cell_mean_lab)

        cache = OrderedDict()
        first_stats = {"hits": 0, "misses": 0}
        photomosaic.calculate_costs_from_items(layout, target, [item], settings,
                                               descriptor_cache=cache,
                                               descriptor_cache_stats=first_stats)
        self.assertGreater(first_stats["misses"], 0)
        keys = tuple(cache.keys())
        self.assertTrue(all(len(key) >= 26 for key in keys))
        self.assertTrue(all(key[21] == photomosaic.CORRECTION_VERSION for key in keys))
        self.assertTrue(all(key[22] == "lab_mean_shift" for key in keys))

        changed_target = target.copy()
        changed_target[..., 0] = np.clip(changed_target[..., 0] + 3, 0, 255)
        changed_stats = {"hits": 0, "misses": 0}
        photomosaic.calculate_costs_from_items(layout, changed_target, [item], settings,
                                               descriptor_cache=cache,
                                               descriptor_cache_stats=changed_stats)
        changed_keys = tuple(cache.keys())
        self.assertGreater(changed_stats["misses"], 0)
        self.assertTrue(any(key[-1] != old_key[-1]
                            for key in changed_keys for old_key in keys
                            if key[:-1] == old_key[:-1]))

        with patch.object(assignment_module, "CORRECTION_VERSION", photomosaic.CORRECTION_VERSION + 1):
            version_stats = {"hits": 0, "misses": 0}
            photomosaic.calculate_costs_from_items(layout, changed_target, [item], settings,
                                                   descriptor_cache=cache,
                                                   descriptor_cache_stats=version_stats)
            self.assertGreater(version_stats["misses"], 0)

    def test_full_color_default_preserves_historical_linear_blend_bytes_and_identity(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.flip(target, axis=1).copy()
        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        sources = [photomosaic.SourceImage("source", source)]

        default_preview = photomosaic.build_preview_data(layout, "target", target, sources)
        historical_preview = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(
                blend_strength=0.0,
                image_mode="full_color",
                correction_method="linear_blend",
                correction_scope="matching",
            ),
        )
        self.assertEqual(default_preview.assignment.assignment_id,
                         historical_preview.assignment.assignment_id)
        np.testing.assert_array_equal(default_preview.cost_calculation.costs,
                                      historical_preview.cost_calculation.costs)
        np.testing.assert_array_equal(source, photomosaic.blend_rgb(source, (1.0, 1.0, 1.0), 0.0))
        np.testing.assert_array_equal(source, photomosaic.lab_mean_shift_rgb(source, (50.0, 0.0, 0.0), 0.0))

    def test_invalid_lab_and_pixel_values_are_rejected(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        for invalid_lab in (
            np.array([50.0, 0.0], dtype=np.float64),
            np.array([50.0, np.nan, 0.0], dtype=np.float64),
            np.array([50.0, np.inf, 0.0], dtype=np.float64),
        ):
            with self.subTest(invalid_lab=invalid_lab.tolist()), self.assertRaises(photomosaic.LayoutError):
                photomosaic.lab_mean_shift_rgb(rgb, invalid_lab, 0.5)

        for invalid_lab in (
            np.zeros((2, 2, 2), dtype=np.float64),
            np.full((2, 2, 3), np.nan, dtype=np.float64),
            np.full((2, 2, 3), np.inf, dtype=np.float64),
        ):
            with self.subTest(invalid_lab_shape_or_value=invalid_lab.shape), self.assertRaises(photomosaic.LayoutError):
                photomosaic.lab_to_linear_srgb(invalid_lab)

        for invalid_target in (
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.5, np.nan, 0.5], dtype=np.float64),
            np.array([0.5, np.inf, 0.5], dtype=np.float64),
            np.array([-0.01, 0.5, 0.5], dtype=np.float64),
            np.array([1.01, 0.5, 0.5], dtype=np.float64),
        ):
            with self.subTest(invalid_target=repr(invalid_target)), self.assertRaises(photomosaic.LayoutError):
                photomosaic.blend_rgb(rgb, invalid_target, 0.5)

        for invalid_chunk in (True, np.bool_(False), 0, -1, 1.5, np.nan):
            with self.subTest(invalid_chunk=repr(invalid_chunk)), self.assertRaises(photomosaic.LayoutError):
                photomosaic.lab_mean_shift_rgb(rgb, (50.0, 0.0, 0.0), 0.5, invalid_chunk)


if __name__ == "__main__":
    unittest.main()
