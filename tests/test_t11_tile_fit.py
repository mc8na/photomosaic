import tempfile
import unittest
from pathlib import Path

import numpy as np

import photomosaic


class T11TileFitTests(unittest.TestCase):
    def test_rotation_is_clockwise_and_does_not_mutate_source(self):
        source = np.arange(4 * 2 * 3, dtype=np.uint8).reshape(2, 4, 3)
        original = source.copy()

        portrait = photomosaic.rotate_tile_for_shape(source, 2 / 3)
        landscape = photomosaic.rotate_tile_for_shape(source, 3 / 2)

        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(portrait, np.rot90(original, k=3).copy())
        np.testing.assert_array_equal(landscape, original)

        portrait_source = np.rot90(original, k=3)
        np.testing.assert_array_equal(
            photomosaic.rotate_tile_for_shape(portrait_source, 3 / 2),
            np.rot90(portrait_source, k=3).copy(),
        )

    def test_portrait_landscape_square_and_mismatched_aspect_fitting(self):
        portrait = np.full((4, 2, 3), 10, dtype=np.uint8)
        landscape = np.full((2, 4, 3), 20, dtype=np.uint8)
        square = np.full((3, 3, 3), 30, dtype=np.uint8)

        cases = (
            (portrait, 2 / 3),
            (landscape, 3 / 2),
            (square, 1.0),
            (np.full((5, 3, 3), 40, dtype=np.uint8), 1.0),
        )
        for source, nominal in cases:
            with self.subTest(shape=source.shape[:2], nominal=nominal):
                filled = photomosaic.resize_fitted_tile(source, 12, 12, "fill")
                padded = photomosaic.resize_fitted_tile(source, 12, 12, "pad")
                self.assertEqual(filled.shape, (12, 12, 3))
                self.assertEqual(padded.shape, (12, 12, 3))

    def test_pad_uses_deterministic_padding_and_preserves_entire_photo(self):
        source = np.full((2, 4, 3), 200, dtype=np.uint8)
        padded = photomosaic.resize_fitted_tile(source, 6, 9, "pad")
        self.assertEqual(padded.shape, (9, 6, 3))

        # For a 2:3 cell, the 2:1 photo is centered with equal rows of padding.
        np.testing.assert_array_equal(padded[:3], np.full((3, 6, 3), 128, dtype=np.uint8))
        np.testing.assert_array_equal(padded[6:], np.full((3, 6, 3), 128, dtype=np.uint8))

    def test_fill_and_pad_are_distinct_and_share_same_shape_contract(self):
        source = np.full((2, 8, 3), 90, dtype=np.uint8)
        filled = photomosaic.resize_fitted_tile(source, 20, 30, "fill")
        padded = photomosaic.resize_fitted_tile(source, 20, 30, "pad")
        self.assertEqual(filled.shape, padded.shape)
        self.assertFalse(np.array_equal(filled, padded))

    def test_four_three_rotation_crop_and_fill_pad_geometry(self):
        aspect = 4 / 3
        self.assertEqual(photomosaic.effective_rotation_quarter_turns(8, 6, aspect), 0)
        self.assertEqual(photomosaic.effective_rotation_quarter_turns(6, 8, aspect), 1)

        landscape = np.full((6, 8, 3), 40, dtype=np.uint8)
        portrait = np.full((8, 6, 3), 80, dtype=np.uint8)
        self.assertEqual(photomosaic.rotate_tile_for_shape(landscape, aspect).shape, (6, 8, 3))
        rotated_portrait = photomosaic.rotate_tile_for_shape(portrait, aspect)
        self.assertEqual(rotated_portrait.shape, (6, 8, 3))
        self.assertEqual(photomosaic.compute_crop(12, 6, aspect).bounds.width, 8)
        self.assertEqual(photomosaic.compute_crop(12, 6, aspect).bounds.height, 6)

        layout = photomosaic.build_layout(
            np.zeros((6, 8, 3), dtype=np.uint8), [(8, 6)], 8, 6,
            photomosaic.LayoutSettings(tile_shape="4:3", tile_fit_mode="fill"),
        )
        self.assertEqual(layout.shape.shape.value, "4:3")
        self.assertAlmostEqual(layout.grid.nominal_aspect, aspect)
        self.assertEqual((layout.cells[0].width, layout.cells[0].height), (8, 6))

        mismatched = np.full((6, 12, 3), 120, dtype=np.uint8)
        filled = photomosaic.resize_fitted_tile(mismatched, 8, 6, "fill")
        padded = photomosaic.resize_fitted_tile(mismatched, 8, 6, "pad")
        self.assertEqual(filled.shape, (6, 8, 3))
        self.assertEqual(padded.shape, (6, 8, 3))
        self.assertFalse(np.array_equal(filled, padded))
        self.assertTrue(np.any(np.all(padded == 128, axis=2)))

    def test_grid_selects_largest_regular_grid_within_500_sources(self):
        grid = photomosaic.select_grid(2400, 3600, 2 / 3, 500)
        self.assertEqual((grid.columns, grid.rows), (22, 22))
        self.assertEqual(grid.cell_count, 484)
        self.assertLess(grid.relative_aspect_error, 0.02)
        self.assertTrue(grid.perfectly_fitted)

        xs = photomosaic.partition_axis(2400, 22)
        ys = photomosaic.partition_axis(3600, 22)
        self.assertEqual(xs[0], 0)
        self.assertEqual(xs[-1], 2400)
        self.assertEqual(ys[0], 0)
        self.assertEqual(ys[-1], 3600)

        layout = photomosaic.build_layout(
            np.zeros((3600, 2400, 3), dtype=np.uint8),
            [(300, 200)] * 500,
            2400,
            3600,
            photomosaic.LayoutSettings(tile_shape="2:3", tile_fit_mode="pad"),
        )
        self.assertEqual((layout.grid.columns, layout.grid.rows), (22, 22))
        self.assertEqual(layout.grid.cell_count, 484)
        self.assertEqual(layout.eligible_target_count, 500)
        self.assertEqual(layout.tile_fit_mode, "pad")

    def test_grid_edge_cases_and_mismatch_are_explained(self):
        for eligible in (1, 2, 4, 500):
            grid = photomosaic.select_grid(100, 100, 1.0, eligible)
            self.assertLessEqual(grid.cell_count, eligible)

        extreme = photomosaic.select_grid(40_000, 1, 2 / 3, 4)
        layout = photomosaic.build_layout(
            np.zeros((1, 40_000, 3), dtype=np.uint8),
            [(100, 100)] * 4,
            40_000,
            1,
            photomosaic.LayoutSettings(tile_shape="2:3"),
        )
        self.assertGreater(extreme.relative_aspect_error, 0.02)
        self.assertTrue(layout.mismatch_requires_approval)


if __name__ == "__main__":
    unittest.main()
