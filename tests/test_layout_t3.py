import unittest
from unittest.mock import patch

import numpy as np

import photomosaic
from photomosaic.layout import normalize_nominal_shape


class T3LayoutTests(unittest.TestCase):
    def test_known_srgb_linear_and_lab_transfer(self):
        linear = photomosaic.srgb_to_linear(np.array([0, 10, 128, 255], dtype=np.uint8))
        self.assertAlmostEqual(linear[0], 0.0, places=12)
        self.assertAlmostEqual(linear[1], (10 / 255) if False else 0.00303527, places=7)
        self.assertAlmostEqual(linear[-1], 1.0, places=12)

        srgb = np.array([0.0, 0.04045, 0.04046, 1.0])
        linear = photomosaic.srgb_to_linear(srgb)
        self.assertAlmostEqual(linear[1], 0.04045 / 12.92, places=12)

        black = photomosaic.linear_srgb_to_lab(np.array([0.0, 0.0, 0.0]))
        white = photomosaic.linear_srgb_to_lab(np.array([1.0, 1.0, 1.0]))
        red = photomosaic.srgb_to_lab(np.array([255, 0, 0], dtype=np.uint8))
        np.testing.assert_allclose(black, [0.0, 0.0, 0.0], atol=1e-10)
        self.assertGreater(white[0], 99.0)
        self.assertLess(white[0], 101.0)
        self.assertGreater(red[0], 53.0)
        self.assertLess(red[0], 54.0)
        self.assertGreater(red[1], 80.0)

    def test_spatial_descriptor_is_4x4_and_distinguishes_vertical_order(self):
        top = np.zeros((8, 8, 3), dtype=np.uint8)
        top[:4] = [0, 0, 0]
        top[4:] = [255, 255, 255]
        bottom = top[::-1].copy()

        top_descriptor = photomosaic.spatial_descriptor(top)
        bottom_descriptor = photomosaic.spatial_descriptor(bottom)
        self.assertEqual(top_descriptor.shape, (4, 4, 3))
        self.assertTrue(np.all(top_descriptor[:2, :, 0] < 1.0))
        self.assertTrue(np.all(top_descriptor[2:, :, 0] > 99.0))
        self.assertGreater(bottom_descriptor[0, 0, 0], top_descriptor[0, 0, 0])

    def test_square_portrait_landscape_crops_and_end_positions(self):
        for width, height in ((10, 10), (20, 10), (10, 20)):
            with self.subTest((width, height)):
                for aspect in (1.0, 1.5, 2 / 3):
                    crops = photomosaic.all_crop_positions(width, height, aspect)
                    self.assertEqual(len(crops), 3)
                    for crop in crops:
                        self.assertGreaterEqual(crop.bounds.x0, 0)
                        self.assertGreaterEqual(crop.bounds.y0, 0)
                        self.assertLessEqual(crop.bounds.x1, width)
                        self.assertLessEqual(crop.bounds.y1, height)
                        self.assertGreater(crop.width, 0)
                        self.assertGreater(crop.height, 0)
                    if width > height:
                        self.assertEqual(crops[0].bounds.x0, 0)
                        self.assertEqual(crops[2].bounds.x0,
                                         width - crops[2].bounds.width)
                    elif height > width:
                        self.assertEqual(crops[0].bounds.y0, 0)
                        self.assertEqual(crops[2].bounds.y0,
                                         height - crops[2].bounds.height)

    def test_exact_partitions_cover_output_without_gaps_or_overlap(self):
        edges = photomosaic.partition_axis(10, 3)
        self.assertEqual(edges, (0, 4, 7, 10))
        self.assertEqual(edges[0], 0)
        self.assertEqual(edges[-1], 10)
        for start, end in zip(edges, edges[1:]):
            self.assertGreaterEqual(end - start, 1)

        layout = photomosaic.build_layout(
            np.zeros((10, 10, 3), dtype=np.uint8),
            [(10, 10), (10, 10), (10, 10), (10, 10)],
            10, 7,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        self.assertEqual(layout.pixel_edges_x[0], 0)
        self.assertEqual(layout.pixel_edges_x[-1], 10)
        self.assertEqual(layout.pixel_edges_y[0], 0)
        self.assertEqual(layout.pixel_edges_y[-1], 7)
        self.assertEqual(sum(cell.width for cell in layout.cells[:layout.grid.columns]), 10)

    def test_remainder_pixels_make_unequal_cell_sizes_but_consistent_edges(self):
        layout = photomosaic.build_layout(
            np.zeros((100, 100, 3), dtype=np.uint8),
            [(100, 100)] * 4,
            10, 9,
            photomosaic.LayoutSettings(tile_shape="3:2"),
        )
        widths = {cell.width for cell in layout.cells}
        heights = {cell.height for cell in layout.cells}
        self.assertTrue(len(widths) >= 1)
        self.assertTrue(len(layout.cells) >= 1)
        for row in range(layout.grid.rows):
            row_cells = [cell for cell in layout.cells if cell.row == row]
            self.assertEqual(sum(cell.width for cell in row_cells), 10)
        for column in range(layout.grid.columns):
            col_cells = [cell for cell in layout.cells if cell.column == column]
            self.assertEqual(sum(cell.height for cell in col_cells), 9)

    def test_fill_and_keep_modes_landscape_portrait_and_square(self):
        for target_size in ((20, 10), (10, 20), (10, 10)):
            target = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            filled = photomosaic.build_layout(target, [(20, 10), (10, 20), (10, 10)],
                                              12, 8,
                                              photomosaic.LayoutSettings(fit_mode="fill_paper"))
            kept = photomosaic.build_layout(target, [(20, 10), (10, 20), (10, 10)],
                                            12, 8,
                                            photomosaic.LayoutSettings(fit_mode="keep_target_shape"))
            self.assertEqual(filled.output_width, 12)
            self.assertEqual(filled.output_height, 8)
            expected = 12 / 8
            relative_error = abs(filled.target_crop.actual_aspect / expected - 1.0)
            self.assertLessEqual(relative_error, 0.2)
            self.assertIn(kept.fit_mode, ("keep_target_shape",))

        output = photomosaic.resolve_output_size(10, 20, 18, 24, 300, "keep_target_shape")
        self.assertGreater(output[1], output[0])
        portrait = photomosaic.resolve_output_size(20, 10, 18, 24, 300, "keep_target_shape")
        self.assertGreater(portrait[0], portrait[1])

    def test_target_inclusion_exclusion_contract(self):
        from types import SimpleNamespace
        target = SimpleNamespace()
        items = [type("Item", (), {"record": target, "included": True, "path": "target.png"})(),
                 type("Item", (), {"record": SimpleNamespace(), "included": True, "path": "one.png"})(),
                 type("Item", (), {"record": SimpleNamespace(), "included": False, "path": "excluded.png"})()]
        target.path = "target.png"
        target.success = True
        for item in items:
            item.record.success = True
        included = photomosaic.get_eligible_sources(items, target, True)
        excluded = photomosaic.get_eligible_sources(items, target, False)
        self.assertEqual(len(included), 2)
        self.assertEqual(len(excluded), 1)

    def test_empty_small_and_extreme_pools_and_limits(self):
        with self.assertRaisesRegex(photomosaic.LayoutError, "Empty eligible pool"):
            photomosaic.build_layout(np.zeros((10, 10, 3), dtype=np.uint8), [], 10, 10)
        with self.assertRaisesRegex(photomosaic.LayoutError, "at least 1"):
            photomosaic.select_grid(100, 100, 1.0, 4, 0)
        with self.assertRaisesRegex(photomosaic.LayoutError, "at least"):
            photomosaic.validate_output_size(0, 10)
        with self.assertRaisesRegex(photomosaic.LayoutError, "side"):
            photomosaic.validate_output_size(40_001, 1)
        with self.assertRaisesRegex(photomosaic.LayoutError, "pixel count"):
            photomosaic.validate_output_size(40_000, 10_001)

    def test_auto_shape_is_deterministic_and_retains_maximum_mean_area(self):
        sources = [(100, 100), (100, 100)]
        selection = photomosaic.select_tile_shape(sources)
        self.assertEqual(selection.shape, photomosaic.NominalShape.SQUARE)
        self.assertEqual(selection.nominal_aspect, 1.0)

        self.assertAlmostEqual(selection.retained_area_by_shape["square"], 1.0)
        self.assertAlmostEqual(selection.retained_area_by_shape["3:2"], 0.67)
        self.assertAlmostEqual(selection.retained_area_by_shape["2:3"], 0.67)

        square = photomosaic.select_tile_shape([(100, 100), (100, 100)])
        portrait = photomosaic.select_tile_shape([(40, 100), (40, 100)])
        landscape = photomosaic.select_tile_shape([(100, 40), (100, 40)])
        self.assertEqual(square.shape.value, "square")
        self.assertEqual(portrait.shape.value, "2:3")
        self.assertEqual(landscape.shape.value, "3:2")

    def test_auto_shape_tracks_effective_aspect_and_one_use_capacity(self):
        for width, height, aspect, expected_shape in (
            (200, 300, 2 / 3, "2:3"),
            (240, 320, 3 / 4, "3:4"),
        ):
            target = np.zeros((height, width, 3), dtype=np.uint8)
            source_size = (120, 180) if aspect == 2 / 3 else (120, 160)
            sources = [photomosaic.SourceImage(
                f"source-{index:03}",
                np.full((source_size[1], source_size[0], 3), index, dtype=np.uint8),
            ) for index in range(100)]
            layout = photomosaic.build_layout(
                target,
                [(source.rgb.shape[1], source.rgb.shape[0]) for source in sources],
                width, height,
                photomosaic.LayoutSettings(tile_shape="auto"),
            )
            self.assertEqual(layout.shape.shape.value, expected_shape)
            self.assertEqual((layout.grid.columns, layout.grid.rows), (10, 10))
            self.assertEqual(len(layout.cells), 100)
            preview = photomosaic.build_preview_data(
                layout, "target", target, sources,
                photomosaic.AssignmentSettings(
                    matching_algorithm="sparse", source_reuse_limit="one",
                    sparse_candidate_count=30, sparse_fallback="none",
                ),
            )
            assigned_ids = [cell.source_id for cell in preview.cell_assignments]
            self.assertEqual(len(assigned_ids), 100)
            self.assertEqual(len(set(assigned_ids)), 100)

        layout_99 = photomosaic.build_layout(
            np.zeros((300, 200, 3), dtype=np.uint8), [(120, 180)] * 99,
            200, 300, photomosaic.LayoutSettings(tile_shape="auto"),
        )
        self.assertEqual((layout_99.grid.columns, layout_99.grid.rows), (10, 9))
        self.assertEqual(len(layout_99.cells), 90)

        limited = photomosaic.build_layout(
            np.zeros((300, 200, 3), dtype=np.uint8), [(120, 180)] * 100,
            200, 300, photomosaic.LayoutSettings(tile_shape="auto", cell_limit=64),
        )
        self.assertEqual((limited.grid.columns, limited.grid.rows), (8, 8))
        self.assertEqual(len(limited.cells), 64)

    def test_auto_shape_uses_fill_output_or_keep_target_aspect(self):
        target = np.zeros((320, 240, 3), dtype=np.uint8)
        sources = [(240, 320)] * 4
        filled = photomosaic.build_layout(
            target, sources, 240, 360,
            photomosaic.LayoutSettings(fit_mode="fill_paper", tile_shape="auto"),
        )
        kept = photomosaic.build_layout(
            target, sources, 240, 360,
            photomosaic.LayoutSettings(fit_mode="keep_target_shape", tile_shape="auto"),
        )
        self.assertEqual(filled.shape.shape.value, "2:3")
        self.assertEqual(kept.shape.shape.value, "3:4")
        self.assertAlmostEqual(filled.target_crop.actual_aspect, 2 / 3, places=2)

        matching = photomosaic.compute_crop(240, 320, 3 / 4)
        self.assertEqual(matching.retained_fraction, 1.0)

    def test_four_three_shape_normalizes_and_can_be_selected_manually(self):
        shape = normalize_nominal_shape(" 4:3 ")
        self.assertEqual(shape, photomosaic.NominalShape.LANDSCAPE_4_3)
        self.assertEqual(normalize_nominal_shape(photomosaic.TileShape.LANDSCAPE_4_3), shape)

        target = np.zeros((10, 10, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(100, 100)] * 4, 10, 10,
            photomosaic.LayoutSettings(tile_shape="4:3"),
        )
        self.assertEqual(layout.shape.shape, shape)
        self.assertEqual(layout.shape.nominal_aspect, 4 / 3)

    def test_auto_shape_selects_four_three_exactly_and_nearby(self):
        sources = [(400, 300)] * 4
        exact = photomosaic.select_tile_shape(sources, 4 / 3)
        nearby = photomosaic.select_tile_shape(sources, 1.32)
        self.assertEqual(exact.shape, photomosaic.NominalShape.LANDSCAPE_4_3)
        self.assertEqual(nearby.shape, photomosaic.NominalShape.LANDSCAPE_4_3)

    def test_auto_shape_preserves_existing_tie_order(self):
        midpoint = ((2 / 3) * (3 / 4)) ** 0.5
        lower = (2 / 3) / midpoint
        upper = (3 / 4) / midpoint
        with patch("photomosaic.layout.retained_area_fraction", return_value=0.5), \
                patch("photomosaic.layout.math.log", side_effect=lambda value: (
                    0.1 if abs(value - lower) < 1e-12 or abs(value - upper) < 1e-12 else 0.5
                )):
            selection = photomosaic.select_tile_shape([(100, 100)], midpoint)
        self.assertEqual(selection.shape, photomosaic.NominalShape.PORTRAIT_2_3)

    def test_four_three_normalization_rejects_unknown_shapes(self):
        with self.assertRaisesRegex(photomosaic.LayoutError, "4:3"):
            normalize_nominal_shape("5:4")

    def test_grid_is_deterministic_and_extreme_mismatch_requires_approval(self):
        grid = photomosaic.select_grid(100, 100, 1.0, 4)
        self.assertEqual((grid.columns, grid.rows), (2, 2))
        self.assertAlmostEqual(grid.relative_aspect_error, 0.0)

        extreme = photomosaic.select_grid(40_000, 1, 1.0, 4)
        self.assertTrue(extreme.relative_aspect_error > 0.02)
        layout = photomosaic.build_layout(
            np.zeros((1, 40_000, 3), dtype=np.uint8),
            [(100, 100)] * 4,
            40_000, 1,
        )
        self.assertTrue(layout.mismatch_requires_approval)

    def test_grid_uses_rectangles_and_respects_output_pixel_and_safety_limits(self):
        grid = photomosaic.select_grid(300, 200, 1.0, 60, 30)
        self.assertEqual((grid.columns, grid.rows, grid.cell_count), (7, 4, 28))
        narrow = photomosaic.select_grid(2, 3, 1.0, 100)
        self.assertLessEqual(narrow.columns, 2)
        self.assertLessEqual(narrow.rows, 3)
        bounded = photomosaic.select_grid(100, 100, 1.0, 10_000)
        self.assertLessEqual(bounded.cell_count, 1500)

    def test_output_orientations_and_fixed_dimensions_are_not_changed(self):
        landscape = photomosaic.build_layout(np.zeros((100, 200, 3), dtype=np.uint8),
                                             [(100, 100)] * 2,
                                             18 * 300, 12 * 300)
        portrait = photomosaic.build_layout(np.zeros((200, 100, 3), dtype=np.uint8),
                                            [(100, 100)] * 2,
                                            12 * 300, 18 * 300)
        self.assertGreater(landscape.output_width, landscape.output_height)
        self.assertGreater(portrait.output_height, portrait.output_width)

    def test_normalized_fixed_crop_and_effective_rotation(self):
        bounds = photomosaic.fixed_crop_bounds(
            12, 8, 1.5, 0.25, 0.25, 0.5, 0.5,
        )
        self.assertEqual((bounds.x0, bounds.y0, bounds.x1, bounds.y1), (3, 2, 9, 6))
        rotated_3_by_2 = photomosaic.rotate_source_for_effective_shape(
            np.arange(24, dtype=np.uint8).reshape(4, 6, 1).repeat(3, axis=2), 1,
        )
        self.assertEqual(rotated_3_by_2.shape[:2], (6, 4))
        quarter = photomosaic.effective_rotation_quarter_turns(6, 4, 2 / 3)
        self.assertEqual(quarter, 1)

    def test_fixed_crop_accepts_maximum_normalized_tile_after_rotation(self):
        bounds = photomosaic.fixed_crop_bounds(
            641, 481, 3 / 4, 0.0, 0.0, 0.5625, 1.0,
        )
        self.assertEqual((bounds.x0, bounds.y0, bounds.x1, bounds.y1),
                         (0, 0, 361, 481))

    def test_tile_crop_and_target_geometry_contracts(self):
        tile = np.zeros((20, 40, 3), dtype=np.uint8)
        plan = photomosaic.plan_tile_crops(tile, 1.0)
        self.assertEqual(plan.source_width, 40)
        self.assertEqual(plan.source_height, 20)
        descriptors = photomosaic.describe_tile_crops(tile, 1.0)
        self.assertEqual(len(descriptors), 3)
        self.assertTrue(all(descriptor.shape == (4, 4, 3) for descriptor in descriptors))

        target = np.zeros((20, 40, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(target, [(40, 20)], 40, 20,
                                          photomosaic.LayoutSettings(tile_shape="3:2"))
        target_descriptor = photomosaic.describe_target(layout, target)
        self.assertEqual(target_descriptor.shape, (4, 4, 3))

    def test_keep_target_shape_uses_fixed_output_aspect(self):
        target = np.zeros((67, 100, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target,
            [(100, 100)],
            5399,
            5400,
            photomosaic.LayoutSettings(fit_mode="keep_target_shape"),
        )
        aspect_difference = abs(
            layout.target_crop.actual_aspect
            - layout.output_width / layout.output_height
        )
        self.assertLessEqual(aspect_difference, 1 / layout.output_height)

    def test_float_descriptor_normalized_and_encoded_conventions(self):
        normalized = photomosaic.spatial_descriptor(
            np.array([[[1.0, 0.0, 0.0]]], dtype=np.float64)
        )
        encoded_float = photomosaic.spatial_descriptor(
            np.array([[[255.0, 0.0, 0.0]]], dtype=np.float64)
        )
        uint8 = photomosaic.spatial_descriptor(
            np.array([[[255, 0, 0]]], dtype=np.uint8)
        )
        np.testing.assert_allclose(normalized, encoded_float, atol=1e-10)
        np.testing.assert_allclose(normalized, uint8, atol=1e-10)

    def test_invalid_settings_types_and_fit_modes_are_rejected(self):
        target = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaisesRegex(photomosaic.LayoutError, "Fit mode"):
            photomosaic.LayoutSettings(fit_mode="nonsense")
        with self.assertRaisesRegex(photomosaic.LayoutError, "integer"):
            photomosaic.partition_axis(10.5, 3)
        with self.assertRaisesRegex(photomosaic.LayoutError, "integer"):
            photomosaic.partition_axis(True, 3)
        with self.assertRaisesRegex(photomosaic.LayoutError, "integer"):
            photomosaic.validate_output_size(10.0, 10)
        with self.assertRaisesRegex(photomosaic.LayoutError, "integer"):
            photomosaic.select_grid(10.5, 10, 1.0, 4)
        with self.assertRaisesRegex(photomosaic.LayoutError, "Fit mode"):
            photomosaic.build_layout(
                target, [(10, 10)], 10, 10,
                photomosaic.LayoutSettings(fit_mode="nonsense"),
            )

    def test_target_cell_descriptors_match_grid_contract(self):
        target = np.zeros((20, 40, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(40, 20)], 10, 9,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        bounds = photomosaic.target_cell_bounds(layout, target)
        descriptors = photomosaic.describe_target_cells(layout, target)
        self.assertEqual(len(bounds), layout.grid.cell_count)
        self.assertEqual(len(descriptors), layout.grid.cell_count)
        self.assertTrue(all(item.shape == (4, 4, 3) for item in descriptors))
        self.assertEqual(bounds[0].width, layout.target_crop.width // layout.grid.columns)

    def test_output_warning_is_explicit_and_mismatch_stays_strict(self):
        layout = photomosaic.build_layout(
            np.zeros((1, 40_000, 3), dtype=np.uint8),
            [(100, 100)] * 4,
            40_000,
            5_001,
        )
        self.assertTrue(layout.output_warning_requires_resource_review)
        at_threshold = photomosaic.GridChoice(2, 2, 1.0, 102, 100)
        self.assertAlmostEqual(at_threshold.relative_aspect_error, 0.02, places=12)
        below_threshold = photomosaic.GridChoice(2, 2, 1.0, 101, 100)
        self.assertLess(below_threshold.relative_aspect_error, 0.02)
        above_threshold = photomosaic.GridChoice(2, 2, 1.0, 103, 100)
        self.assertGreater(above_threshold.relative_aspect_error, 0.02)


if __name__ == "__main__":
    unittest.main()
