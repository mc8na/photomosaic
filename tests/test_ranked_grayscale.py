import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import photomosaic
from photomosaic import assignment


class RankedGrayscaleTests(unittest.TestCase):
    def fixtures(self, cell_count=4, source_count=8):
        target = np.zeros((8, 8 * cell_count, 3), dtype=np.uint8)
        for column in range(cell_count):
            target[:, column * 8:(column + 1) * 8] = column * 45
        sources = tuple(
            photomosaic.SourceImage(
                f"source-{index:03}", np.full((8, 8, 3), (index * 29) % 256, dtype=np.uint8),
            )
            for index in range(source_count)
        )
        layout = photomosaic.build_layout(
            target, [(8, 8)] * source_count, cell_count * 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=cell_count),
            source_capacity=cell_count,
        )
        return target, sources, layout

    def settings(self, **overrides):
        values = {
            "matching_algorithm": "ranked_grayscale",
            "image_mode": "grayscale",
            "ranked_candidate_window": 4,
        }
        values.update(overrides)
        return photomosaic.AssignmentSettings(**values)

    def test_settings_validate_ranked_contract_at_construction(self):
        self.assertEqual(photomosaic.AssignmentSettings().ranked_candidate_window, 32)
        self.assertEqual(assignment.MAX_RANKED_CANDIDATE_WINDOW, 256)
        for window in (0, 257, 1.5, True):
            with self.subTest(window=window), self.assertRaises(photomosaic.LayoutError):
                self.settings(ranked_candidate_window=window)
        for invalid in (
            {"image_mode": "full_color"},
            {"descriptor_mode": "multiscale"},
            {"blend_strength": 0.1},
            {"correction_method": "lab_mean_shift"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(photomosaic.LayoutError):
                self.settings(**invalid)

    def test_fixed_window_cost_storage_and_descriptor_extraction_bound(self):
        target, sources, layout = self.fixtures(cell_count=5, source_count=40)
        original = assignment._ranked_lstar_bins
        with patch("photomosaic.assignment._ranked_lstar_bins", wraps=original) as descriptors:
            calculation = photomosaic.calculate_costs(
                layout, target, sources, self.settings(ranked_candidate_window=3),
            )
        self.assertEqual(descriptors.call_count, len(layout.cells) + len(sources))
        self.assertIsInstance(calculation.costs, tuple)
        self.assertEqual(len(calculation.costs), len(layout.cells))
        self.assertEqual(tuple(len(row) for row in calculation.costs), (3,) * len(layout.cells))
        self.assertEqual(tuple(map(len, calculation.ranked_candidates)), (3,) * len(layout.cells))
        self.assertEqual(calculation.ranked_candidate_window, 3)

    def test_descriptor_averages_linear_rgb_before_lstar_in_chunks(self):
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[::2, ::2] = 255
        pixels[1::2, 1::2] = 255
        with patch("photomosaic.assignment.srgb_to_linear",
                   wraps=assignment.srgb_to_linear) as convert:
            descriptor = assignment._ranked_lstar_bins(
                pixels, photomosaic.CropBounds(0, 0, 8, 8), 1,
            )
        expected = photomosaic.linear_srgb_to_lab(np.array([0.5, 0.5, 0.5]))[0]
        self.assertAlmostEqual(descriptor[0], expected)
        self.assertNotAlmostEqual(descriptor[0], 50.0)
        self.assertTrue(all(call.args[0].shape[0] <= 1
                            for call in convert.call_args_list))

    def test_costs_use_fitted_geometry_for_each_cell_size(self):
        target = np.zeros((8, 19, 3), dtype=np.uint8)
        target[:, :9] = 70
        target[:, 9:] = 160
        pixels = np.full((8, 8, 3), 100, dtype=np.uint8)
        pixels[:2] = 255
        pixels[-2:] = 0
        items = [SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=pixels.copy(), size=(8, 8),
                                   path=f"/ranked/fit-{index}.png"),
            content_hash=f"fit-{index}", included=True,
        ) for index in range(2)]
        for fit_mode in ("fill", "pad"):
            with self.subTest(fit_mode=fit_mode):
                layout = photomosaic.build_layout(
                    target, [(8, 8)] * 2, 19, 8,
                    photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode=fit_mode,
                                               cell_limit=2),
                )
                self.assertEqual(len({(cell.width, cell.height) for cell in layout.cells}), 2)
                self.assertTrue(all(cell.width != cell.height for cell in layout.cells))
                with patch("photomosaic.assignment.source_from_pool_item",
                           wraps=assignment.source_from_pool_item) as load:
                    calculation = photomosaic.calculate_costs_from_items(
                        layout, target, items, self.settings(ranked_candidate_window=2),
                    )
                self.assertEqual(load.call_count, len(items))
                for row, cell in enumerate(layout.cells):
                    crop = calculation.crop_options[0][0].bounds
                    fitted = photomosaic.resize_fitted_tile(
                        pixels[crop.y0:crop.y1, crop.x0:crop.x1],
                        cell.width, cell.height, fit_mode,
                    )
                    descriptor = assignment._ranked_lstar_bins(
                        fitted, photomosaic.CropBounds(0, 0, cell.width, cell.height),
                        self.settings().descriptor_chunk_pixels,
                    )
                    difference = calculation.target_descriptors[row].reshape(-1) - descriptor
                    expected = float(np.dot(difference, difference) / 16)
                    np.testing.assert_allclose(calculation.costs[row], expected, atol=1e-10)

    def test_equal_luminance_hues_have_equal_ranked_lstar_and_crop_metadata_survives(self):
        red = np.full((8, 8, 3), (49, 0, 0), dtype=np.uint8)
        green = np.full((8, 8, 3), (0, 24, 0), dtype=np.uint8)
        red_lstar = assignment._ranked_lstar_bins(
            red, photomosaic.CropBounds(0, 0, 8, 8), 4,
        )
        green_lstar = assignment._ranked_lstar_bins(
            green, photomosaic.CropBounds(0, 0, 8, 8), 4,
        )
        np.testing.assert_allclose(red_lstar, green_lstar, atol=1e-3)

        target, sources, layout = self.fixtures(cell_count=2, source_count=2)
        items = []
        for index, source in enumerate(sources):
            items.append(SimpleNamespace(
                record=SimpleNamespace(
                    success=True, rgb_srgb=source.rgb,
                    path=f"/ranked/fixed-{index}.png", size=(8, 8),
                ),
                content_hash=f"ranked-fixed-{index}", included=True,
                crop_orientation_metadata=lambda: {
                    "crop_mode": "fixed", "tile_aspect": 1.0,
                    "crop_x": 0, "crop_y": 0, "crop_width": 1, "crop_height": 1,
                },
            ))
        preview = photomosaic.build_preview_data_from_items(
            layout, "target", target, items, self.settings(ranked_candidate_window=2),
        )
        self.assertTrue(all(cell.crop.position == "fixed"
                            for cell in preview.cell_assignments))
        self.assertEqual(len(preview.source_crop_metadata), 2)

    def test_pca_and_equal_rank_ties_are_repeatable(self):
        samples = np.zeros((5, 16), dtype=np.float64)
        samples[:, 0] = (-2, -1, 0, 1, 2)
        samples[:, 3] = (1, 0, 0, 0, 1)
        projections_a, components_a = assignment._ranked_pca(samples)
        projections_b, components_b = assignment._ranked_pca(samples.copy())
        np.testing.assert_array_equal(projections_a, projections_b)
        np.testing.assert_array_equal(components_a, components_b)
        for component in components_a:
            self.assertGreaterEqual(component[np.argmax(np.abs(component))], 0)

        target, sources, layout = self.fixtures(cell_count=4, source_count=4)
        target.fill(90)
        tied_sources = tuple(
            photomosaic.SourceImage(source_id, np.full((8, 8, 3), 90, dtype=np.uint8))
            for source_id in ("z", "a", "m", "b")
        )
        settings = self.settings(ranked_candidate_window=4)
        first = photomosaic.calculate_costs(layout, target, tied_sources, settings)
        second = photomosaic.calculate_costs(layout, target, tied_sources, settings)
        np.testing.assert_array_equal(first.costs, second.costs)
        self.assertEqual(first.ranked_candidates, second.ranked_candidates)
        self.assertEqual(
            photomosaic.solve_assignment(layout, "target", first,
                                         matching_algorithm="ranked_grayscale"),
            photomosaic.solve_assignment(layout, "target", second,
                                         matching_algorithm="ranked_grayscale"),
        )
        self.assertEqual(tuple(source for source in first.source_ids),
                         ("a", "b", "m", "z"))

    def test_capacity_modes_and_no_ranked_fallback(self):
        target, sources, layout = self.fixtures(cell_count=4, source_count=2)
        with self.assertRaisesRegex(
                photomosaic.LayoutError,
                "ranked_grayscale capacity infeasible: N=2 sources, M=4 cells, source_reuse_limit='one'"):
            photomosaic.calculate_costs(
                layout, target, sources,
                self.settings(source_reuse_limit="one", ranked_candidate_window=1),
            )
        for reuse, maximum in (("two", 2), ("three", 3), ("unlimited", 4)):
            with self.subTest(reuse=reuse):
                calculation = photomosaic.calculate_costs(
                    layout, target, sources,
                    self.settings(source_reuse_limit=reuse, ranked_candidate_window=2),
                )
                result = photomosaic.solve_assignment(
                    layout, "target", calculation, matching_algorithm="ranked_grayscale",
                    source_reuse_limit=reuse,
                )
                counts = {}
                for cell in result.cell_assignments:
                    counts[cell.source_id] = counts.get(cell.source_id, 0) + 1
                self.assertLessEqual(max(counts.values()), maximum)
                self.assertEqual(result.optimality_scope, "heuristic_ranked_assignment")
                self.assertEqual(result.algorithm_version, 1)

        costs = np.zeros((3, 1), dtype=np.float64)
        with self.assertRaisesRegex(photomosaic.LayoutError, "could not fill every cell"):
            assignment._ranked_assignment(
                costs, ((0,), (0,), (0,)), ("only",), "one",
            )

    def test_items_capacity_error_reports_ranked_dimensions_and_reuse(self):
        target, sources, layout = self.fixtures(cell_count=4, source_count=2)
        items = [SimpleNamespace(
            record=SimpleNamespace(
                success=True, rgb_srgb=source.rgb,
                path=f"/ranked/infeasible-{index}.png", size=(8, 8),
            ),
            content_hash=f"ranked-infeasible-{index}", included=True,
        ) for index, source in enumerate(sources)]
        with self.assertRaisesRegex(
                photomosaic.LayoutError,
                "ranked_grayscale capacity infeasible: N=2 sources, M=4 cells, source_reuse_limit='one'"):
            photomosaic.calculate_costs_from_items(
                layout, target, items, self.settings(source_reuse_limit="one"),
            )

    def test_items_check_largest_source_before_loading(self):
        target, _, layout = self.fixtures(cell_count=1, source_count=1)
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=None, size=(1000, 1000),
                                   path="/ranked/large.png"),
            content_hash="large", included=True,
        )
        with patch("photomosaic.assignment.source_from_pool_item") as load:
            with self.assertRaisesRegex(photomosaic.LayoutError, "working set requires"):
                photomosaic.calculate_costs_from_items(
                    layout, target, [item],
                    self.settings(descriptor_chunk_pixels=1, max_cost_matrix_bytes=100_000),
                )
            load.assert_not_called()

    def test_items_budget_includes_fitted_resize_intermediate(self):
        target = np.zeros((1, 1000, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(8, 8)], 1000, 1,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=None, size=(8, 8),
                                   path="/ranked/resize.png"),
            content_hash="resize", included=True,
        )
        with patch("photomosaic.assignment.source_from_pool_item") as load:
            with self.assertRaisesRegex(photomosaic.LayoutError, "working set requires"):
                photomosaic.calculate_costs_from_items(
                    layout, target, [item],
                    self.settings(descriptor_chunk_pixels=1, max_cost_matrix_bytes=100_000),
                )
            load.assert_not_called()

    def test_reuse_limit_override_uses_compact_cost_rows(self):
        target, sources, layout = self.fixtures(cell_count=4, source_count=4)
        calculation = photomosaic.calculate_costs(
            layout, target, sources,
            self.settings(source_reuse_limit="one", ranked_candidate_window=4),
        )
        for reuse in ("two", "unlimited"):
            result = photomosaic.solve_assignment(
                layout, "target", calculation, matching_algorithm="ranked_grayscale",
                source_reuse_limit=reuse,
            )
            self.assertEqual(len(result.cell_assignments), 4)
            self.assertLessEqual(max(
                sum(cell.source_id == source.source_id for cell in result.cell_assignments)
                for source in sources
            ), 2 if reuse == "two" else 4)

    def test_public_rank_targets_uses_ranked_preview_and_pruning(self):
        target, sources, _ = self.fixtures(cell_count=3, source_count=6)
        result = photomosaic.rank_targets(
            sources[:3], sources, 24, 8,
            layout_settings=photomosaic.LayoutSettings(tile_shape="square", cell_limit=3),
            assignment_settings=self.settings(ranked_candidate_window=3),
            top_k=1, prune=True,
        )
        self.assertTrue(result.results)
        self.assertTrue(all(item.assignment.optimality_scope == "heuristic_ranked_assignment"
                            for item in result.results))
        self.assertTrue(all(item.assignment.ranked_candidate_window == 3
                            for item in result.results))

    def test_window_one_and_maximum_preserve_configured_metadata(self):
        target, sources, layout = self.fixtures(cell_count=4, source_count=4)
        one = photomosaic.calculate_costs(
            layout, target, sources, self.settings(ranked_candidate_window=1),
        )
        self.assertEqual(tuple(len(row) for row in one.costs), (1,) * len(layout.cells))
        maximum = photomosaic.calculate_costs(
            layout, target, sources,
            self.settings(ranked_candidate_window=assignment.MAX_RANKED_CANDIDATE_WINDOW),
        )
        result = photomosaic.solve_assignment(
            layout, "target", maximum, matching_algorithm="ranked_grayscale",
        )
        self.assertIsInstance(maximum.costs, tuple)
        self.assertTrue(all(len(row) == len(sources) for row in maximum.costs))
        self.assertEqual(result.ranked_candidate_window, 256)
        self.assertEqual(result.ranked_candidate_count, len(layout.cells) * len(sources))
        self.assertEqual(result.distinct_source_count, len(set(
            cell.source_id for cell in result.cell_assignments
        )))
        self.assertTrue(all(cell.ranked_candidate_rank is not None
                            for cell in result.cell_assignments))

    def test_lazy_items_and_preview_use_compact_ranked_path(self):
        target, sources, layout = self.fixtures(cell_count=3, source_count=5)
        items = []
        for index, source in enumerate(sources):
            items.append(SimpleNamespace(
                record=SimpleNamespace(
                    success=True, rgb_srgb=source.rgb,
                    path=f"/ranked/source-{index}.png", size=(8, 8),
                ),
                content_hash=f"ranked-hash-{index}", included=True,
                crop_orientation_metadata=lambda: {},
            ))
        settings = self.settings(ranked_candidate_window=2)
        calc = photomosaic.calculate_costs_from_items(layout, target, items, settings)
        preview = photomosaic.build_preview_data_from_items(
            layout, "target", target, items, settings,
        )
        item_sources = tuple(photomosaic.source_from_pool_item(item) for item in items)
        self.assertEqual(tuple(len(row) for row in calc.costs), (2,) * len(layout.cells))
        self.assertEqual(preview.assignment.optimality_scope, "heuristic_ranked_assignment")
        self.assertEqual(preview.assignment.ranked_candidate_window, 2)
        self.assertEqual(preview.assignment, photomosaic.build_preview_data(
            layout, "target", target, item_sources, settings,
        ).assignment)

    def test_assignment_identity_includes_candidate_window(self):
        target, sources, layout = self.fixtures(cell_count=3, source_count=5)
        narrow = photomosaic.build_preview_data(
            layout, "target", target, sources, self.settings(ranked_candidate_window=2),
        ).assignment
        wide = photomosaic.build_preview_data(
            layout, "target", target, sources, self.settings(ranked_candidate_window=3),
        ).assignment
        self.assertNotEqual(narrow.assignment_id, wide.assignment_id)


if __name__ == "__main__":
    unittest.main()
