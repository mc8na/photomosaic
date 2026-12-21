import itertools
import unittest
from collections import OrderedDict
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import photomosaic
from photomosaic.layout import resize_fitted_tile


class T4AssignmentTests(unittest.TestCase):
    def make_layout(self, target, sources, width=8, height=8):
        return photomosaic.build_layout(
            target, [(item.shape[1], item.shape[0]) for item in sources], width, height,
            photomosaic.LayoutSettings(tile_shape="square"),
        )

    def test_greedy_rectangular_costs_ties_identity_and_exact_reference(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("s0", "s1", "s2")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        original = photomosaic.calculate_costs(layout, target, sources)
        epsilon = np.spacing(1.0)
        fixtures = (
            (np.array([[1.0, 1.0, 4.0], [1.0, 1.0, 4.0]]), ["s0", "s1"]),
            (np.array([[1.0, 1.0, 4.0], [1.0, 1.0 + epsilon, 4.0]]), ["s0", "s1"]),
            (np.array([[1.0 + epsilon, 1.0, 4.0], [2.0, 3.0, 4.0]]), ["s1", "s0"]),
            (np.array([[1.0, 2.0, 9.0], [1.5, 10.0, 8.0]]), ["s0", "s2"]),
        )
        for costs, expected in fixtures:
            with self.subTest(costs=costs):
                calculation = replace(original, costs=costs)
                greedy = photomosaic.solve_assignment(
                    layout, "target", calculation, matching_algorithm="greedy",
                )
                exact = photomosaic.solve_assignment(layout, "target", calculation)
                self.assertEqual([cell.source_id for cell in greedy.cell_assignments], expected)
                self.assertEqual(len(set(cell.source_id for cell in greedy.cell_assignments)), 2)
                self.assertEqual([cell.cost for cell in greedy.cell_assignments],
                                 [float(costs[row, calculation.source_ids.index(source_id)])
                                  for row, source_id in enumerate(expected)])
                self.assertEqual(greedy.total_cost, sum(cell.cost for cell in greedy.cell_assignments))
                self.assertGreaterEqual(greedy.total_cost + 1e-12 * max(1, exact.total_cost),
                                        exact.total_cost)
                self.assertEqual((greedy.matching_algorithm, greedy.algorithm_version,
                                  greedy.source_reuse_limit), ("greedy", 1, "one"))
                self.assertEqual((exact.matching_algorithm, exact.algorithm_version), ("exact", 1))
                self.assertNotEqual(greedy.assignment_id, exact.assignment_id)
                order = [2, 0, 1]
                reordered = replace(
                    calculation, source_ids=tuple(calculation.source_ids[index] for index in order),
                    costs=calculation.costs[:, order],
                    crop_indices=calculation.crop_indices[:, order],
                    crop_options=tuple(calculation.crop_options[index] for index in order),
                )
                self.assertEqual(greedy, photomosaic.solve_assignment(
                    layout, "target", reordered, matching_algorithm="greedy"))
                changed_costs = costs.copy()
                changed_costs[0, 2] += 1.0
                changed = photomosaic.solve_assignment(
                    layout, "target", replace(calculation, costs=changed_costs),
                    matching_algorithm="greedy")
                self.assertNotEqual(greedy.assignment_id, changed.assignment_id)

    def test_greedy_preview_preserves_costs_crops_and_default_exact(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"s{index}", np.full_like(target, index * 30))
                   for index in range(3)]
        layout = photomosaic.build_layout(target, [(16, 8)] * 3, 16, 8,
                                          photomosaic.LayoutSettings(tile_shape="square"))
        default = photomosaic.build_preview_data(layout, "target", target, sources)
        exact = photomosaic.build_preview_data(
            layout, "target", target, sources, photomosaic.AssignmentSettings(matching_algorithm="exact"))
        greedy = photomosaic.build_preview_data(
            layout, "target", target, list(reversed(sources)),
            photomosaic.AssignmentSettings(matching_algorithm="greedy"))
        self.assertEqual(default.assignment, exact.assignment)
        np.testing.assert_array_equal(default.cost_calculation.costs, greedy.cost_calculation.costs)
        np.testing.assert_array_equal(default.cost_calculation.crop_indices,
                                      greedy.cost_calculation.crop_indices)
        for cell in greedy.cell_assignments:
            column = greedy.cost_calculation.source_ids.index(cell.source_id)
            self.assertEqual(cell.crop, greedy.cost_calculation.crop_options[column][
                greedy.cost_calculation.crop_indices[cell.cell_index, column]])
            self.assertEqual(cell.cost, greedy.cost_calculation.costs[cell.cell_index, column])

    def test_greedy_lazy_items_match_preview_and_profile_solver(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        items = [SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=np.full_like(target, index * 40),
                                   path=f"/tmp/greedy-source-{index}.jpg"),
            content_hash=f"greedy-hash-{index}", included=True,
        ) for index in range(3)]
        sources = [photomosaic.source_from_pool_item(item) for item in items]
        layout = photomosaic.build_layout(target, [(16, 8)] * 3, 16, 8,
                                          photomosaic.LayoutSettings(tile_shape="square"))
        settings = photomosaic.AssignmentSettings(matching_algorithm="greedy")
        profile = {}
        lazy = photomosaic.build_preview_data_from_items(
            layout, "target", target, list(reversed(items)), settings, cost_profile=profile)
        direct = photomosaic.build_preview_data(layout, "target", target, sources, settings)
        self.assertEqual(lazy.assignment, direct.assignment)
        self.assertEqual(lazy.assignment.matching_algorithm, "greedy")
        self.assertIn("greedy_assignment_seconds", profile)
        self.assertEqual(profile["stable_assignment_seconds"], 0.0)

    def test_greedy_invalid_settings_and_infeasible_inputs_fail(self):
        for algorithm in ("greedy_swaps", "sparse", "other", None):
            with self.subTest(algorithm=algorithm), self.assertRaisesRegex(
                    photomosaic.LayoutError, "matching_algorithm"):
                photomosaic.AssignmentSettings(matching_algorithm=algorithm)
        for reuse in ("two", "three", "unlimited", 1, None):
            with self.subTest(reuse=reuse), self.assertRaisesRegex(
                    photomosaic.LayoutError, "source_reuse_limit"):
                photomosaic.AssignmentSettings(source_reuse_limit=reuse)
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"s{index}", target) for index in range(2)]
        layout = photomosaic.build_layout(target, [(16, 8)] * 2, 16, 8,
                                          photomosaic.LayoutSettings(tile_shape="square"))
        calculation = photomosaic.calculate_costs(layout, target, sources)
        undersized = replace(calculation, source_ids=calculation.source_ids[:1],
                             costs=calculation.costs[:, :1],
                             crop_indices=calculation.crop_indices[:, :1],
                             crop_options=calculation.crop_options[:1])
        with self.assertRaisesRegex(photomosaic.LayoutError, "at least the cell count"):
            photomosaic.solve_assignment(layout, "target", undersized, matching_algorithm="greedy")
        with self.assertRaisesRegex(photomosaic.LayoutError, "source_reuse_limit"):
            photomosaic.solve_assignment(layout, "target", calculation, source_reuse_limit="two")
        with self.assertRaises(photomosaic.LayoutError):
            photomosaic.solve_assignment(layout, "target", replace(
                calculation, costs=np.empty((0, 2), dtype=np.float64)), matching_algorithm="greedy")

    def test_lazy_pool_items_match_canonical_exact_costs(self):
        target = np.random.default_rng(20261220).integers(0, 256, (12, 8, 3), dtype=np.uint8)
        rgb_sources = [
            np.random.default_rng(100 + index).integers(0, 256, (10 + index, 7 + index, 3), dtype=np.uint8)
            for index in range(4)
        ]

        class Item:
            def __init__(self, index, rgb):
                self.record = SimpleNamespace(success=True, rgb_srgb=rgb, path=f"/tmp/source-{index}.jpg")
                self.content_hash = f"hash-{index}"
                self.included = True

            def release_full_resolution(self):
                self.record.rgb_srgb = None

        for tile_fit_mode in ("fill", "pad"):
            for blend in (0.0, 0.25):
                layout = photomosaic.build_layout(
                    target,
                    [(rgb.shape[1], rgb.shape[0]) for rgb in rgb_sources],
                    16,
                    16,
                    photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode=tile_fit_mode),
                )
                settings = photomosaic.AssignmentSettings(blend_strength=blend)
                items = [Item(index, rgb.copy()) for index, rgb in enumerate(rgb_sources)]
                ordered_items = sorted(items, key=photomosaic.source_item_id)
                source_images = [
                    photomosaic.SourceImage(
                        photomosaic.source_item_id(item),
                        item.record.rgb_srgb,
                    )
                    for item in ordered_items
                ]
                canonical = photomosaic.calculate_costs(layout, target, source_images, settings)
                lazy = photomosaic.calculate_costs_from_items(layout, target, items, settings)

                np.testing.assert_array_equal(lazy.costs, canonical.costs)
                np.testing.assert_array_equal(lazy.crop_indices, canonical.crop_indices)
                np.testing.assert_array_equal(lazy.target_descriptors, canonical.target_descriptors)
                np.testing.assert_array_equal(lazy.target_cell_mean_linear, canonical.target_cell_mean_linear)
                self.assertEqual(lazy.source_ids, canonical.source_ids)
                self.assertTrue(all(item.record.rgb_srgb is None for item in items))

                descriptor_cache = {}
                cache_stats = {"hits": 0, "misses": 0, "entries": 0, "bytes": 0}
                first_items = [Item(index, rgb.copy()) for index, rgb in enumerate(rgb_sources)]
                photomosaic.calculate_costs_from_items(layout, target, first_items, settings,
                                                       descriptor_cache=descriptor_cache,
                                                       descriptor_cache_stats=cache_stats)
                cached_items = [Item(index, rgb.copy()) for index, rgb in enumerate(rgb_sources)]
                cached = photomosaic.calculate_costs_from_items(
                    layout, target, cached_items, settings,
                    descriptor_cache=descriptor_cache,
                    descriptor_cache_stats=cache_stats,
                )
                self.assertGreater(len(descriptor_cache), 0)
                np.testing.assert_array_equal(cached.costs, canonical.costs)
                self.assertGreater(cache_stats["hits"], 0)
                self.assertEqual(cache_stats["bytes"], sum(map(len, descriptor_cache.values())))
                self.assertTrue(all(isinstance(value, bytes) for value in descriptor_cache.values()))

    def test_perfect_solid_color_match_scores_one_hundred(self):
        target = np.full((8, 8, 3), (30, 120, 220), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"source-{index}", target.copy()) for index in range(4)]
        layout = self.make_layout(target, [source.rgb for source in sources])

        preview = photomosaic.build_preview_data(layout, "target-1", target, sources)

        self.assertEqual(preview.assignment.relative_match_score, 100.0)
        self.assertEqual(preview.assignment.rmse, 0.0)
        self.assertEqual(len(preview.cell_assignments), layout.grid.cell_count)
        self.assertEqual(preview.target_crop, layout.target_crop)

    def test_surplus_sources_are_left_unused_and_each_source_is_unique(self):
        target = np.full((8, 8, 3), 80, dtype=np.uint8)
        sources = [
            photomosaic.SourceImage(f"id-{index}", np.full((8, 8, 3), index * 30, dtype=np.uint8))
            for index in range(7)
        ]
        layout = self.make_layout(target, [source.rgb for source in sources])
        result = photomosaic.build_preview_data(layout, "target", target, sources)
        selected = [assignment.source_id for assignment in result.cell_assignments]

        self.assertEqual(len(selected), layout.grid.cell_count)
        self.assertEqual(len(set(selected)), len(selected))
        self.assertEqual(len(set(source.source_id for source in sources) - set(selected)),
                         len(sources) - layout.grid.cell_count)

    def test_rectangular_assignment_matches_brute_force_and_relaxed_is_lower_bound(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        source_pixels = [
            np.full((8, 8, 3), value, dtype=np.uint8)
            for value in (0, 40, 100, 160, 230)
        ]
        sources = [photomosaic.SourceImage(f"s{index}", pixels)
                   for index, pixels in enumerate(source_pixels)]
        layout = self.make_layout(target, source_pixels)
        calculation = photomosaic.calculate_costs(layout, target, sources)
        result = photomosaic.solve_assignment(layout, "target", calculation)
        brute_force = min(
            sum(calculation.costs[row, column] for row, column in enumerate(columns))
            for columns in itertools.permutations(range(len(sources)), layout.grid.cell_count)
        )

        self.assertAlmostEqual(result.total_cost, brute_force, places=10)
        self.assertLessEqual(result.relaxed_total_cost, result.total_cost + 1e-12)
        self.assertGreaterEqual(result.relaxed_relative_match_score,
                                result.relative_match_score)

    def test_random_rectangular_optima_match_brute_force_exactly(self):
        rng = np.random.default_rng(20261220)
        for case in range(20):
            row_count = int(rng.integers(1, 5))
            column_count = int(rng.integers(row_count, 7))
            if case % 2:
                costs = rng.integers(0, 5, (row_count, column_count)).astype(np.float64)
            else:
                costs = rng.random((row_count, column_count), dtype=np.float64)
            source_ids = tuple(f"source-{index:02d}" for index in rng.permutation(column_count))
            selected = photomosaic.assignment._stable_assignment(costs, source_ids)
            optimum = min(
                (sum((Fraction.from_float(float(costs[row, column]))
                      for row, column in enumerate(columns)), Fraction()),
                 tuple(source_ids[column] for column in columns))
                for columns in itertools.permutations(range(column_count), row_count)
            )
            actual = (
                sum((Fraction.from_float(float(costs[row, column]))
                     for row, column in enumerate(selected)), Fraction()),
                tuple(source_ids[column] for column in selected),
            )
            self.assertEqual(actual, optimum)

    def test_lazy_cache_differential_across_fit_blend_and_chunk_settings(self):
        rng = np.random.default_rng(12062026)
        target = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
        pixels = [rng.integers(0, 256, (5 + index, 7 + index, 3), dtype=np.uint8)
                  for index in range(3)]

        class Item:
            def __init__(self, index, rgb):
                self.record = SimpleNamespace(success=True, rgb_srgb=rgb,
                                              path=f"/tmp/differential-{index}.jpg")
                self.content_hash = f"differential-hash-{index}"
                self.included = True

            def release_full_resolution(self):
                self.record.rgb_srgb = None

        for fit_mode in ("fill", "pad"):
            layout = photomosaic.build_layout(
                target, [(rgb.shape[1], rgb.shape[0]) for rgb in pixels], 8, 8,
                photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode=fit_mode,
                                           cell_limit=1),
            )
            for blend in (0.0, 0.25, 0.5):
                for chunk_size in (1, 3, 32, photomosaic.DEFAULT_DESCRIPTOR_CHUNK_PIXELS):
                    settings = photomosaic.AssignmentSettings(
                        blend_strength=blend, descriptor_chunk_pixels=chunk_size,
                    )
                    ordered = sorted(
                        [Item(index, rgb.copy()) for index, rgb in enumerate(pixels)],
                        key=photomosaic.source_item_id,
                    )
                    source_images = [photomosaic.SourceImage(
                        photomosaic.source_item_id(item), item.record.rgb_srgb,
                    ) for item in ordered]
                    canonical = photomosaic.calculate_costs(layout, target, source_images, settings)
                    descriptor_cache = {}
                    items = [Item(index, rgb.copy()) for index, rgb in enumerate(pixels)]
                    cached = photomosaic.calculate_costs_from_items(
                        layout, target, items, settings,
                        descriptor_cache=descriptor_cache,
                    )
                    np.testing.assert_array_equal(cached.costs, canonical.costs)
                    np.testing.assert_array_equal(cached.crop_indices, canonical.crop_indices)
                    np.testing.assert_array_equal(cached.target_descriptors,
                                                  canonical.target_descriptors)
                    self.assertEqual(cached.source_ids, canonical.source_ids)

    def test_crop_and_assignment_ties_are_stable(self):
        target = np.full((8, 8, 3), 90, dtype=np.uint8)
        source_rgb = np.full((8, 16, 3), 90, dtype=np.uint8)
        sources = [photomosaic.SourceImage("z-source", source_rgb),
                   photomosaic.SourceImage("a-source", source_rgb.copy()),
                   photomosaic.SourceImage("m-source", source_rgb.copy()),
                   photomosaic.SourceImage("b-source", source_rgb.copy())]
        layout = self.make_layout(target, [source.rgb for source in sources])

        first = photomosaic.build_preview_data(layout, "target", target, sources)
        second = photomosaic.build_preview_data(layout, "target", target, list(reversed(sources)))

        self.assertEqual(first.assignment.assignment_id, second.assignment.assignment_id)
        self.assertEqual([item.source_id for item in first.cell_assignments],
                         [item.source_id for item in second.cell_assignments])
        self.assertTrue(all(item.crop.position == "center" for item in first.cell_assignments))
        self.assertEqual([item.source_id for item in first.cell_assignments],
                         sorted(item.source_id for item in first.cell_assignments))

    def test_blending_cost_matches_simulated_preview_pixels(self):
        target = np.full((8, 8, 3), (240, 20, 40), dtype=np.uint8)
        source = np.full((8, 8, 3), (20, 220, 180), dtype=np.uint8)
        sources = [photomosaic.SourceImage("source", source)]
        layout = self.make_layout(target, [source])
        no_blend = photomosaic.calculate_costs(layout, target, sources)
        blended = photomosaic.build_preview_data(
            layout, "target", target, sources,
            photomosaic.AssignmentSettings(blend_strength=0.5),
        )
        assignment = blended.cell_assignments[0]
        rendered_crop = photomosaic.blend_rgb(
            source[assignment.crop.bounds.y0:assignment.crop.bounds.y1,
                  assignment.crop.bounds.x0:assignment.crop.bounds.x1],
            assignment.target_cell_mean_linear, blended.blend_strength,
        )
        direct_descriptor = photomosaic.spatial_descriptor(rendered_crop)
        expected_cost = np.mean(
            2 * (blended.cost_calculation.target_descriptors[0, ..., 0] - direct_descriptor[..., 0]) ** 2
            + (blended.cost_calculation.target_descriptors[0, ..., 1] - direct_descriptor[..., 1]) ** 2
            + (blended.cost_calculation.target_descriptors[0, ..., 2] - direct_descriptor[..., 2]) ** 2
        )

        self.assertLess(blended.cost_calculation.costs[0, 0], no_blend.costs[0, 0])
        self.assertAlmostEqual(assignment.cost, expected_cost, places=10)
        np.testing.assert_array_equal(
            rendered_crop,
            photomosaic.blend_rgb(source, assignment.target_cell_mean_linear, 0.5),
        )
        np.testing.assert_array_equal(
            rendered_crop,
            photomosaic.blend_rgb(source, assignment.target_cell_mean_linear, 0.5,
                                  chunk_pixels=1),
        )

    def test_cost_uses_t3_linear_srgb_lab_descriptors_and_weighting(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        target[:4] = (255, 0, 0)
        target[4:] = (0, 0, 255)
        source = target[::-1].copy()
        layout = self.make_layout(target, [source])
        calculation = photomosaic.calculate_costs(
            layout, target, [photomosaic.SourceImage("source", source)],
        )
        crop = calculation.crop_options[0][int(calculation.crop_indices[0, 0])]
        target_descriptor = photomosaic.spatial_descriptor(target, calculation.cell_bounds[0])
        np.testing.assert_array_equal(
            calculation.target_descriptors[0],
            photomosaic.describe_target_cells(layout, target)[0],
        )
        source_descriptor = photomosaic.spatial_descriptor(source, crop)
        difference = target_descriptor - source_descriptor
        expected = np.mean(2 * difference[..., 0] ** 2
                           + difference[..., 1] ** 2 + difference[..., 2] ** 2)

        self.assertAlmostEqual(calculation.costs[0, 0], expected, places=10)
        self.assertGreater(calculation.costs[0, 0], 0)

    def test_start_and_end_crop_candidates_can_win(self):
        for expected_position, target_value in (("start", 20), ("end", 200)):
            with self.subTest(expected_position):
                target = np.full((8, 8, 3), target_value, dtype=np.uint8)
                source = np.empty((8, 24, 3), dtype=np.uint8)
                source[:, :8] = 20
                source[:, 8:16] = 100
                source[:, 16:] = 200
                layout = self.make_layout(target, [source])
                result = photomosaic.build_preview_data(
                    layout, "target", target, [photomosaic.SourceImage("source", source)],
                )
                self.assertEqual(result.cell_assignments[0].crop.position, expected_position)

    def test_descriptor_work_is_bounded_to_configured_pixel_chunks(self):
        target = np.full((16, 16, 3), 100, dtype=np.uint8)
        source = target[:, ::-1]
        layout = self.make_layout(target, [source])
        original = photomosaic.srgb_to_linear
        maximum_sample_pixels = 0

        def bounded_conversion(sample):
            nonlocal maximum_sample_pixels
            maximum_sample_pixels = max(maximum_sample_pixels, sample.shape[0])
            return original(sample)

        with patch("photomosaic.assignment.srgb_to_linear", side_effect=bounded_conversion):
            photomosaic.calculate_costs(
                layout, target, [photomosaic.SourceImage("source", source)],
                photomosaic.AssignmentSettings(descriptor_chunk_pixels=3),
            )

        self.assertLessEqual(maximum_sample_pixels, 3)

    def test_chunk_sizes_preserve_costs_and_matrix_memory_limit_is_enforced(self):
        target = np.full((8, 8, 3), 100, dtype=np.uint8)
        pixels = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (10, 100, 180, 240)]
        sources = [photomosaic.SourceImage(f"s{index}", image)
                   for index, image in enumerate(pixels)]
        layout = self.make_layout(target, pixels)
        ordinary = photomosaic.calculate_costs(layout, target, sources)
        chunked = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(cell_chunk_size=1, photo_chunk_size=1,
                                           descriptor_chunk_pixels=1),
        )

        np.testing.assert_array_equal(ordinary.costs, chunked.costs)
        with self.assertRaisesRegex(photomosaic.LayoutError, "exceeding the configured limit"):
            photomosaic.calculate_costs(
                layout, target, sources,
                photomosaic.AssignmentSettings(max_cost_matrix_bytes=1),
            )

    def test_zero_blend_prepared_source_reuse_preserves_exact_costs_and_crops(self):
        target = np.full((8, 16, 3), 90, dtype=np.uint8)
        pixels = [np.full((8, 16, 3), value, dtype=np.uint8)
                  for value in (10, 70, 150, 230)]
        sources = [photomosaic.SourceImage(f"source-{index}", image)
                   for index, image in enumerate(pixels)]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * len(sources), 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        original_descriptor = photomosaic.assignment._actual_crop_descriptor
        calls = []

        def count_descriptor(*arguments, **options):
            calls.append(arguments[0])
            return original_descriptor(*arguments, **options)

        with patch("photomosaic.assignment._actual_crop_descriptor", side_effect=count_descriptor):
            calculation = photomosaic.calculate_costs(layout, target, sources)

        expected_costs = np.empty_like(calculation.costs)
        expected_crops = np.empty_like(calculation.crop_indices)
        for cell_index in range(len(layout.cells)):
            for source_index, source in enumerate(sorted(sources, key=lambda item: item.source_id)):
                candidates = [
                    photomosaic.assignment._cost(
                        calculation.target_descriptors[cell_index],
                        original_descriptor(source.rgb, crop,
                                            layout.cells[cell_index] and calculation.cell_bounds[cell_index],
                                            None, 0.0,
                                            photomosaic.DEFAULT_DESCRIPTOR_CHUNK_PIXELS,
                                            layout.tile_fit_mode, layout.grid.nominal_aspect),
                    )
                    for crop in calculation.crop_options[source_index]
                ]
                expected_crops[cell_index, source_index] = int(np.argmin(candidates))
                expected_costs[cell_index, source_index] = min(candidates)

        self.assertEqual(len(layout.cells), 2)
        self.assertEqual(len(calls), len(sources) * 3)
        np.testing.assert_array_equal(calculation.costs, expected_costs)
        np.testing.assert_array_equal(calculation.crop_indices, expected_crops)

    def test_descriptor_cache_hits_misses_invalidation_and_bounded_eviction(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.flip(target, axis=1).copy()

        class Item:
            def __init__(self, rgb, content_hash):
                self.record = SimpleNamespace(success=True, rgb_srgb=rgb,
                                              path="/tmp/cache-source.jpg")
                self.content_hash = content_hash
                self.included = True

            def release_full_resolution(self):
                pass

        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        cache = OrderedDict()

        first_stats = {"hits": 0, "misses": 0, "bytes": 0}
        photomosaic.calculate_costs_from_items(
            layout, target, [Item(source, "hash-a")],
            photomosaic.AssignmentSettings(), descriptor_cache=cache,
            descriptor_cache_limit=3, descriptor_cache_stats=first_stats,
        )
        self.assertGreater(first_stats["misses"], 0)
        self.assertEqual(first_stats["hits"], 0)
        self.assertLessEqual(len(cache), 3)
        self.assertEqual(first_stats["bytes"], sum(map(len, cache.values())))
        self.assertTrue(all(isinstance(value, bytes) for value in cache.values()))

        hit_stats = {"hits": 0, "misses": 0, "bytes": 0}
        photomosaic.calculate_costs_from_items(
            layout, target, [Item(source, "hash-a")],
            photomosaic.AssignmentSettings(), descriptor_cache=cache,
            descriptor_cache_limit=3, descriptor_cache_stats=hit_stats,
        )
        self.assertGreater(hit_stats["hits"], 0)
        self.assertEqual(hit_stats["bytes"], sum(map(len, cache.values())))
        self.assertEqual(hit_stats["entries"], len(cache))

        changed_stats = {"hits": 0, "misses": 0, "bytes": 0}
        photomosaic.calculate_costs_from_items(
            layout, target, [Item(source, "hash-b")],
            photomosaic.AssignmentSettings(), descriptor_cache=cache,
            descriptor_cache_limit=1, descriptor_cache_stats=changed_stats,
        )
        self.assertGreater(changed_stats["misses"], 0)
        self.assertLessEqual(len(cache), 1)
        blended_stats = {"hits": 0, "misses": 0, "bytes": 0}
        photomosaic.calculate_costs_from_items(
            layout, target, [Item(source, "hash-b")],
            photomosaic.AssignmentSettings(blend_strength=0.25),
            descriptor_cache=cache, descriptor_cache_limit=1,
            descriptor_cache_stats=blended_stats,
        )
        self.assertGreater(blended_stats["misses"], 0)
        self.assertEqual(blended_stats["bytes"], sum(map(len, cache.values())))

    def test_descriptor_cache_entries_cannot_mutate_future_costs(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        source = np.random.default_rng(20261221).integers(0, 256, (8, 8, 3), dtype=np.uint8)
        layout = self.make_layout(target, [source])
        cache = {}
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=source,
                                   path="/tmp/immutable-cache-source.jpg"),
            content_hash="immutable-cache-hash",
            included=True,
        )
        first = photomosaic.calculate_costs_from_items(
            layout, target, [item],
            descriptor_cache=cache,
        )
        item.record.rgb_srgb = source
        second = photomosaic.calculate_costs_from_items(
            layout, target, [item],
            descriptor_cache=cache,
        )
        np.testing.assert_array_equal(second.costs, first.costs)
        with self.assertRaises(TypeError):
            cache[next(iter(cache))][0] = 0

    def test_descriptor_cache_invalidates_fit_and_chunk_settings(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.flip(target, axis=1).copy()
        cache = {}

        class Item:
            def __init__(self):
                self.record = SimpleNamespace(success=True, rgb_srgb=source,
                                              path="/tmp/geometry-cache-source.jpg")
                self.content_hash = "geometry-cache-hash"
                self.included = True

            def release_full_resolution(self):
                pass

        def calculate(fit_mode, chunk_pixels):
            layout = photomosaic.build_layout(
                target, [(8, 8)], 8, 8,
                photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode=fit_mode,
                                           cell_limit=1),
            )
            stats = {"hits": 0, "misses": 0, "entries": 0, "bytes": 0}
            result = photomosaic.calculate_costs_from_items(
                layout, target, [Item()],
                photomosaic.AssignmentSettings(descriptor_chunk_pixels=chunk_pixels),
                descriptor_cache=cache, descriptor_cache_stats=stats,
            )
            return result, stats

        _, initial = calculate("fill", 8)
        _, changed_fit = calculate("pad", 8)
        _, changed_chunk = calculate("pad", 3)
        self.assertGreater(initial["misses"], 0)
        self.assertGreater(changed_fit["misses"], 0)
        self.assertGreater(changed_chunk["misses"], 0)
        self.assertEqual(changed_chunk["bytes"], sum(map(len, cache.values())))

    def test_prepared_source_memory_is_included_in_cost_limit(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        source = np.zeros((200, 200, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(200, 200)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", tile_fit_mode="pad",
                                       cell_limit=1),
        )
        with self.assertRaisesRegex(photomosaic.LayoutError, "working set requires"):
            photomosaic.calculate_costs(
                layout, target, [photomosaic.SourceImage("source", source)],
                photomosaic.AssignmentSettings(descriptor_chunk_pixels=1,
                                               max_cost_matrix_bytes=100_000),
            )

        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=source,
                                   path="/tmp/large-cache-source.jpg"),
            content_hash="large-cache-source-hash",
            included=True,
        )
        with self.assertRaisesRegex(photomosaic.LayoutError, "working set requires"):
            photomosaic.calculate_costs_from_items(
                layout, target, [item],
                photomosaic.AssignmentSettings(descriptor_chunk_pixels=1,
                                               max_cost_matrix_bytes=100_000),
            )

    def test_resized_blend_costs_preserve_historical_exact_order(self):
        rng = np.random.default_rng(20261221)
        target = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        source = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8)
        for fit_mode in ("fill", "pad"):
            for strength in (0.25, 0.5):
                with self.subTest(fit_mode=fit_mode, strength=strength):
                    layout = photomosaic.build_layout(
                        target, [(20, 12)], 8, 8,
                        photomosaic.LayoutSettings(tile_shape="square",
                                                   tile_fit_mode=fit_mode,
                                                   cell_limit=1),
                    )
                    calculation = photomosaic.calculate_costs(
                        layout, target, [photomosaic.SourceImage("source", source)],
                        photomosaic.AssignmentSettings(blend_strength=strength),
                    )
                    prepared = (photomosaic.pad_tile_rgb(source, layout.grid.nominal_aspect)
                                if fit_mode == "pad"
                                else photomosaic.rotate_tile_for_shape(source, layout.grid.nominal_aspect))
                    cell = layout.cells[0]
                    expected_costs = []
                    for crop in calculation.crop_options[0]:
                        bounds = crop.bounds
                        pixels = prepared[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
                        resized = resize_fitted_tile(pixels, cell.width, cell.height, fit_mode)
                        quantized = photomosaic.blend_rgb(
                            resized, calculation.target_cell_mean_linear[0], strength,
                        )
                        descriptor = photomosaic.spatial_descriptor(quantized)
                        expected_costs.append(photomosaic.assignment._cost(
                            calculation.target_descriptors[0], descriptor,
                        ))
                    np.testing.assert_allclose(
                        calculation.costs[0, 0], min(expected_costs),
                        rtol=0, atol=1e-10,
                    )
                    self.assertEqual(int(calculation.crop_indices[0, 0]),
                                     int(np.argmin(expected_costs)))

    def test_empty_zero_extreme_and_invalid_inputs_fail_clearly(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        source = np.zeros_like(target)
        layout = self.make_layout(target, [source])
        with self.assertRaisesRegex(photomosaic.LayoutError, "at least the cell count"):
            photomosaic.calculate_costs(layout, target, [])
        with self.assertRaisesRegex(photomosaic.LayoutError, "zero cells"):
            photomosaic.calculate_costs(replace(layout, cells=()), target,
                                        [photomosaic.SourceImage("s", source)])
        with self.assertRaisesRegex(photomosaic.LayoutError, "uint8"):
            photomosaic.calculate_costs(layout, target.astype(np.float32),
                                        [photomosaic.SourceImage("s", source)])
        with self.assertRaisesRegex(photomosaic.LayoutError, "unique"):
            photomosaic.calculate_costs(layout, target, [
                photomosaic.SourceImage("same", source),
                photomosaic.SourceImage("same", source.copy()),
            ])
        with self.assertRaisesRegex(photomosaic.LayoutError, "Blend strength"):
            photomosaic.AssignmentSettings(blend_strength=0.51)
        with self.assertRaisesRegex(photomosaic.LayoutError, "integer"):
            photomosaic.AssignmentSettings(photo_chunk_size=0)
        with self.assertRaisesRegex(photomosaic.LayoutError, "stable target_id"):
            photomosaic.build_preview_data(layout, "", target,
                                           [photomosaic.SourceImage("s", source)])
        with self.assertRaisesRegex(photomosaic.LayoutError, "at least 1"):
            photomosaic.AssignmentSettings(descriptor_chunk_pixels=0)
        with self.assertRaisesRegex(photomosaic.LayoutError, "AssignmentSettings"):
            photomosaic.calculate_costs(layout, target, [photomosaic.SourceImage("s", source)], 0)
        with self.assertRaisesRegex(photomosaic.LayoutError, "SourceImage items"):
            photomosaic.calculate_costs(layout, target, [object()])

    def test_t2_pool_source_adapter_has_stable_path_sensitive_id(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        item = SimpleNamespace(
            record=SimpleNamespace(path="/tmp/one.png", success=True, rgb_srgb=rgb),
            included=True,
            content_hash="abc123",
        )

        first = photomosaic.source_from_pool_item(item)
        second = photomosaic.source_from_pool_item(item)
        other_path = SimpleNamespace(
            record=SimpleNamespace(path="/tmp/copy.png", success=True, rgb_srgb=rgb),
            included=True,
            content_hash="abc123",
        )

        self.assertEqual(first.source_id, second.source_id)
        self.assertNotEqual(first.source_id, photomosaic.source_item_id(other_path))

    def test_near_ties_preserve_primary_optimum_and_stable_source_order(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        source = np.zeros_like(target)
        sources = [photomosaic.SourceImage("s0", source),
                   photomosaic.SourceImage("s1", source),
                   photomosaic.SourceImage("s2", source)]
        layout = photomosaic.build_layout(target, [(16, 8), (16, 8), (16, 8)],
                                          16, 8, photomosaic.LayoutSettings(tile_shape="square"))
        calculation = photomosaic.calculate_costs(layout, target, sources)
        eps = np.spacing(1.0)
        near_tie_costs = np.array([
            [1.0, 1.0, 3.0],
            [1.0, 1.0 + eps, 3.0],
        ], dtype=np.float64)
        calculation = replace(calculation, costs=near_tie_costs,
                              crop_indices=np.zeros_like(calculation.crop_indices[:2]))
        result = photomosaic.solve_assignment(layout, "target", calculation)

        brute_force = min(
            sum(near_tie_costs[row, column] for row, column in enumerate(columns))
            for columns in itertools.permutations(range(3), 2)
        )
        chosen_total = sum(item.cost for item in result.cell_assignments)
        self.assertEqual(chosen_total, brute_force)
        self.assertEqual([item.source_id for item in result.cell_assignments], ["s1", "s0"])

    def test_dark_uint8_pixels_are_decoded_independently_of_chunk_size(self):
        target = np.ones((8, 8, 3), dtype=np.uint8)
        source = target.copy()
        source[0, 0] = 2
        layout = self.make_layout(target, [source])
        sources = [photomosaic.SourceImage("source", source)]
        small = photomosaic.calculate_costs(
            layout, target, sources, photomosaic.AssignmentSettings(descriptor_chunk_pixels=1)
        )
        large = photomosaic.calculate_costs(
            layout, target, sources, photomosaic.AssignmentSettings(descriptor_chunk_pixels=100)
        )
        np.testing.assert_allclose(small.costs, large.costs, rtol=0, atol=1e-14)
        np.testing.assert_allclose(small.target_cell_mean_linear[0],
                                   photomosaic.srgb_to_linear(target.astype(float) / 255).mean(axis=(0, 1)))
        np.testing.assert_allclose(small.target_descriptors[0], photomosaic.spatial_descriptor(target))
        np.testing.assert_allclose(photomosaic.srgb_to_linear(target),
                       photomosaic.srgb_to_linear(target.astype(float) / 255))
        np.testing.assert_array_equal(photomosaic.blend_rgb(target, (0, 0, 0), 0), target)

    def test_target_cells_with_zero_pixels_fail_clearly(self):
        target = np.zeros((1, 1, 3), dtype=np.uint8)
        source = np.zeros((8, 8, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"s{index}", source) for index in range(4)]
        layout = self.make_layout(target, [source] * 4)
        with self.assertRaisesRegex(photomosaic.LayoutError, "target cell has zero pixels"):
            photomosaic.calculate_costs(layout, target, sources)

    def test_cost_preview_metadata_and_malformed_cost_matrices_are_rejected(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage("source", target)]
        layout = self.make_layout(target, [target])
        preview = photomosaic.build_preview_data(layout, "target", target, sources)

        self.assertEqual(preview.cost_version, photomosaic.COST_VERSION)
        self.assertEqual(preview.score_version, photomosaic.SCORE_VERSION)
        self.assertEqual(preview.assignment.cost_version, photomosaic.COST_VERSION)
        self.assertEqual(preview.assignment.score_version, photomosaic.SCORE_VERSION)

        calculation = preview.cost_calculation
        for malformed_costs in (
            np.full(calculation.costs.shape, np.nan, dtype=np.float64),
            np.full(calculation.costs.shape, np.inf, dtype=np.float64),
            np.full(calculation.costs.shape, -1.0, dtype=np.float64),
            np.array([[1.0]], dtype=np.float32),
        ):
            with self.subTest(dtype=malformed_costs.dtype, shape=malformed_costs.shape):
                with self.assertRaisesRegex(photomosaic.LayoutError, "finite|float64"):
                    photomosaic.solve_assignment(
                        layout, "target", replace(calculation, costs=malformed_costs)
                    )

        with self.assertRaisesRegex(photomosaic.LayoutError, "unsupported cost version"):
            photomosaic.solve_assignment(
                layout, "target", replace(calculation, cost_version=999)
            )
        with self.assertRaisesRegex(photomosaic.LayoutError, "layout and source contracts"):
            photomosaic.solve_assignment(
                layout, "target", replace(calculation, crop_indices=np.full_like(calculation.crop_indices, 3))
            )
        with self.assertRaisesRegex(photomosaic.LayoutError, "finite|float64"):
            photomosaic.solve_assignment(layout, "target", replace(calculation, costs=[[0.0]]))
        with self.assertRaisesRegex(photomosaic.LayoutError, "source IDs"):
            photomosaic.solve_assignment(layout, "target", replace(calculation, source_ids=("",)))

    def test_blended_nonuniform_crop_matches_quantized_preview(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.arange(8 * 16 * 3, dtype=np.uint16).reshape(8, 16, 3).astype(np.uint8)
        layout = self.make_layout(target, [source])
        for strength in (0.01, 0.25, 0.5):
            with self.subTest(strength=strength):
                preview = photomosaic.build_preview_data(
                    layout, "target", target, [photomosaic.SourceImage("source", source)],
                    photomosaic.AssignmentSettings(blend_strength=strength, descriptor_chunk_pixels=3),
                )
                cell = preview.cell_assignments[0]
                bounds = cell.crop.bounds
                pixels = source[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
                blended = photomosaic.blend_rgb(pixels, cell.target_cell_mean_linear, strength, 1)
                difference = preview.cost_calculation.target_descriptors[0] - photomosaic.spatial_descriptor(blended)
                expected = np.mean(2 * difference[..., 0] ** 2 + difference[..., 1] ** 2 + difference[..., 2] ** 2)
                self.assertAlmostEqual(cell.cost, expected, places=10)
                self.assertEqual(cell.target_cell_bounds, photomosaic.target_cell_bounds(layout, target)[0])

    def test_memory_limit_and_large_rectangular_shape_are_explicit(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        source = np.zeros_like(target)
        sources = [photomosaic.SourceImage(f"s{index}", source) for index in range(100)]
        layout = photomosaic.build_layout(
            target, [source] * 100, 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        calculation = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(descriptor_chunk_pixels=1),
        )

        self.assertEqual(calculation.costs.shape,
                         (layout.grid.cell_count, len(sources)))
        self.assertEqual(calculation.costs.shape[1], 100)
        with self.assertRaisesRegex(photomosaic.LayoutError, "working set requires"):
            photomosaic.calculate_costs(
                layout, target, sources,
                photomosaic.AssignmentSettings(descriptor_chunk_pixels=1,
                                               max_cost_matrix_bytes=1),
            )


if __name__ == "__main__":
    unittest.main()