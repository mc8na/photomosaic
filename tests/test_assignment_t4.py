import itertools
import tempfile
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
    def make_layout(self, target, sources, width=8, height=8, cell_limit=None):
        return photomosaic.build_layout(
            target, [(item.shape[1], item.shape[0]) for item in sources], width, height,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=cell_limit),
        )

    def test_cost_progress_reports_each_source_and_is_bounded(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"s{index}", np.full_like(target, index * 40))
                   for index in range(3)]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        updates = []

        photomosaic.build_preview_data(
            layout, "target", target, sources,
            progress_callback=lambda update: updates.append(update),
        )

        self.assertGreaterEqual(len(updates), 3)
        self.assertTrue(all(update["completed"] <= update["total"] for update in updates))
        self.assertTrue(all(update["completed"] >= 1 for update in updates))
        self.assertEqual(updates[-1]["completed"], 3)
        self.assertEqual(updates[-1]["total"], 3)

    def test_greedy_rectangular_costs_ties_identity_and_exact_reference(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("s0", "s1", "s2")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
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
        for algorithm in ("other", None):
            with self.subTest(algorithm=algorithm), self.assertRaisesRegex(
                    photomosaic.LayoutError, "matching_algorithm"):
                photomosaic.AssignmentSettings(matching_algorithm=algorithm)
        for limit in (-1, 1.5, True, "1"):
            with self.subTest(limit=limit), self.assertRaisesRegex(
                    photomosaic.LayoutError, "swap_iteration_limit"):
                photomosaic.AssignmentSettings(swap_iteration_limit=limit)
        for reuse in ("four", 1, None):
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
        reused = photomosaic.solve_assignment(
            layout, "target", calculation, source_reuse_limit="two",
        )
        self.assertEqual(reused.source_reuse_limit, "two")
        with self.assertRaises(photomosaic.LayoutError):
            photomosaic.solve_assignment(layout, "target", replace(
                calculation, costs=np.empty((0, 2), dtype=np.float64)), matching_algorithm="greedy")

    def test_sparse_settings_coarse_score_and_deterministic_candidate_expansion(self):
        defaults = photomosaic.AssignmentSettings(matching_algorithm="sparse")
        self.assertEqual((defaults.sparse_candidate_count, defaults.sparse_fallback),
                         (20, "greedy_swaps"))
        for count in (0, -1, 1.5, True, "2"):
            with self.subTest(count=count), self.assertRaisesRegex(
                    photomosaic.LayoutError, "sparse_candidate_count"):
                photomosaic.AssignmentSettings(sparse_candidate_count=count)
        with self.assertRaisesRegex(photomosaic.LayoutError, "sparse_candidate_count"):
            photomosaic.AssignmentSettings(
                sparse_candidate_count=photomosaic.assignment.MAX_SPARSE_K + 1,
            )
        for fallback in ("exact", "greedy", "approximate", None):
            with self.subTest(fallback=fallback), self.assertRaisesRegex(
                    photomosaic.LayoutError, "sparse_fallback"):
                photomosaic.AssignmentSettings(sparse_fallback=fallback)

        target_descriptor = (np.zeros((1, 1, 3)), np.zeros((2, 2, 3)))
        source_descriptor = (np.ones((1, 1, 3)), np.ones((2, 2, 3)))
        expected = 0.625 * photomosaic.assignment._cost(*target_descriptor[:1], *source_descriptor[:1])
        expected += 0.375 * photomosaic.assignment._cost(target_descriptor[1], source_descriptor[1])
        self.assertEqual(photomosaic.assignment._coarse_descriptor_cost(
            target_descriptor, source_descriptor), expected)

        candidates, attempted = photomosaic.assignment._expanded_sparse_candidates(
            ((0, 1, 2), (0, 1, 2)), 3, 1,
        )
        self.assertEqual(attempted, (1, 2))
        self.assertEqual(candidates, ((0, 1), (0, 1)))
        self.assertTrue(photomosaic.assignment._has_complete_sparse_matching(candidates, 3))
        self.assertFalse(photomosaic.assignment._has_complete_sparse_matching(((0,), (0,)), 2))
        with self.assertRaisesRegex(photomosaic.LayoutError, "edge budget"):
            photomosaic.assignment._expanded_sparse_candidates(
                ((0, 1), (0, 1)), 2, 1, max_edges=1,
            )
        with self.assertRaisesRegex(photomosaic.LayoutError, "time budget"):
            photomosaic.assignment._stable_sparse_assignment(
                np.zeros((1, 1)), ((0,),), ("a",),
                deadline=photomosaic.assignment.time.perf_counter() - 1,
            )

    def test_sparse_matching_zero_costs_ties_rectangular_costs_and_source_order(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, np.full_like(target, shade))
                   for source_id, shade in (("c", 120), ("a", 30), ("b", 70))]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=3,
        )
        calculation = photomosaic.calculate_costs(layout, target, sources, settings)
        zero_costs = np.zeros_like(calculation.costs)
        zero_calculation = replace(calculation, costs=zero_costs)
        tied = photomosaic.solve_assignment(
            layout, "target", zero_calculation, matching_algorithm="sparse",
            sparse_candidate_count=3,
        )
        reordered_calculation = photomosaic.calculate_costs(
            layout, target, list(reversed(sources)), settings,
        )
        reordered = photomosaic.solve_assignment(
            layout, "target", replace(reordered_calculation,
                                       costs=np.zeros_like(reordered_calculation.costs)),
            matching_algorithm="sparse", sparse_candidate_count=3,
        )
        self.assertEqual([cell.source_id for cell in tied.cell_assignments], ["a", "b"])
        self.assertEqual(tied, reordered)
        self.assertEqual(tied.total_cost, 0.0)
        self.assertEqual(tied.sparse_attempted_k, (3,))
        self.assertEqual((tied.sparse_final_k, tied.sparse_edge_count,
                          tied.sparse_fallback_used), (3, 6, None))
        narrower_settings = replace(settings, sparse_candidate_count=2)
        narrower_calculation = photomosaic.calculate_costs(
            layout, target, sources, narrower_settings,
        )
        narrower_costs = np.full_like(narrower_calculation.costs, np.nan)
        narrower_crop_indices = np.full_like(narrower_calculation.crop_indices, 255)
        for row, choices in enumerate(narrower_calculation.sparse_candidates):
            narrower_costs[row, list(choices)] = 0.0
            narrower_crop_indices[row, list(choices)] = 0
        narrower = photomosaic.solve_assignment(
            layout, "target", replace(narrower_calculation,
                                       costs=narrower_costs,
                                       crop_indices=narrower_crop_indices),
            matching_algorithm="sparse", sparse_candidate_count=2,
        )
        self.assertEqual((narrower.sparse_final_k, narrower.sparse_edge_count), (2, 4))
        self.assertNotEqual(tied.assignment_id, narrower.assignment_id)

        costs = np.array([[1.0, 8.0, 4.0], [7.0, 3.0, 0.0]])
        rectangular = photomosaic.solve_assignment(
            layout, "target", replace(calculation, costs=costs),
            matching_algorithm="sparse", sparse_candidate_count=3,
        )
        self.assertEqual([cell.source_id for cell in rectangular.cell_assignments], ["a", "c"])
        self.assertEqual([cell.cost for cell in rectangular.cell_assignments], [1.0, 0.0])
        self.assertEqual(rectangular.total_cost, 1.0)
        self.assertEqual(len({cell.source_id for cell in rectangular.cell_assignments}), 2)

    def test_sparse_only_detailed_scores_retained_edges(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(
            f"source-{index}", np.full_like(target, index * 45),
        ) for index in range(4)]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 4, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=2,
        )
        original = photomosaic.assignment._actual_crop_descriptor
        with patch("photomosaic.assignment._actual_crop_descriptor", wraps=original) as detailed:
            calculation = photomosaic.calculate_costs(layout, target, sources, settings)
        edge_count = sum(map(len, calculation.sparse_candidates))
        self.assertEqual(edge_count, 4)
        self.assertGreater(detailed.call_count, 0)
        self.assertLess(detailed.call_count, edge_count * 3)
        self.assertEqual(np.isfinite(calculation.costs).sum(), edge_count)
        self.assertEqual(np.isnan(calculation.costs).sum(),
                         calculation.costs.size - edge_count)
        result = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="sparse",
            sparse_candidate_count=2,
        )
        for row, assignment in enumerate(result.cell_assignments):
            column = calculation.source_ids.index(assignment.source_id)
            self.assertEqual(assignment.cost, calculation.costs[row, column])
            crop_index = calculation.crop_indices[row, column]
            self.assertEqual(assignment.crop, calculation.crop_options[column][crop_index])

        invalid_costs = calculation.costs.copy()
        absent_row, absent_column = np.argwhere(np.isnan(invalid_costs))[0]
        invalid_costs[absent_row, absent_column] = 0.0
        with self.assertRaisesRegex(photomosaic.LayoutError, "NaN on absent edges"):
            photomosaic.solve_assignment(
                layout, "target", replace(calculation, costs=invalid_costs),
                matching_algorithm="sparse", sparse_candidate_count=2,
            )
        empty_row = replace(calculation, sparse_candidates=((),) + calculation.sparse_candidates[1:])
        with self.assertRaisesRegex(photomosaic.LayoutError, "edge for every cell"):
            photomosaic.solve_assignment(
                layout, "target", empty_row, matching_algorithm="sparse",
                sparse_candidate_count=2,
            )

    def test_sparse_lazy_items_match_direct_costs_and_release_pixels(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        source_pixels = [np.full_like(target, shade) for shade in (0, 80, 180)]

        class Item:
            def __init__(self, index, pixels):
                self.pixels = pixels.copy()
                self.record = SimpleNamespace(
                    success=True, rgb_srgb=self.pixels.copy(),
                    path=f"/tmp/sparse-source-{index}.jpg", size=(16, 8),
                )
                self.content_hash = f"sparse-hash-{index}"
                self.included = True

            def load_full_resolution(self):
                self.record.rgb_srgb = self.pixels.copy()
                return self.record.rgb_srgb

            def release_full_resolution(self):
                self.record.rgb_srgb = None

        items = [Item(index, pixels.copy())
                 for index, pixels in enumerate(source_pixels)]
        sources = [photomosaic.source_from_pool_item(item) for item in items]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=2,
        )
        direct = photomosaic.calculate_costs(layout, target, sources, settings)
        lazy = photomosaic.calculate_costs_from_items(layout, target, items, settings)
        self.assertEqual(lazy.source_ids, direct.source_ids)
        self.assertEqual(lazy.sparse_candidates, direct.sparse_candidates)
        np.testing.assert_array_equal(lazy.crop_indices, direct.crop_indices)
        np.testing.assert_allclose(lazy.costs, direct.costs, rtol=0, atol=0, equal_nan=True)
        self.assertTrue(all(item.record.rgb_srgb is None for item in items))

    def test_sparse_persistent_descriptor_hits_skip_source_decode(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 3, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )

        class Item:
            def __init__(self, index):
                self.pixels = np.full_like(target, index * 50)
                self.record = SimpleNamespace(
                    success=True, rgb_srgb=self.pixels.copy(),
                    path=f"/tmp/sparse-cache-source-{index}.jpg", size=(16, 8),
                )
                self.content_hash = f"sparse-cache-hash-{index}"
                self.included = True
                self.decode_calls = 0

            def load_full_resolution(self):
                self.decode_calls += 1
                self.record.rgb_srgb = self.pixels.copy()
                return self.record.rgb_srgb

            def release_full_resolution(self):
                self.record.rgb_srgb = None

        items = [Item(index) for index in range(3)]
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=2,
        )
        with tempfile.TemporaryDirectory() as cache_root:
            cache = photomosaic.PrivateAnalysisCache(persistent_root=cache_root)
            try:
                first = photomosaic.calculate_costs_from_items(
                    layout, target, items, settings, persistent_descriptor_cache=cache,
                )
                for item in items:
                    item.record.rgb_srgb = None
                decode_counts = tuple(item.decode_calls for item in items)
                second = photomosaic.calculate_costs_from_items(
                    layout, target, items, settings, persistent_descriptor_cache=cache,
                )
                self.assertGreater(cache.descriptor_cache_stats()["hits"], 0)
                self.assertEqual(tuple(item.decode_calls for item in items), decode_counts)
                self.assertEqual(first.sparse_candidates, second.sparse_candidates)
                np.testing.assert_array_equal(first.crop_indices, second.crop_indices)
                np.testing.assert_allclose(first.costs, second.costs, rtol=0, atol=0, equal_nan=True)
            finally:
                cache.cleanup()

    def test_sparse_finite_and_unlimited_reuse_are_capacity_safe(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [
            photomosaic.SourceImage("a", target.copy()),
            photomosaic.SourceImage("b", np.full_like(target, 100)),
        ]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=1,
            source_reuse_limit="two",
        )
        calculation = photomosaic.calculate_costs(layout, target, sources, settings)
        self.assertEqual(calculation.sparse_candidates, ((0,), (0,)))
        finite = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="sparse",
            source_reuse_limit="two", sparse_candidate_count=1,
        )
        self.assertEqual([cell.source_id for cell in finite.cell_assignments], ["a", "a"])
        self.assertEqual(finite.repeated_source_counts, (("a", 2),))

        unlimited_calculation = photomosaic.calculate_costs(
            layout, target, sources,
            replace(settings, source_reuse_limit="unlimited"),
        )
        with patch("photomosaic.assignment._stable_sparse_assignment",
                   side_effect=AssertionError("unlimited reuse must not expand solver columns")):
            unlimited = photomosaic.solve_assignment(
                layout, "target", unlimited_calculation,
                matching_algorithm="sparse", source_reuse_limit="unlimited",
                sparse_candidate_count=1,
            )
        self.assertEqual([cell.source_id for cell in unlimited.cell_assignments], ["a", "a"])
        self.assertEqual(unlimited.sparse_edge_count, 2)
        self.assertEqual(unlimited.sparse_candidate_count, 1)

    def test_sparse_rejects_incomplete_solver_output(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        calculation = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(matching_algorithm="sparse", sparse_candidate_count=2),
        )
        with patch("photomosaic.assignment._stable_sparse_assignment", return_value=(0,)):
            with self.assertRaisesRegex(photomosaic.LayoutError, "complete assignment"):
                photomosaic.solve_assignment(
                    layout, "target", calculation, matching_algorithm="sparse",
                    sparse_candidate_count=2,
                )

    def test_sparse_fallback_policies_and_one_use_restriction(self):
        augmenting = photomosaic.assignment._sparse_greedy_swaps_assignment(
            np.array([[0.0, 1.0], [0.0, np.nan]]),
            ((0, 1), (0,)), ("a", "b"), 0,
        )
        self.assertEqual(augmenting, ((1, 0), 0))

        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        dense_calculation = photomosaic.calculate_costs(layout, target, sources)
        sparse_calculation = replace(
            dense_calculation, sparse_candidates=((0, 1), (0, 1)), sparse_attempted_k=(2,),
            sparse_final_k=2,
        )
        for fallback in ("greedy_swaps",):
            with self.subTest(fallback=fallback), patch(
                    "photomosaic.assignment._stable_sparse_assignment", return_value=None), patch(
                    "photomosaic.assignment._stable_assignment",
                    side_effect=AssertionError("Fast sparse must not invoke Exact")):
                result = photomosaic.solve_assignment(
                    layout, "target", sparse_calculation, matching_algorithm="sparse",
                    sparse_candidate_count=2, sparse_fallback=fallback,
                )
                self.assertEqual(result.matching_algorithm, "sparse")
                self.assertEqual(result.sparse_fallback_used, fallback)
                self.assertEqual(len({cell.source_id for cell in result.cell_assignments}), 2)

        tied = replace(sparse_calculation, costs=np.zeros_like(sparse_calculation.costs))
        swapped_ids = []
        swapped_assignments = []
        for limit in (0, 1):
            with patch("photomosaic.assignment._stable_sparse_assignment", return_value=None):
                result = photomosaic.solve_assignment(
                    layout, "target", tied, matching_algorithm="sparse",
                    sparse_candidate_count=2, sparse_fallback="greedy_swaps",
                    swap_iteration_limit=limit,
                )
            swapped_ids.append(result.assignment_id)
            swapped_assignments.append(result.cell_assignments)
        self.assertEqual(swapped_assignments[0], swapped_assignments[1])
        self.assertNotEqual(swapped_ids[0], swapped_ids[1])

        incomplete = replace(
            sparse_calculation,
            sparse_candidates=((0,), (0,)),
            costs=np.array([[dense_calculation.costs[0, 0], np.nan],
                            [dense_calculation.costs[1, 0], np.nan]], dtype=np.float64),
            crop_indices=np.array([[0, 255], [0, 255]], dtype=np.uint8),
            sparse_attempted_k=(1,), sparse_final_k=1,
        )
        with self.assertRaisesRegex(photomosaic.LayoutError, "retained graph"):
            photomosaic.solve_assignment(
                layout, "target", incomplete,
                matching_algorithm="sparse", sparse_candidate_count=1,
                sparse_fallback="greedy_swaps",
            )
        with self.assertRaisesRegex(photomosaic.LayoutError, "failed on a feasible"), patch(
                "photomosaic.assignment._stable_sparse_assignment", return_value=None):
            photomosaic.solve_assignment(
                layout, "target", sparse_calculation, matching_algorithm="sparse",
                sparse_candidate_count=2, sparse_fallback="none",
            )
        reused_sparse = photomosaic.solve_assignment(
            layout, "target", sparse_calculation, matching_algorithm="sparse",
            source_reuse_limit="two",
        )
        self.assertEqual(reused_sparse.source_reuse_limit, "two")

    def test_sparse_calculation_observes_cancellation_inside_crop_ranking(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=1,
        )

        class Cancellation:
            cancelled = False

            def is_set(self):
                return self.cancelled

        cancellation = Cancellation()
        original = photomosaic.assignment._actual_coarse_crop_descriptors

        def cancel_after_crop(*args, **kwargs):
            result = original(*args, **kwargs)
            cancellation.cancelled = True
            return result

        with patch("photomosaic.assignment._actual_coarse_crop_descriptors",
                   side_effect=cancel_after_crop):
            with self.assertRaisesRegex(photomosaic.LayoutError, "Cost construction cancelled"):
                photomosaic.calculate_costs(
                    layout, target, sources, settings, cancel_event=cancellation,
                )

    def test_sparse_calculation_observes_cancellation_during_target_mean(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=1,
            descriptor_chunk_pixels=1,
        )

        class Cancellation:
            cancelled = False

            def is_set(self):
                return self.cancelled

        cancellation = Cancellation()
        original_mean = photomosaic.assignment._mean_linear

        def cancel_during_mean(pixels, chunk_pixels, *, cancel_check=None):
            self.assertTrue(callable(cancel_check))
            checks = 0

            def cancel_after_first_chunk():
                nonlocal checks
                checks += 1
                if checks == 2:
                    cancellation.cancelled = True
                return cancel_check()

            return original_mean(pixels, chunk_pixels,
                                 cancel_check=cancel_after_first_chunk)

        with patch("photomosaic.assignment._mean_linear",
                   side_effect=cancel_during_mean):
            with self.assertRaisesRegex(photomosaic.LayoutError,
                                        "Cost construction cancelled"):
                photomosaic.calculate_costs(
                    layout, target, sources, settings, cancel_event=cancellation,
                )

    def test_greedy_swaps_improves_seed_respects_limit_and_is_deterministic(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        calculation = photomosaic.calculate_costs(layout, target, sources)
        calculation = replace(
            calculation, costs=np.array([[1.0, 2.0], [1.1, 100.0]], dtype=np.float64),
        )
        greedy = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="greedy",
        )
        zero_limit = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="greedy_swaps",
            swap_iteration_limit=0,
        )
        swapped = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="greedy_swaps",
            swap_iteration_limit=1,
        )

        self.assertEqual(zero_limit.total_cost, greedy.total_cost)
        self.assertEqual(zero_limit.swap_count, 0)
        self.assertAlmostEqual(swapped.total_cost, 3.1)
        self.assertEqual(swapped.swap_count, 1)
        self.assertLessEqual(swapped.total_cost, greedy.total_cost)
        self.assertEqual({cell.source_id for cell in swapped.cell_assignments},
                 {cell.source_id for cell in greedy.cell_assignments})
        self.assertEqual(len({cell.source_id for cell in swapped.cell_assignments}), 2)
        self.assertEqual((swapped.matching_algorithm, swapped.algorithm_version,
                          swapped.source_reuse_limit), ("greedy_swaps", 1, "one"))
        self.assertNotEqual(swapped.assignment_id, greedy.assignment_id)

        order = [1, 0]
        reordered = replace(
            calculation,
            source_ids=tuple(calculation.source_ids[index] for index in order),
            costs=calculation.costs[:, order],
            crop_indices=calculation.crop_indices[:, order],
            crop_options=tuple(calculation.crop_options[index] for index in order),
        )
        self.assertEqual(swapped, photomosaic.solve_assignment(
            layout, "target", reordered, matching_algorithm="greedy_swaps",
            swap_iteration_limit=1,
        ))
        self.assertNotEqual(swapped.assignment_id, photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="greedy_swaps",
            swap_iteration_limit=2,
        ).assignment_id)

    def test_greedy_swaps_ignores_ties_and_improvements_within_tolerance(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(source_id, target.copy())
                   for source_id in ("a", "b")]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        calculation = photomosaic.calculate_costs(layout, target, sources)
        for costs in (np.zeros((2, 2)),
                      np.array([[0.0, 0.0], [0.0, 1e-14]])):
            with self.subTest(costs=costs):
                result = photomosaic.solve_assignment(
                    layout, "target", replace(calculation, costs=costs),
                    matching_algorithm="greedy_swaps",
                )
                self.assertEqual(result.swap_count, 0)
                self.assertEqual([cell.source_id for cell in result.cell_assignments],
                                 ["a", "b"])

    def test_greedy_swaps_profile_records_solver_time_and_count(self):
        target = np.zeros((8, 16, 3), dtype=np.uint8)
        items = [SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=target.copy(),
                                   path=f"/tmp/swap-source-{index}.jpg"),
            content_hash=f"swap-hash-{index}", included=True,
        ) for index in range(2)]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * 2, 16, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        profile = {}
        preview = photomosaic.build_preview_data_from_items(
            layout, "target", target, items,
            photomosaic.AssignmentSettings(matching_algorithm="greedy_swaps"),
            cost_profile=profile,
        )
        self.assertEqual(preview.assignment.matching_algorithm, "greedy_swaps")
        self.assertIn("greedy_swaps_assignment_seconds", profile)
        self.assertEqual(profile["greedy_swaps_count"], preview.assignment.swap_count)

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

    def test_multiscale_descriptors_are_independent_pixel_means(self):
        fixtures = {}
        uniform = np.full((4, 4, 3), (30, 120, 220), dtype=np.uint8)
        fixtures["uniform"] = uniform
        horizontal = np.empty_like(uniform)
        vertical = np.empty_like(uniform)
        colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
        for index, color in enumerate(colors):
            horizontal[index, :, :] = color
            vertical[:, index, :] = color
        fixtures["horizontal"] = horizontal
        fixtures["vertical"] = vertical
        quadrant = np.empty_like(uniform)
        for row in range(2):
            for column in range(2):
                quadrant[row * 2:(row + 1) * 2,
                         column * 2:(column + 1) * 2] = colors[row * 2 + column]
        fixtures["quadrant"] = quadrant

        def direct_expected(pixels, parts):
            rows = np.array_split(pixels, parts, axis=0)
            return np.stack([
                np.stack([
                    photomosaic.linear_srgb_to_lab(
                        photomosaic.srgb_to_linear(block).mean(axis=(0, 1))
                    )
                    for block in np.array_split(row, parts, axis=1)
                ])
                for row in rows
            ])

        for name, pixels in fixtures.items():
            with self.subTest(fixture=name):
                descriptors = photomosaic.assignment._multiscale_descriptor_for_bounds(
                    pixels, photomosaic.CropBounds(0, 0, 4, 4), None, 0.0, 64,
                )
                self.assertEqual(tuple(item.shape for item in descriptors),
                                 ((1, 1, 3), (2, 2, 3), (4, 4, 3)))
                for descriptor, parts in zip(descriptors, (1, 2, 4)):
                    np.testing.assert_allclose(descriptor, direct_expected(pixels, parts),
                                               rtol=0, atol=1e-12)
                np.testing.assert_array_equal(descriptors[2], photomosaic.spatial_descriptor(pixels))

        small = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        small_descriptors = photomosaic.assignment._multiscale_descriptor_for_bounds(
            small, photomosaic.CropBounds(0, 0, 3, 2), None, 0.0, 64,
        )
        self.assertEqual(tuple(item.shape for item in small_descriptors),
                         ((1, 1, 3), (2, 2, 3), (4, 4, 3)))
        np.testing.assert_array_equal(small_descriptors[2], photomosaic.spatial_descriptor(small))
        np.testing.assert_array_equal(small_descriptors[2][0, :, :],
                                      small_descriptors[2][1, :, :])
        np.testing.assert_array_equal(small_descriptors[2][:, 1, :],
                                      small_descriptors[2][:, 2, :])

        tiny_target = np.array([[(12, 40, 220), (80, 160, 30), (240, 20, 90)]],
                               dtype=np.uint8)
        tiny_source = tiny_target[:, ::-1].copy()
        tiny_layout = photomosaic.build_layout(
            tiny_target, [(3, 1)], 3, 1,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        tiny_settings = photomosaic.AssignmentSettings(descriptor_mode="multiscale")
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=tiny_source,
                                   path="/tmp/tiny-multiscale-source.jpg"),
            content_hash="tiny-multiscale-source-hash",
            included=True,
        )
        source_id = photomosaic.source_item_id(item)
        direct = photomosaic.calculate_costs(
            tiny_layout, tiny_target,
            [photomosaic.SourceImage(source_id, tiny_source)], tiny_settings,
        )
        from_item = photomosaic.calculate_costs_from_items(
            tiny_layout, tiny_target, [item], tiny_settings,
        )
        tiny_pixels = tiny_target[direct.cell_bounds[0].y0:direct.cell_bounds[0].y1,
                                  direct.cell_bounds[0].x0:direct.cell_bounds[0].x1]
        tiny_linear = photomosaic.srgb_to_linear(tiny_pixels)
        expected_1x1 = photomosaic.linear_srgb_to_lab(tiny_linear.mean(axis=(0, 1)))
        expected_2x2 = np.stack((
            np.stack((photomosaic.linear_srgb_to_lab(tiny_linear[:, :2].mean(axis=(0, 1))),
                      photomosaic.linear_srgb_to_lab(tiny_linear[:, 2:].mean(axis=(0, 1))))),
            np.stack((photomosaic.linear_srgb_to_lab(tiny_linear[:, :2].mean(axis=(0, 1))),
                      photomosaic.linear_srgb_to_lab(tiny_linear[:, 2:].mean(axis=(0, 1))))),
        ))
        np.testing.assert_allclose(direct.target_descriptors[0][0], [[expected_1x1]],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(direct.target_descriptors[1][0], expected_2x2,
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal(from_item.costs, direct.costs)
        np.testing.assert_array_equal(from_item.crop_indices, direct.crop_indices)
        for item_scale, direct_scale in zip(from_item.target_descriptors,
                                            direct.target_descriptors):
            np.testing.assert_array_equal(item_scale, direct_scale)

    def test_multiscale_weighted_cost_ties_and_solver_compatibility(self):
        target = np.zeros((8, 8, 3), dtype=np.uint8)
        target[:4, :4] = (255, 0, 0)
        target[:4, 4:] = (0, 255, 0)
        target[4:, :4] = (0, 0, 255)
        target[4:, 4:] = (255, 255, 0)
        source = np.flip(target, axis=1).copy()
        sources = [photomosaic.SourceImage("a", source),
                   photomosaic.SourceImage("b", source.copy())]
        layout = self.make_layout(target, [source, source], cell_limit=1)
        calculation = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(descriptor_mode="multiscale"),
        )
        exact_4x4 = photomosaic.calculate_costs(layout, target, sources)
        explicit_4x4 = photomosaic.calculate_costs(
            layout, target, sources, photomosaic.AssignmentSettings(descriptor_mode="4x4"),
        )

        self.assertEqual(calculation.descriptor_mode, "multiscale")
        self.assertEqual(tuple(item.shape for item in calculation.target_descriptors),
                         ((1, 1, 1, 3), (1, 2, 2, 3), (1, 4, 4, 3)))
        self.assertFalse(any(item.flags.writeable for item in calculation.target_descriptors))
        np.testing.assert_array_equal(exact_4x4.costs, explicit_4x4.costs)
        np.testing.assert_array_equal(exact_4x4.target_descriptors,
                                      explicit_4x4.target_descriptors)

        crop = calculation.crop_options[0][int(calculation.crop_indices[0, 0])]
        source_descriptor = photomosaic.assignment._actual_crop_descriptor(
            source, crop, calculation.cell_bounds[0], None, 0.0,
            photomosaic.DEFAULT_DESCRIPTOR_CHUNK_PIXELS,
            layout.tile_fit_mode, layout.grid.nominal_aspect,
            descriptor_mode="multiscale",
        )
        target_descriptor = tuple(scale[0] for scale in calculation.target_descriptors)
        expected = sum(
            weight * photomosaic.assignment._cost(target_scale, source_scale)
            for weight, target_scale, source_scale in zip(
                (0.50, 0.30, 0.20), target_descriptor, source_descriptor,
            )
        )
        self.assertAlmostEqual(calculation.costs[0, 0], expected, places=10)
        self.assertEqual(calculation.costs[0, 0], calculation.costs[0, 1])

        exact = photomosaic.solve_assignment(layout, "target", calculation)
        greedy = photomosaic.solve_assignment(
            layout, "target", calculation, matching_algorithm="greedy",
        )
        self.assertEqual(exact.descriptor_mode, "multiscale")
        self.assertEqual(greedy.descriptor_mode, "multiscale")
        self.assertEqual(exact.total_cost, greedy.total_cost)
        self.assertNotEqual(exact.assignment_id, photomosaic.solve_assignment(
            layout, "target", exact_4x4,
        ).assignment_id)

    def test_descriptor_cache_separates_4x4_and_multiscale(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.flip(target, axis=1).copy()
        layout = self.make_layout(target, [source])
        cache = OrderedDict()
        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=source,
                                   path="/tmp/multiscale-cache-source.jpg"),
            content_hash="multiscale-cache-hash",
            included=True,
        )

        def calculate(mode):
            stats = {"hits": 0, "misses": 0, "entries": 0, "bytes": 0}
            result = photomosaic.calculate_costs_from_items(
                layout, target, [item],
                photomosaic.AssignmentSettings(descriptor_mode=mode),
                descriptor_cache=cache, descriptor_cache_stats=stats,
            )
            return result, stats

        regular, regular_stats = calculate("4x4")
        multiscale, multiscale_stats = calculate("multiscale")
        self.assertGreater(regular_stats["misses"], 0)
        self.assertGreater(multiscale_stats["misses"], 0)
        self.assertEqual(regular.descriptor_mode, "4x4")
        self.assertEqual(multiscale.descriptor_mode, "multiscale")
        self.assertTrue(all(isinstance(value, bytes) for value in cache.values()))
        self.assertTrue(any(key[2] == "4x4" for key in cache))
        self.assertTrue(any(key[2] == "multiscale" for key in cache))
        self.assertIn(16 * 3 * 8, {len(value) for value in cache.values()})
        self.assertIn((1 + 4 + 16) * 3 * 8,
                  {len(value) for value in cache.values()})
        self.assertEqual(multiscale_stats["bytes"], sum(map(len, cache.values())))
        np.testing.assert_array_equal(regular.costs, photomosaic.calculate_costs(
            layout, target, [photomosaic.SourceImage(photomosaic.source_item_id(item), source)],
        ).costs)
        np.testing.assert_array_equal(multiscale.costs, photomosaic.calculate_costs(
            layout, target, [photomosaic.SourceImage(photomosaic.source_item_id(item), source)],
            photomosaic.AssignmentSettings(descriptor_mode="multiscale"),
        ).costs)

    def test_grayscale_descriptors_costs_solvers_identity_and_cache(self):
        target = np.full((8, 8, 3), (255, 0, 0), dtype=np.uint8)
        near_equal_lightness = np.full((8, 8, 3), (0, 148, 0), dtype=np.uint8)
        darker = np.full((8, 8, 3), (0, 80, 0), dtype=np.uint8)
        sources = [photomosaic.SourceImage("red", target.copy()),
                   photomosaic.SourceImage("green-near", near_equal_lightness),
                   photomosaic.SourceImage("green-dark", darker)]
        layout = self.make_layout(target, [source.rgb for source in sources], cell_limit=1)
        full_color = photomosaic.calculate_costs(layout, target, sources)
        gray_4x4 = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(image_mode="grayscale"),
        )
        self.assertEqual(gray_4x4.target_descriptors.shape, (1, 4, 4, 1))
        self.assertEqual(gray_4x4.image_mode, "grayscale")
        red_index = gray_4x4.source_ids.index("red")
        near_index = gray_4x4.source_ids.index("green-near")
        dark_index = gray_4x4.source_ids.index("green-dark")
        self.assertLess(gray_4x4.costs[0, red_index], gray_4x4.costs[0, near_index])
        self.assertLess(gray_4x4.costs[0, near_index], gray_4x4.costs[0, dark_index])
        self.assertEqual(gray_4x4.costs[0, red_index], 0.0)
        near_descriptor = photomosaic.assignment._actual_crop_descriptor(
            near_equal_lightness, gray_4x4.crop_options[near_index][0],
            gray_4x4.cell_bounds[0], None, 0.0,
            photomosaic.DEFAULT_DESCRIPTOR_CHUNK_PIXELS,
            layout.tile_fit_mode, layout.grid.nominal_aspect,
            image_mode="grayscale",
        )
        np.testing.assert_allclose(gray_4x4.target_descriptors[0], near_descriptor,
                                   rtol=0, atol=0.1)
        self.assertLess(gray_4x4.costs[0, near_index], 0.01)
        self.assertEqual(gray_4x4.costs[0, near_index], photomosaic.assignment._cost(
            gray_4x4.target_descriptors[0],
            near_descriptor,
        ))
        self.assertNotEqual(
            photomosaic.solve_assignment(layout, "target", full_color).assignment_id,
            photomosaic.solve_assignment(layout, "target", gray_4x4).assignment_id,
        )

        for descriptor_mode in ("4x4", "multiscale"):
            for algorithm in ("exact", "greedy", "greedy_swaps", "sparse"):
                with self.subTest(descriptor_mode=descriptor_mode, algorithm=algorithm):
                    settings = photomosaic.AssignmentSettings(
                        descriptor_mode=descriptor_mode, image_mode="grayscale",
                        matching_algorithm=algorithm, sparse_candidate_count=1,
                        sparse_fallback="none",
                    )
                    calculation = photomosaic.calculate_costs(layout, target, sources, settings)
                    result = photomosaic.solve_assignment(
                        layout, "target", calculation, matching_algorithm=algorithm,
                        sparse_candidate_count=1, sparse_fallback="none",
                    )
                    self.assertEqual(len(result.cell_assignments), len(layout.cells))
                    self.assertEqual(result.image_mode, "grayscale")
                    self.assertEqual(result.descriptor_mode, descriptor_mode)

        gray_multi = photomosaic.calculate_costs(
            layout, target, sources,
            photomosaic.AssignmentSettings(image_mode="grayscale", descriptor_mode="multiscale"),
        )
        self.assertEqual(tuple(item.shape for item in gray_multi.target_descriptors),
                         ((1, 1, 1, 1), (1, 2, 2, 1), (1, 4, 4, 1)))
        default_result = photomosaic.solve_assignment(layout, "target", full_color)
        self.assertEqual(default_result.image_mode, "full_color")
        with self.assertRaises(photomosaic.LayoutError):
            photomosaic.AssignmentSettings(image_mode="sepia")
        grayscale_reuse = photomosaic.AssignmentSettings(
            image_mode="grayscale", source_reuse_limit="two",
        )
        self.assertEqual(grayscale_reuse.source_reuse_limit, "two")

        item = SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=near_equal_lightness,
                                   path="/tmp/grayscale-cache-source.jpg"),
            content_hash="grayscale-cache-hash", included=True,
        )
        cache = OrderedDict()
        for mode in ("full_color", "grayscale"):
            photomosaic.calculate_costs_from_items(
                layout, target, [item], photomosaic.AssignmentSettings(image_mode=mode),
                descriptor_cache=cache,
            )
        self.assertTrue(any(key[3] == "full_color" for key in cache))
        self.assertTrue(any(key[3] == "grayscale" for key in cache))

    def test_grayscale_descriptors_average_pixel_lightness_and_lazy_preview_solve(self):
        target = np.full((8, 16, 3), 119, dtype=np.uint8)
        mixed = np.zeros_like(target)
        mixed[:, 1::2] = 255
        sources = [photomosaic.SourceImage("a-mixed", mixed),
                   photomosaic.SourceImage("b-dark", np.zeros_like(target)),
                   photomosaic.SourceImage("c-light", np.full_like(target, 255))]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * len(sources), 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        pixel_lightness = photomosaic.linear_srgb_to_lab(
            photomosaic.srgb_to_linear(mixed.astype(np.float64) / 255.0)
        )[..., 0]
        self.assertAlmostEqual(float(pixel_lightness.mean()), 50.0, delta=1e-5)

        def expected_bins(lightness, parts):
            return np.array([
                [block.mean() for block in np.array_split(row, parts, axis=1)]
                for row in np.array_split(lightness, parts, axis=0)
            ])

        gray_4x4 = photomosaic.assignment._descriptor_for_bounds(
            mixed, photomosaic.CropBounds(0, 0, 16, 8), None, 0.0, 64, "grayscale",
        )
        gray_multiscale = photomosaic.assignment._multiscale_descriptor_for_bounds(
            mixed, photomosaic.CropBounds(0, 0, 16, 8), None, 0.0, 64, "grayscale",
        )
        np.testing.assert_allclose(gray_4x4[..., 0], expected_bins(pixel_lightness, 4),
                                   rtol=0, atol=1e-12)
        for descriptor, parts in zip(gray_multiscale, (1, 2, 4)):
            np.testing.assert_allclose(descriptor[..., 0],
                                       expected_bins(pixel_lightness, parts),
                                       rtol=0, atol=1e-12)

        target_mean = photomosaic.assignment._mean_linear(target, 64)
        quantized_blend = photomosaic.blend_rgb(mixed, target_mean, 0.25)
        blended_lightness = photomosaic.linear_srgb_to_lab(
            photomosaic.srgb_to_linear(quantized_blend.astype(np.float64) / 255.0)
        )[..., 0]
        blended_4x4 = photomosaic.assignment._descriptor_for_bounds(
            mixed, photomosaic.CropBounds(0, 0, 16, 8), target_mean, 0.25, 64,
            "grayscale",
        )
        blended_multiscale = photomosaic.assignment._multiscale_descriptor_for_bounds(
            mixed, photomosaic.CropBounds(0, 0, 16, 8), target_mean, 0.25, 64,
            "grayscale",
        )
        np.testing.assert_allclose(blended_4x4[..., 0],
                                   expected_bins(blended_lightness, 4),
                                   rtol=0, atol=1e-12)
        for descriptor, parts in zip(blended_multiscale, (1, 2, 4)):
            np.testing.assert_allclose(descriptor[..., 0],
                                       expected_bins(blended_lightness, parts),
                                       rtol=0, atol=1e-12)

        settings_list = (
            photomosaic.AssignmentSettings(image_mode="grayscale"),
            photomosaic.AssignmentSettings(image_mode="grayscale", descriptor_mode="multiscale"),
        )
        items = [SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=source.rgb,
                                   path=f"/tmp/grayscale-lazy-{index}.jpg"),
            content_hash=f"grayscale-lazy-{index}", included=True,
        ) for index, source in enumerate(sources)]
        sources = [photomosaic.SourceImage(photomosaic.source_item_id(item), source.rgb)
                   for item, source in zip(items, sources)]
        for settings in settings_list:
            with self.subTest(descriptor_mode=settings.descriptor_mode):
                direct = photomosaic.calculate_costs(layout, target, sources, settings)
                lazy = photomosaic.calculate_costs_from_items(layout, target, items, settings)
                self.assertEqual(lazy.image_mode, "grayscale")
                np.testing.assert_array_equal(lazy.costs, direct.costs)
                np.testing.assert_array_equal(lazy.crop_indices, direct.crop_indices)
                if settings.descriptor_mode == "4x4":
                    np.testing.assert_allclose(direct.target_descriptors[..., 0], 50.03,
                                               rtol=0, atol=0.1)
                    self.assertLess(direct.costs[0, direct.source_ids.index(
                        photomosaic.source_item_id(items[0]))], 0.01)
                else:
                    for scale in direct.target_descriptors:
                        np.testing.assert_allclose(scale[..., 0], 50.03,
                                                   rtol=0, atol=0.1)
                    self.assertLess(direct.costs[0, direct.source_ids.index(
                        photomosaic.source_item_id(items[0]))], 0.01)

                preview = photomosaic.build_preview_data_from_items(
                    layout, "target", target, items, settings,
                )
                direct_preview = photomosaic.build_preview_data(
                    layout, "target", target, sources, settings,
                )
                self.assertEqual(preview.image_mode, "grayscale")
                self.assertEqual(preview.assignment, direct_preview.assignment)
                self.assertEqual(len(preview.cell_assignments), len(layout.cells))
                self.assertEqual(len({cell.source_id for cell in preview.cell_assignments}),
                                 len(layout.cells))

    def test_grayscale_multislot_algorithms_swaps_and_sparse_expansion(self):
        target = np.full((8, 16, 3), 119, dtype=np.uint8)
        source_pixels = (target.copy(), np.zeros_like(target), np.full_like(target, 255))
        sources = [photomosaic.SourceImage(source_id, pixels)
                   for source_id, pixels in zip(("a", "b", "c"), source_pixels)]
        layout = photomosaic.build_layout(
            target, [(16, 8)] * len(sources), 16, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=2),
        )
        for descriptor_mode in ("4x4", "multiscale"):
            with self.subTest(descriptor_mode=descriptor_mode):
                base_settings = photomosaic.AssignmentSettings(
                    image_mode="grayscale", descriptor_mode=descriptor_mode,
                )
                calculation = photomosaic.calculate_costs(layout, target, sources, base_settings)
                for algorithm in ("exact", "greedy", "greedy_swaps"):
                    result = photomosaic.solve_assignment(
                        layout, "target", calculation, matching_algorithm=algorithm,
                    )
                    self.assertEqual(len(result.cell_assignments), len(layout.cells))
                    self.assertEqual(len({cell.source_id for cell in result.cell_assignments}),
                                     len(layout.cells))

                swap_costs = np.array([[1.0, 2.0, 100.0], [1.1, 100.0, 100.0]])
                swap_calculation = replace(calculation, costs=swap_costs)
                greedy = photomosaic.solve_assignment(
                    layout, "target", swap_calculation, matching_algorithm="greedy",
                )
                swapped = photomosaic.solve_assignment(
                    layout, "target", swap_calculation, matching_algorithm="greedy_swaps",
                    swap_iteration_limit=1,
                )
                self.assertEqual(swapped.swap_count, 1)
                self.assertLess(swapped.total_cost, greedy.total_cost)
                self.assertEqual(len({cell.source_id for cell in swapped.cell_assignments}), 2)

                sparse_settings = replace(
                    base_settings, matching_algorithm="sparse", sparse_candidate_count=1,
                    sparse_fallback="none",
                )
                sparse_calculation = photomosaic.calculate_costs(
                    layout, target, sources, sparse_settings,
                )
                sparse_result = photomosaic.solve_assignment(
                    layout, "target", sparse_calculation, matching_algorithm="sparse",
                    sparse_candidate_count=1, sparse_fallback="none",
                )
                self.assertEqual(sparse_calculation.sparse_attempted_k, (1, 2))
                self.assertEqual(sparse_calculation.sparse_final_k, 2)
                self.assertEqual(sum(map(len, sparse_calculation.sparse_candidates)), 4)
                self.assertEqual(sparse_result.sparse_attempted_k, (1, 2))
                self.assertEqual(sparse_result.sparse_edge_count, 4)
                self.assertEqual(len(sparse_result.cell_assignments), len(layout.cells))
                self.assertEqual(len({cell.source_id for cell in sparse_result.cell_assignments}),
                                 len(layout.cells))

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

    def test_persistent_descriptor_cache_reuses_content_across_paths(self):
        target = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        source = np.flip(target, axis=1).copy()
        content_hash = "same-content-hash"

        def item(path):
            return SimpleNamespace(
                record=SimpleNamespace(
                    success=True,
                    rgb_srgb=source.copy(),
                    path=path,
                    metadata=SimpleNamespace(exif_orientation=1, original_size=(8, 8)),
                ),
                content_hash=content_hash,
                included=True,
            )

        layout = photomosaic.build_layout(
            target, [(8, 8)], 8, 8,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
        )
        with tempfile.TemporaryDirectory() as directory:
            cache = photomosaic.PrivateAnalysisCache(
                persistent_root=directory, storage_limit=1024 * 1024,
            )
            try:
                first = photomosaic.calculate_costs_from_items(
                    layout, target, [item("/first/path.png")],
                    descriptor_cache={}, persistent_descriptor_cache=cache,
                )
                hits_before = cache.descriptor_cache_stats()["hits"]
                with patch("photomosaic.assignment._actual_crop_descriptor",
                           side_effect=AssertionError("cache miss rebuilt a descriptor")):
                    second = photomosaic.calculate_costs_from_items(
                        layout, target, [item("/second/path.png")],
                        descriptor_cache={}, persistent_descriptor_cache=cache,
                    )
                np.testing.assert_array_equal(second.costs, first.costs)
                self.assertGreater(cache.descriptor_cache_stats()["hits"], hits_before)
            finally:
                cache.cleanup()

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
        with self.assertRaisesRegex(photomosaic.LayoutError, "Source reuse capacity is infeasible"):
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
        self.assertEqual(photomosaic.AssignmentSettings(blend_strength=0.51).blend_strength, 0.51)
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
                                          16, 8, photomosaic.LayoutSettings(tile_shape="square", cell_limit=2))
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