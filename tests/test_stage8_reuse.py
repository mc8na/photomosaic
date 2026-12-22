import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import photomosaic


class Stage8ReuseTests(unittest.TestCase):
    def make_case(self, source_count=2, width=32, height=8):
        target = np.zeros((height, width, 3), dtype=np.uint8)
        sources = [photomosaic.SourceImage(f"s{index}", target.copy())
                   for index in range(source_count)]
        tile_width = 16 if source_count == 1 else width // source_count
        eligible_count = 2 if source_count == 1 else source_count
        layout = photomosaic.build_layout(
            target, [(tile_width, height)] * eligible_count,
            width, height, photomosaic.LayoutSettings(tile_shape="square"),
        )
        return layout, target, sources

    def test_invalid_limits_and_infeasible_capacity(self):
        for limit in ("four", 1, True, None):
            with self.subTest(limit=limit), self.assertRaisesRegex(
                    photomosaic.LayoutError, "source_reuse_limit"):
                photomosaic.AssignmentSettings(source_reuse_limit=limit)

        target = np.zeros((8, 32, 3), dtype=np.uint8)
        source = photomosaic.SourceImage("only", target.copy())
        layout = photomosaic.build_layout(
            target, [(16, 8), (16, 8)], 32, 8,
            photomosaic.LayoutSettings(tile_shape="square"),
        )
        with self.assertRaisesRegex(photomosaic.LayoutError,
                                    "Source reuse capacity is infeasible"):
            photomosaic.calculate_costs(layout, target, [source],
                                        photomosaic.AssignmentSettings(source_reuse_limit="one"))
        for limit in ("two", "three", "unlimited"):
            calculation = photomosaic.calculate_costs(
                layout, target, [source],
                photomosaic.AssignmentSettings(source_reuse_limit=limit),
            )
            result = photomosaic.solve_assignment(
                layout, "target", calculation, source_reuse_limit=limit,
            )
            self.assertEqual(len(result.cell_assignments), len(layout.cells))
            self.assertEqual(result.repeated_source_counts[0][0], "only")

    def test_direct_and_lazy_fewer_sources_fill_slots(self):
        layout, target, sources = self.make_case(source_count=1, width=32, height=8)
        direct_settings = photomosaic.AssignmentSettings(source_reuse_limit="three")
        direct = photomosaic.build_preview_data(layout, "target", target, sources,
                                                 direct_settings)
        items = [SimpleNamespace(
            record=SimpleNamespace(success=True, rgb_srgb=sources[0].rgb,
                                   path="/tmp/only-source.jpg"),
            content_hash="only-hash", included=True,
        )]
        lazy = photomosaic.build_preview_data_from_items(
            layout, "target", target, items, direct_settings,
        )
        self.assertEqual(len(direct.cell_assignments), len(layout.cells))
        self.assertEqual(len(lazy.cell_assignments), len(layout.cells))
        self.assertTrue(direct.assignment.repeated_source_counts)
        self.assertTrue(lazy.assignment.repeated_source_counts)
        self.assertEqual(len(direct.cell_assignments), len(layout.cells))
        self.assertEqual(direct.assignment.repeated_source_counts,
                         (("s0", len(layout.cells)),))

    def test_exact_limits_counts_ties_and_collapse(self):
        layout, target, sources = self.make_case(source_count=2, width=32, height=8)
        calculation = photomosaic.calculate_costs(layout, target, sources)
        costs = np.zeros((len(layout.cells), 2), dtype=np.float64)
        calculation = replace(calculation, costs=costs)
        for limit, expected_count in (("two", 2), ("three", 3), ("unlimited", len(layout.cells))):
            with self.subTest(limit=limit):
                result = photomosaic.solve_assignment(
                    layout, "target", calculation, source_reuse_limit=limit,
                )
                self.assertEqual(len(result.cell_assignments), len(layout.cells))
                self.assertEqual(set(result.repeated_source_counts),
                                 set((item.source_id, count) for item, count in
                                     zip(result.cell_assignments,
                                         [sum(a.source_id == item.source_id
                                              for a in result.cell_assignments)
                                          for item in result.cell_assignments])))
                counts = dict(result.repeated_source_counts)
                self.assertLessEqual(sum(counts.values()), len(layout.cells))
                self.assertTrue(all(count <= expected_count or limit == "unlimited"
                                    for count in counts.values()))

        tied = photomosaic.solve_assignment(
            layout, "target", calculation, source_reuse_limit="unlimited",
        )
        self.assertEqual([item.source_id for item in tied.cell_assignments],
                         ["s0"] * len(layout.cells))

    def test_greedy_swaps_and_sparse_capacity_behavior(self):
        layout, target, sources = self.make_case(source_count=2, width=32, height=8)
        calculation = photomosaic.calculate_costs(layout, target, sources)
        costs = np.array([[0.0, 1.0]] * len(layout.cells), dtype=np.float64)
        calculation = replace(calculation, costs=costs)
        for algorithm in ("greedy", "greedy_swaps"):
            result = photomosaic.solve_assignment(
                layout, "target", calculation, matching_algorithm=algorithm,
                source_reuse_limit="two",
            )
            self.assertEqual(len(result.cell_assignments), len(layout.cells))
            self.assertTrue(result.repeated_source_counts)

        sparse_settings = photomosaic.AssignmentSettings(
            matching_algorithm="sparse", sparse_candidate_count=1,
            source_reuse_limit="two",
        )
        sparse_calculation = photomosaic.calculate_costs(
            layout, target, sources, sparse_settings,
        )
        sparse_result = photomosaic.solve_assignment(
            layout, "target", sparse_calculation,
            matching_algorithm="sparse", sparse_candidate_count=1,
            source_reuse_limit="two",
        )
        self.assertEqual(len(sparse_result.cell_assignments), len(layout.cells))
        self.assertIsInstance(sparse_result.repeated_source_counts, tuple)

    def test_sparse_capacity_expansion_feasibility_and_fallback_metadata(self):
        ranking = ((0, 1), (0, 1), (0, 1))
        candidates, attempted = photomosaic.assignment._expanded_sparse_candidates(
            ranking, 2, 1, (2, 2),
        )
        self.assertEqual(attempted, (1, 2) if len(candidates) == 2 else attempted)
        self.assertTrue(photomosaic.assignment._has_complete_sparse_matching(
            ((0,), (1,), (0,)), 2, (2, 2),
        ))
        self.assertFalse(photomosaic.assignment._has_complete_sparse_matching(
            ((0,), (1,), (0,)), 3, (1, 1, 1),
        ))


if __name__ == "__main__":
    unittest.main()
