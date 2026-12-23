import threading
import unittest
import weakref
from unittest.mock import patch

import numpy as np

import photomosaic


class T5RankingTests(unittest.TestCase):
    def make_pool(self, count, seed=4):
        rng = np.random.default_rng(seed)
        return tuple(
            photomosaic.SourceImage(
                f"target-{index:02d}",
                rng.integers(0, 256, (8, 8, 3), dtype=np.uint8),
            )
            for index in range(count)
        )

    def test_ranking_grid_respects_reuse_and_optional_cell_limit(self):
        pool = self.make_pool(5)
        for reuse, limit, expected in (("one", None, 5), ("two", None, 9),
                                       ("three", None, 15), ("unlimited", 11, 10),
                                       ("three", 6, 6)):
            with self.subTest(reuse=reuse, limit=limit):
                ranked = photomosaic.rank_targets(
                    pool[:1], pool, 24, 24,
                    layout_settings=photomosaic.LayoutSettings(tile_shape="square", cell_limit=limit),
                    assignment_settings=photomosaic.AssignmentSettings(
                        matching_algorithm="greedy", source_reuse_limit=reuse),
                    prune=False,
                )
                result = ranked.results[0]
                self.assertEqual(len(result.layout.cells), expected)
                self.assertEqual(len(result.assignment.cell_assignments), expected)

    def test_greedy_ranking_matches_previews_and_reports_its_solver(self):
        pool = self.make_pool(4, seed=12)
        settings = photomosaic.AssignmentSettings(matching_algorithm="greedy")
        progress = []
        ranked = photomosaic.rank_targets(
            pool, pool, 12, 8,
            layout_settings=photomosaic.LayoutSettings(tile_shape="square"),
            assignment_settings=settings, top_k=4, prune=False,
            progress_callback=progress.append,
        )
        self.assertEqual((ranked.exact_candidates, ranked.greedy_candidates), (0, 4))
        self.assertEqual(progress[-1].stage, "greedy")
        self.assertEqual(progress[-1].greedy_candidates, 4)
        for result in ranked.results:
            target = next(item for item in pool if item.source_id == result.target_id)
            preview = photomosaic.build_preview_data(result.layout, target.source_id,
                                                      target.rgb, pool, settings)
            self.assertEqual(result.assignment, preview.assignment)

    def rank(self, pool, *, include_target=True, prune=True, width=12, height=8,
             top_k=5, settings=None, **kwargs):
        return photomosaic.rank_targets(
            pool, pool, width, height,
            layout_settings=settings or photomosaic.LayoutSettings(tile_shape="square"),
            assignment_settings=photomosaic.AssignmentSettings(descriptor_chunk_pixels=8),
            include_target=include_target, prune=prune, top_k=top_k, **kwargs,
        )

    def test_pruned_and_exhaustive_match_random_small_pools_and_grid_sizes(self):
        for seed, count, width, height, include_target in (
            (2, 5, 8, 8, True), (3, 6, 12, 8, False),
            (7, 7, 16, 8, True), (9, 8, 12, 12, False),
        ):
            with self.subTest(seed=seed, count=count, size=(width, height), include=include_target):
                pool = self.make_pool(count, seed)
                exact = self.rank(pool, include_target=include_target, prune=False,
                                  width=width, height=height)
                pruned = self.rank(pool, include_target=include_target, prune=True,
                                   width=width, height=height)
                self.assertEqual(pruned.status, "complete")
                self.assertEqual(
                    [(item.target_id, item.mean_assignment_error) for item in pruned.results],
                    [(item.target_id, item.mean_assignment_error) for item in exact.results],
                )
                self.assertEqual(pruned.results[0].layout.grid.cell_count,
                                 exact.results[0].layout.grid.cell_count)

    def test_tied_errors_use_target_id_and_are_input_order_independent(self):
        rgb = np.full((8, 8, 3), 77, dtype=np.uint8)
        pool = tuple(photomosaic.SourceImage(target_id, rgb.copy())
                     for target_id in ("z", "a", "m", "b", "c", "d"))
        first = self.rank(pool, top_k=4)
        second = self.rank(tuple(reversed(pool)), top_k=4)

        self.assertEqual([item.target_id for item in first.results], ["a", "b", "c", "d"])
        self.assertEqual([item.target_id for item in first.results],
                         [item.target_id for item in second.results])
        self.assertEqual(len(set(item.mean_assignment_error for item in first.results)), 1)
        self.assertEqual(first.pruned_candidates, 0)
        self.assertEqual(first.exact_candidates, len(pool))

    def test_pruning_only_skips_strictly_worse_relaxed_error(self):
        pool = self.make_pool(6, seed=19)
        exhaustive = self.rank(pool, prune=False)
        pruned = self.rank(pool, prune=True)

        self.assertEqual(
            [(item.target_id, item.mean_assignment_error) for item in pruned.results],
            [(item.target_id, item.mean_assignment_error) for item in exhaustive.results],
        )
        self.assertGreaterEqual(pruned.pruned_candidates, 0)
        self.assertEqual(pruned.completed_candidates, len(pool))

    def test_pruning_comparison_does_not_prune_adjacent_or_tied_floats(self):
        threshold = 12.345
        compare = photomosaic.ranking._is_strictly_worse

        self.assertFalse(compare(threshold, threshold))
        self.assertFalse(compare(np.nextafter(threshold, -np.inf), threshold))
        self.assertFalse(compare(np.nextafter(threshold, np.inf), threshold))
        self.assertFalse(compare(threshold + 1e-13, threshold))
        self.assertTrue(compare(threshold + 1e-6, threshold))

    def test_target_exclusion_changes_feasible_grid_without_changing_comparison_rule(self):
        pool = self.make_pool(5, seed=31)
        included = self.rank(pool, include_target=True, top_k=5, width=40, height=8)
        excluded = self.rank(pool, include_target=False, top_k=5, width=40, height=8)

        self.assertEqual(included.status, "complete")
        self.assertEqual(excluded.status, "complete")
        self.assertTrue(all(result.assignment.total_cost >= 0 for result in included.results))
        self.assertTrue(all(result.assignment.total_cost >= 0 for result in excluded.results))
        self.assertTrue(any(
            a.layout.grid.cell_count != b.layout.grid.cell_count
            for a, b in zip(included.results, excluded.results)
        ))

    def test_cancelled_ranking_is_explicitly_partial(self):
        pool = self.make_pool(6, seed=41)
        cancel = threading.Event()
        progress = []

        def on_progress(update):
            progress.append(update)
            if update.stage == "exact":
                cancel.set()

        result = self.rank(pool, cancel_event=cancel, progress_callback=on_progress)

        self.assertEqual(result.status, "partial")
        self.assertFalse(result.is_complete)
        self.assertEqual(result.completed_candidates, 1)
        self.assertEqual(result.exact_candidates, 1)
        self.assertLess(result.completed_candidates, result.candidate_count)
        self.assertIn("cancelled", [update.stage for update in progress])

    def test_progress_and_safe_pruning_are_reported(self):
        pool = self.make_pool(7, seed=57)
        progress = []
        result = self.rank(pool, progress_callback=progress.append)

        self.assertEqual(result.status, "complete")
        self.assertEqual(progress[0].stage, "evaluating")
        self.assertEqual(progress[-1].completed_candidates, len(pool))
        self.assertEqual(progress[-1].exact_candidates, result.exact_candidates)
        self.assertEqual(progress[-1].pruned_candidates, result.pruned_candidates)

    def test_candidate_cost_matrix_is_released_before_next_calculation(self):
        pool = self.make_pool(4, seed=63)
        original = photomosaic.ranking.calculate_costs
        previous_calculation = []

        def verify_previous_released(*args, **kwargs):
            if previous_calculation:
                self.assertIsNone(previous_calculation[-1]())
            calculation = original(*args, **kwargs)
            previous_calculation.append(weakref.ref(calculation))
            return calculation

        with patch("photomosaic.ranking.calculate_costs", side_effect=verify_previous_released):
            result = photomosaic.rank_targets(
                pool, pool, 8, 8,
                layout_settings=photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
                top_k=1,
            )

        self.assertEqual(result.status, "complete")
        self.assertIsNone(previous_calculation[-1]())

    def test_invalid_inputs_are_rejected(self):
        pool = self.make_pool(4)
        with self.assertRaisesRegex(photomosaic.LayoutError, "top_k"):
            self.rank(pool, top_k=0)
        with self.assertRaisesRegex(photomosaic.LayoutError, "eligible pool"):
            photomosaic.rank_targets(pool, pool[:-1], 8, 8,
                                     layout_settings=photomosaic.LayoutSettings(tile_shape="square"))
        with self.assertRaisesRegex(photomosaic.LayoutError, "output_width"):
            photomosaic.rank_targets(pool, pool)


if __name__ == "__main__":
    unittest.main()