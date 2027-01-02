import unittest
import threading
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import photomosaic as p
from photomosaic import assignment
from photomosaic.images import linear_srgb_to_oklab, _composite_on_linear_white


class MeanOKLabTests(unittest.TestCase):
    def fixture(self, n=4, m=4):
        target = np.zeros((8, 8 * n, 3), dtype=np.uint8)
        for i in range(n):
            target[:, i * 8:(i + 1) * 8] = int(240 * i / max(1, n - 1))
        sources = tuple(p.SourceImage(f"s{i:03}", np.full(
            (8, 8, 3), int(240 * i / max(1, m - 1)), dtype=np.uint8)) for i in range(m))
        layout = p.build_layout(target, [(8, 8)] * m, n * 8, 8,
                                p.LayoutSettings(tile_shape="square", cell_limit=n),
                                source_capacity=n)
        return layout, target, sources

    def test_conversion_and_linear_mean(self):
        np.testing.assert_allclose(linear_srgb_to_oklab(np.array([1., 0., 0.])),
                                   [0.62795536, 0.22486306, 0.12584630], atol=1e-7)
        np.testing.assert_allclose(linear_srgb_to_oklab(np.ones(3)),
                                   [1., 0., 0.], atol=1e-7)
        rgba = np.array([[[0, 0, 0, 128]]], dtype=np.uint8)
        self.assertTrue(np.all(_composite_on_linear_white(rgba) == 187))
        layout, target, sources = self.fixture(1, 2)
        target[:, ::2] = 255
        calc = p.calculate_costs(layout, target, sources,
            p.AssignmentSettings(matching_algorithm="mean_oklab_pca", source_reuse_limit="unlimited"))
        np.testing.assert_allclose(calc.target_descriptors[0],
                                   linear_srgb_to_oklab(np.full(3, 0.5)), atol=1e-12)
        self.assertNotAlmostEqual(calc.target_descriptors[0, 0], 0.5)

    def test_bounds_and_modes(self):
        self.assertEqual(assignment.MAX_OKLAB_CANDIDATE_WINDOW, 256)
        for value in (0, 257, 1.5, True):
            with self.subTest(value=value), self.assertRaises(p.LayoutError):
                p.AssignmentSettings(oklab_candidate_window=value)
        for kwargs in ({"image_mode": "grayscale"}, {"blend_strength": .5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(p.LayoutError):
                p.AssignmentSettings(matching_algorithm="mean_oklab_pca", **kwargs)
        p.AssignmentSettings(matching_algorithm="mean_oklab_pca",
                             blend_strength=.5, correction_scope="render_only")

    def test_rank_graph_order_quantiles_and_degenerate(self):
        target = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]])
        source = np.array([[float(i), 0, 0] for i in range(7)])
        ids = tuple(f"s{i}" for i in range(7))
        graph = assignment._oklab_rank_graph(target, source, ids, [(0, i) for i in range(3)],
                                             1, "one")
        self.assertEqual(graph[0], ((0,), (3,), (6,)))
        self.assertEqual(graph[3], (0, 3, 6))
        with self.assertRaisesRegex(p.LayoutError, "zero variance"):
            assignment._oklab_rank_graph(np.zeros((2, 3)), np.zeros((2, 3)),
                                         ("a", "b"), [(0, 0), (0, 1)], 2, "one")
        with self.assertRaisesRegex(p.LayoutError, "zero variance"):
            assignment._oklab_rank_graph(np.full((3, 3), 0.1), np.full((2, 3), 0.1),
                                         ("a", "b"), [(0, i) for i in range(3)], 2, "two")
        tied = np.array([[0., 0, 0], [0., 0, 0], [1., 0, 0]])
        graph = assignment._oklab_rank_graph(tied, tied, ("z", "a", "m"),
                                              [(1, 0), (0, 0), (2, 0)], 1, "one")
        self.assertEqual(graph[2], (1, 0, 2))
        self.assertEqual(graph[3], (0, 1, 2))

    def test_equal_counts_allow_cost_improving_bounded_swap(self):
        target = np.array([[-10., 0, 0], [0., 2, 0], [1., -2, 0], [10., 0, 0]])
        source = np.array([[-10., 0, 0], [0., -2, 0], [1., 2, 0], [10., 0, 0]])
        ids = ("a", "b", "c", "d")
        coordinates = [(0, i) for i in range(4)]
        narrow = assignment._oklab_rank_graph(target, source, ids, coordinates, 1, "one")
        wide = assignment._oklab_rank_graph(target, source, ids, coordinates, 4, "one")
        self.assertEqual(narrow[3], (0, 1, 2, 3))
        self.assertEqual(wide[3], (0, 2, 1, 3))
        self.assertEqual(len(set(wide[3])), 4)
        self.assertEqual(wide[3], assignment._oklab_rank_graph(
            target, source, ids, coordinates, 4, "one")[3])

    def test_oklab_score_and_relaxed_score_use_oklab_scale(self):
        layout, target, _ = self.fixture(1, 2)
        target[:] = 0
        sources = (p.SourceImage("a", np.full((8, 8, 3), 255, dtype=np.uint8)),
                   p.SourceImage("b", np.full((8, 8, 3), 255, dtype=np.uint8)))
        settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca")
        calc = p.calculate_costs(layout, target, sources, settings)
        result = p.solve_assignment(layout, "t", calc, matching_algorithm="mean_oklab_pca")
        self.assertAlmostEqual(result.rmse, 1.0, places=6)
        self.assertAlmostEqual(result.relative_match_score, 0.0, places=5)
        self.assertAlmostEqual(result.relaxed_relative_match_score, 0.0, places=5)
        self.assertEqual(result.score_version, 2)
        self.assertEqual(assignment._score(900.0, 1), (30.0, 0.0))

    def test_mean_scans_check_cancellation(self):
        layout, target, sources = self.fixture(1, 2)
        settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca")
        for stage in ("target_linear", "target_lab", "source_linear"):
            with self.subTest(stage=stage):
                event = threading.Event()
                original_linear, original_lab = assignment._mean_linear, assignment._mean_lab
                linear_calls = 0

                def linear(*args, **kwargs):
                    nonlocal linear_calls
                    linear_calls += 1
                    if stage == ("target_linear" if linear_calls == 1 else "source_linear"):
                        event.set()
                    return original_linear(*args, **kwargs)

                def lab(*args, **kwargs):
                    if stage == "target_lab":
                        event.set()
                    return original_lab(*args, **kwargs)

                with patch.object(assignment, "_mean_linear", side_effect=linear), \
                     patch.object(assignment, "_mean_lab", side_effect=lab):
                    with self.assertRaisesRegex(p.LayoutError, "Cost construction cancelled"):
                        p.calculate_costs(layout, target, sources, settings, cancel_event=event)

    def test_source_buffers_released_before_next_load(self):
        target = np.full((8, 8, 3), 100, dtype=np.uint8)
        layout = p.build_layout(target, [(16, 8)] * 2, 8, 8,
            p.LayoutSettings(tile_shape="square", tile_fit_mode="pad", cell_limit=1))
        settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca")
        previous = []
        original_pad = assignment.pad_tile_rgb

        def load(index):
            if previous:
                self.assertTrue(all(ref() is None for ref in previous))
            source = np.full((8, 16, 3), 30 + index * 100, dtype=np.uint8)
            previous[:] = [weakref.ref(source)]
            return source

        def pad(*args):
            prepared = original_pad(*args)
            previous.append(weakref.ref(prepared))
            return prepared

        with patch.object(assignment, "pad_tile_rgb", new=pad):
            assignment._oklab_cost_calculation(
                layout, target, ("a", "b"), load, settings, source_shapes=((8, 16), (8, 16)))

    def test_no_dense_allocation(self):
        layout, target, sources = self.fixture(5, 13)
        shapes = {(5, 13), (13, 5)}
        with ExitStack() as stack:
            for name in ("empty", "zeros", "ones", "full"):
                original = getattr(np, name)
                def guarded(shape, *args, _original=original, **kwargs):
                    if isinstance(shape, (tuple, list)) and tuple(shape) in shapes:
                        self.fail(f"dense allocation attempted: {shape}")
                    return _original(shape, *args, **kwargs)
                stack.enter_context(patch.object(np, name, side_effect=guarded))
            calc = p.calculate_costs(layout, target, sources, p.AssignmentSettings(
                matching_algorithm="mean_oklab_pca", oklab_candidate_window=3))
            result = p.solve_assignment(layout, "t", calc, matching_algorithm="mean_oklab_pca")
        self.assertEqual(result.oklab_candidate_count, 15)

    def test_nonuniform_source_crop_and_pad(self):
        source = np.zeros((8, 16, 3), dtype=np.uint8)
        source[:, :4] = (255, 0, 0)
        source[:, 4:12] = (0, 0, 255)
        source[:, 12:] = (0, 255, 0)
        other = np.full((8, 16, 3), 60, dtype=np.uint8)
        target = np.full((8, 8, 3), 100, dtype=np.uint8)
        settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca",
                                        oklab_candidate_window=2)
        observed = []
        for fit in ("fill", "pad"):
            layout = p.build_layout(target, [(16, 8)] * 2, 8, 8,
                p.LayoutSettings(tile_shape="square", tile_fit_mode=fit, cell_limit=1))
            sources = [p.SourceImage("a", source), p.SourceImage("b", other)]
            calc = p.calculate_costs(layout, target, sources, settings)
            crop = calc.crop_options[0][int(calc.crop_indices[0][calc.ranked_candidates[0].index(0)])]
            prepared = p.pad_tile_rgb(source, layout.grid.nominal_aspect) if fit == "pad" else source
            bounds = crop.bounds
            pixels = prepared[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
            expected = linear_srgb_to_oklab(assignment._mean_linear(pixels, 64))
            difference = expected - calc.target_descriptors[0]
            cost = calc.costs[0][calc.ranked_candidates[0].index(0)]
            self.assertAlmostEqual(cost, float(difference @ difference))
            observed.append(expected)
        self.assertFalse(np.allclose(*observed))

    def test_compact_capacity_metadata_and_repeatability(self):
        for n, m, reuse in ((4, 4, "one"), (4, 8, "one"),
                            (6, 3, "two"), (7, 3, "three"),
                            (8, 3, "unlimited")):
            with self.subTest(n=n, m=m, reuse=reuse):
                layout, target, sources = self.fixture(n, m)
                settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca",
                    source_reuse_limit=reuse, oklab_candidate_window=3)
                calc = p.calculate_costs(layout, target, sources, settings)
                result = p.solve_assignment(layout, "t", calc, matching_algorithm="mean_oklab_pca",
                                            source_reuse_limit=reuse)
                again = p.calculate_costs(layout, target, sources[::-1], settings)
                self.assertEqual(calc.ranked_candidates, again.ranked_candidates)
                self.assertEqual(calc.ranked_preselection, again.ranked_preselection)
                self.assertTrue(all(len(row) == min(3, m) for row in calc.costs))
                self.assertEqual(result.optimality_scope, "heuristic_mean_oklab_rank_assignment")
                self.assertEqual(result.oklab_candidate_window, 3)
                self.assertEqual(result.oklab_candidate_count, n * min(3, m))
                counts = [sum(a.source_id == source.source_id for a in result.cell_assignments)
                          for source in sources]
                self.assertLessEqual(max(counts), {"one": 1, "two": 2, "three": 3,
                                                   "unlimited": n}[reuse])
        layout, target, sources = self.fixture(4, 3)
        with patch.object(assignment, "_mean_linear", side_effect=AssertionError("too late")):
            with self.assertRaisesRegex(p.LayoutError, "capacity infeasible"):
                p.calculate_costs(layout, target, sources,
                    p.AssignmentSettings(matching_algorithm="mean_oklab_pca"))

    def test_item_loading_canonical_crop_and_profile(self):
        layout, target, sources = self.fixture(2, 3)
        items = [SimpleNamespace(record=SimpleNamespace(
            success=True, rgb_srgb=source.rgb, size=(8, 8), path=source.source_id),
            content_hash=source.source_id, included=True) for source in sources]
        profile = {}
        with patch.object(assignment, "source_from_pool_item",
                          wraps=assignment.source_from_pool_item) as load:
            calc = assignment.calculate_costs_from_items(layout, target, items,
                p.AssignmentSettings(matching_algorithm="mean_oklab_pca"), cost_profile=profile)
        self.assertEqual(load.call_count, len(items))
        for row, choices in enumerate(calc.ranked_candidates):
            for rank, index in enumerate(choices):
                self.assertEqual(calc.crop_options[index][calc.crop_indices[row][rank]].position,
                                 "center")
        for key in ("oklab_pca_seconds", "oklab_sort_seconds", "oklab_alignment_seconds",
                    "oklab_assignment_seconds"):
            self.assertGreaterEqual(profile[key], 0)

    def test_multiscale_setting_is_retained_and_render_only_does_not_change_ranking(self):
        layout, target, sources = self.fixture()
        settings = p.AssignmentSettings(matching_algorithm="mean_oklab_pca",
                                        descriptor_mode="multiscale")
        calc = p.calculate_costs(layout, target, sources, settings)
        changed = p.calculate_costs(layout, target, sources, p.AssignmentSettings(
            matching_algorithm="mean_oklab_pca", descriptor_mode="multiscale",
            correction_scope="render_only", blend_strength=.5))
        self.assertEqual(calc.ranked_candidates, changed.ranked_candidates)
        self.assertEqual(calc.ranked_preselection, changed.ranked_preselection)
        result = p.solve_assignment(layout, "t", calc, matching_algorithm="mean_oklab_pca")
        self.assertEqual(result.descriptor_mode, "multiscale")


if __name__ == "__main__":
    unittest.main()
