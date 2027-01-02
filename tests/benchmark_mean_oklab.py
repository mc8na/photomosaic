"""Mean-only bounded-graph benchmark; not a visual-quality benchmark."""

import argparse
import json
import time

import numpy as np

from photomosaic.assignment import _oklab_rank_graph, source_reuse_is_infeasible


def run(sources_count, targets_count, window, reuse):
    if source_reuse_is_infeasible(sources_count, targets_count, reuse):
        return {"sources": sources_count, "targets": targets_count,
                "window": window, "reuse": reuse, "status": "infeasible"}
    rng = np.random.default_rng(42)
    sources = rng.random((sources_count, 3))
    targets = rng.random((targets_count, 3))
    ids = tuple(f"s{i:08d}" for i in range(sources_count))
    coordinates = tuple((0, i) for i in range(targets_count))
    profile = {}
    started = time.perf_counter()
    candidates, costs, _, selected = _oklab_rank_graph(
        targets, sources, ids, coordinates, window, reuse, profile=profile)
    elapsed = time.perf_counter() - started
    edges = sum(map(len, candidates))
    assert edges == targets_count * min(window, sources_count)
    assert sum(map(len, costs)) == edges
    assert len(selected) == targets_count
    return {"sources": sources_count, "targets": targets_count, "reuse": reuse,
            "window": window, "edges": edges, "status": "complete",
            "dense_edges_avoided": sources_count * targets_count,
            "seconds": elapsed, **profile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[2000, 4000])
    parser.add_argument("--window", type=int, default=32)
    args = parser.parse_args()
    results = [run(size, size, args.window, "one") for size in args.sizes]
    size = args.sizes[0]
    results.extend((run(size * 2, size, args.window, "one"),
                    run(size, size * 2, args.window, "two"),
                    run(size, size * 2, args.window, "one")))
    print(json.dumps(results, indent=2))
