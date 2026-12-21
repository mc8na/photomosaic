# Photo Mosaic Matching Optimization Plan

## Goals

1. Preserve exact 4 x 4 CIELAB matching and deterministic one-use assignment as the reference implementation.
2. Add independently selectable matching algorithms, descriptor modes, and image modes.
3. Make approximate algorithms substantially faster without silently returning a partial assignment.
4. Improve visual resemblance after a stable exact and approximate baseline exists.
5. Benchmark every stage with reproducible data and append results to `docs/BENCHMARK_RESULTS.md`.

## Compatibility and configuration contract

All new options are independent. Existing exact behavior remains the default.

Recommended settings:

```python
matching_algorithm: Literal["exact", "greedy", "greedy_swaps", "sparse"] = "exact"
sparse_candidate_count: int = 20
swap_iteration_limit: int = 100
image_mode: Literal["full_color", "grayscale"] = "full_color"
descriptor_mode: Literal["4x4", "multiscale"] = "4x4"
source_reuse_limit: Literal["one", "two", "three", "unlimited"] = "one"
blend_strength: float = 0.0
```

Do not implement these as mutually exclusive branches. Recommended ownership:

- Layout and tile geometry remain unchanged.
- `calculate_costs()` and `calculate_costs_from_items()` produce a read-only cost matrix and crop choices.
- `solve_assignment()` dispatches to the selected matching algorithm.
- Rendering consumes `CellAssignment` and is independent of how it was selected.
- Grayscale and multiscale modes change descriptor calculation and costs, not layout or assignment contracts.
- Assignment identity and job identity include algorithm, sparse K, swap limit, image mode, descriptor mode, reuse limit, and blend strength.

For one-use assignment, each source column is used at most once. An approximate solver may not silently return fewer assignments than slots. If a sparse graph is incomplete, expand K or fall back to the configured complete-solver fallback.

## Stage 0: Exact baseline and benchmark contract

### Scope

Establish the exact baseline before changing assignment or descriptors.

Required work:

1. Keep exact assignment, 4 x 4 CIELAB cost, fill/pad, crop tie order, blend, and stable source-ID tie breaking unchanged.
2. Add or complete profile fields for:
   - layout and target preparation
   - import and source loading
   - target descriptor construction
   - source descriptor construction
   - cost comparison
   - assignment construction
   - preview
   - source load, tile prepare, strip copy, PNG writing, publish, and total render
   - cache hit/miss/entry/byte counts
3. Correct wall-clock vs nested timing. A stage may overlap another stage, but it must be clearly labeled wall clock or CPU/work time.
4. Add benchmark result metadata: photo count, candidate count, trial type, grid size, settings, software versions, machine, and private data-free source facts.
5. Ensure benchmark output is stable JSON and does not expose private source paths or names.

### Benchmark

Run repeatedly against 10 synthetic or real photos, with one candidate:

```sh
.venv/bin/python tests/benchmark_capacity.py --count 10 --candidate-count 1 --trial-type cold --timeout 600
.venv/bin/python tests/benchmark_capacity.py --count 10 --candidate-count 1 --trial-type warm --timeout 600
```

Run exact mode only. Use the same 10-photo fixture set and settings for every later stage.

### Acceptance criteria

- 159 existing Python tests pass, or the repository's updated test count passes in full.
- Exact cost matrices, crop indices, target descriptors, assignment IDs, and stable assignments match the pre-stage implementation.
- One candidate completes and produces a complete assignment.
- JSON reports include all stage and cache fields without private paths.
- Cold and warm result rows are appended to `docs/BENCHMARK_RESULTS.md`.
- The exact stage has no algorithmic approximation.

## Stage 1: Greedy assignment

### Scope

Add `matching_algorithm="greedy"` without changing layout or cost construction.

Algorithm:

1. Flatten the cost matrix into `(cost, slot, source)` entries.
2. Sort ascending by cost.
3. Assign the cheapest feasible slot/source pair.
4. Mark a slot and source unavailable after assignment.
5. Continue until every slot has a source or until infeasibility is detected.

Tie-breaking:

- Sort ties by cell index, then source ID, never by floating-point row ordering alone.
- Return a deterministic assignment for identical inputs and settings.

### Required tests

- Every slot receives exactly one source.
- No source is reused in one-use mode.
- Empty or undersized pools raise or return a clearly documented infeasible result.
- Identical costs and near-ties are deterministic.
- Resulting assignment never has a cost above the exact assignment unless the exact and greedy test intentionally compare a separate matrix.
- Greedy assignment identity differs from exact identity and contains algorithm version.

### Benchmark

Run Stage 0 benchmark settings with exact and greedy:

- 10 photos
- 1 candidate
- 1 cold trial and 1 warm trial per algorithm
- Existing exact settings
- No visual-only options enabled

Report:

- total wall time
- assignment solver time
- mean assignment error
- RMSE
- source reuse count
- exact-versus-greedy mean-error ratio
- peak RSS

### Acceptance criteria

- Greedy returns a complete assignment for every tested rectangular and tie matrix.
- Solver time is measurably separated from cost construction.
- No source reuse in one-use mode.
- Determinism test passes twice from identical inputs.
- Exact and greedy remain selectable through configuration and both pass existing tests.
- Benchmark rows are appended to `docs/BENCHMARK_RESULTS.md`.

## Stage 2: Greedy assignment with pairwise swaps

### Scope

Add `matching_algorithm="greedy_swaps"` and build on Stage 1.

Algorithm:

1. Create the Stage 1 greedy assignment.
2. Repeatedly evaluate pairwise swaps between every pair of assigned slots.
3. Calculate:

$$
I=C(s_1,p_1)+C(s_2,p_2)-C(s_1,p_2)-C(s_2,p_1)
$$

Swap if

$$
C(s_1,p_2)+C(s_2,p_1)<C(s_1,p_1)+C(s_2,p_2)
$$

4. Apply the best or first improving swap according to a deterministic policy.
5. Repeat until no improvement is found or `swap_iteration_limit` is reached.

Do not let float roundoff accept changes smaller than an explicit tolerance. Document that tolerance.

### Required tests

- Every swap lowers total cost after the tolerance rule.
- Iteration limit is enforced.
- Source and slot uniqueness hold after every swap.
- Greedy-swaps is never worse than greedy for the same cost matrix.
- Zero-cost, exact-tie, and near-tie matrices remain deterministic.
- Stage 1 greedy remains selectable and unchanged.

### Benchmark

Run the Stage 0 fixture with exact, greedy, and greedy-swaps:

- 10 photos
- 1 candidate
- cold and warm
- report swap count and swap time

Test at least several swap iteration limits, but keep the default benchmarked limit explicit.

### Acceptance criteria

- Mean assignment error is no greater than greedy in all tested matrices.
- Test suite passes.
- Solver, swap, and cost construction profiles are independent.
- Exact mode remains unchanged.
- Benchmark rows compare exact, greedy, and greedy-swaps.

## Stage 3: Sparse top-K assignment

### Scope

Add `matching_algorithm="sparse"` and a configurable `sparse_candidate_count`.

Algorithm:

1. Rank sources for each slot using the existing cost matrix.
2. Retain the best K sources for that slot.
3. Add only exact, finite cost entries from that graph.
4. Use a complete matching implementation.
5. Verify a complete result with one source per slot and no source reused.
6. If incomplete, progressively expand K to 20, 40, 80 and potentially all sources.
7. If no complete result exists, fall back to greedy-swaps or exact according to an explicit setting.

Do not silently accept a partial sparse result.

Recommended fallback:

- sparse -> greedy_swaps -> exact

The exact fallback may be disabled by configuration for benchmarking an algorithm-only sparse mode, but it must never be the default for a complete public workflow.

### Required tests

- Complete assignment for each tested feasible graph.
- Expansion from 10 to 20 to 40 is deterministic.
- Incomplete graph raises or reports infeasible rather than trimming rows.
- Sparse does not reuse sources.
- Sparse is not worse than greedy in generated random matrices unless a tolerance documents a fallback difference.
- Sparse result identity includes K and fallback mode.

### Benchmark

Run exact, greedy, greedy-swaps, and sparse K=10,20,40 on the Stage 0 10-photo fixture.

Report:

- completed/expanded K
- graph edge count
- matching time
- total time
- mean error
- exact mean-error ratio
- fallback count
- source reuse

### Acceptance criteria

- Every public sparse call returns a complete assignment or an explicit infeasibility/fallback state.
- No source reuse.
- Matching and graph construction are independently timed.
- Sparse K remains configurable without changing cost construction or exact mode.
- Benchmark rows include all tested K values.

## Stage 4: Vectorize and precompute descriptors

### Scope

Optimize exact and approximate descriptor/cost construction without changing results.

Potential implementation:

1. Precompute target descriptors once per target candidate.
2. Precompute target linear means once per target slot.
3. Cache source RGB, prepared fill/pad representation, and crop descriptors.
4. Batch 4 x 4 cost comparisons into NumPy arrays.
5. Add an independent source descriptor cache keyed by source content, normalization, fit, nominal aspect, crop, cell geometry, blend, and chunk size.
6. Preserve exact mode as a differential oracle.

Do not accept an optimization that changes:

- float64 cost output
- crop indices
- tie choices
- stable assignment
- assignment IDs
- rendered RGB or Lab results

### Required tests

- Differential test against canonical Python descriptor implementation.
- Fill and pad.
- Blend 0.0, positive, and 0.5 before later blend expansion.
- Chunk sizes 1, 3, 32, and default.
- Rectangular uniform and random images.
- Reverse source ordering.
- Exact ties and near-ties.
- Cache hit/miss and bounded eviction behavior.

### Benchmark

Repeat exact and all implemented approximate modes on 10 photos, one candidate.

Compare against pre-vectorization rows:

- source load time
- target descriptor time
- source descriptor time
- cost comparison time
- assignment time
- total time
- cache hit/miss
- peak RSS

### Acceptance criteria

- Exact cost arrays and crop indices are identical for all differential fixtures.
- Assignment IDs and selected assignments are identical in exact mode.
- Approximate modes use the optimized matrix and preserve their own results.
- No measurable exact regression beyond documented numerical or machine noise.
- Benchmark rows are appended.

## Stage 5: Grayscale mode

### Scope

Add `image_mode="grayscale"` with matching and rendering from the start. Do not convert a color assignment after it is complete.

Matching:

- Convert target and source pixels to linear or perceptual lightness consistently.
- Preserve 4 x 4 spatial bins.
- Compute grayscale cost as mean squared difference across spatial bins.
- Support exact and every existing algorithm mode.

Rendering:

- Prepare tiles in grayscale before placement.
- Generate genuinely grayscale output RGB or PNG; do not postprocess a color mosaic.
- Blend strength remains independently configurable.
- Assignment, preview, and final render must use the same grayscale mode.

### Required tests

- Grayscale descriptors do not depend on source chroma except for accepted color-to-lightness conversion.
- Uniformly colored images with different colors produce only a documented lightness difference, ideally matching when lightness is identical.
- Boundary blend values behave correctly.
- All algorithms produce complete one-use assignments.
- Assignment and job identities include image mode.
- Final rendered pixels are achromatic after quantization.

### Benchmark

When 10-photo implementation is stable, run 100 photos if the 10-photo exact/greedy pipeline has an acceptable runtime.

Initial 10-photo matrix:

- exact full color
- exact grayscale
- greedy-swaps grayscale
- sparse grayscale

Visual 100-photo matrix, if run:

- exact full color
- exact grayscale
- greedy-swaps full color
- greedy-swaps grayscale
- sparse full color
- sparse grayscale

Report mean lightness error, RGB/target downsample metrics, assignment time, total time, and source reuse.

### Acceptance criteria

- Grayscale can be selected independently of matching algorithm.
- No color information enters grayscale matching.
- Final image is visually and technically grayscale.
- 10-photo tests pass and benchmark rows exist.
- 100-photo visual checkpoint may begin once runtime is practical.

## Stage 6: Multiscale descriptors

### Scope

Add `descriptor_mode="multiscale"` using independent 1 x 1, 2 x 2, and 4 x 4 descriptors.

Initial weights:

- 0.50 coarse
- 0.30 medium
- 0.20 detailed

Do not derive 1 x 1 or 2 x 2 descriptors by averaging or discarding 4 x 4 bins; calculate each spatial partition independently.

Coarse-to-fine pipeline:

1. Rank or identify candidate sources with 1 x 1 and 2 x 2 descriptors.
2. Calculate detailed cost for retained candidates.
3. Run the selected algorithm against the detailed matrix.
4. Keep exact 4 x 4 mode unchanged and selectable.

### Required tests

- Independent descriptor shapes and dimensions.
- Known uniform, horizontal, vertical, and quadrant fixtures.
- Weight changes alter cost deterministically.
- Sparse and dense modes share no accidentally stale cache entries.
- Exact, greedy, and sparse can consume a multiscale cost matrix.

### Benchmark

Use 10 photos for correctness and runtime first.

When practical, add a 100-photo matrix:

- 4 x 4 exact
- multiscale exact
- 4 x 4 greedy-swaps
- multiscale greedy-swaps
- 4 x 4 sparse
- multiscale sparse

Report total and stage timing, mean error, downsampled target similarity, and visual output paths or private-safe hashes.

### Acceptance criteria

- Descriptor shapes and cost formula are unit-tested.
- Multiscale is selectable with grayscale and each matching algorithm.
- No stale descriptor cache key causes cross-mode contamination.
- 10-photo benchmark passes.
- 100-photo visual benchmark begins only if the previous stages made runtime practical.

## Stage 7: Stronger blending and alternative visual correction

### Scope

Implement optional visual correction after exact/grayscale/multiscale compatibility is established.

Candidate modes:

1. Linear mean blending strengths 0.65, 0.80, and 1.00.
2. Lab mean adjustment.
3. Matching/rendering separation.
4. Limited source reuse.

Do not implement unlimited reuse in the default mode. Do not silently repeat the same source.

### Required tests

- Blend strength validation includes 0 through 1.0.
- Gamut clipping is deterministic.
- Matching and rendering use the same correction model.
- Reuse limit 1 is byte/assignment compatible with existing behavior.
- Reuse 2 and 3 enforce each source count limit.
- Reuse identity records the reuse limit and repeated source counts.

### Benchmark

Start with 10 photos for boundary/correctness tests, then run 100 photos where runtime permits.

Compare matching modes and correction modes visually and numerically.

### Acceptance criteria

- Existing one-use exact behavior remains the default.
- All new correction methods are independent settings.
- Gamut, determinism, and repeat limits are tested.
- Benchmark and visual result are appended with private-safe identifiers.

## Benchmark result protocol

Every agent completing a stage must append one or more entries to `docs/BENCHMARK_RESULTS.md`.

Required fields:

- stage name and implementation commit or working-tree identifier
- date and machine
- Python, NumPy, SciPy, and Pillow versions
- mode combinations tested
- photo count and candidate count
- trial type, grid size, and fixture/source description
- all stage timings and peak RSS
- mean error, RMSE, relative score, reuse count, and fallback count
- exact baseline comparison, if available
- pass/fail and acceptance criteria summary
- private-safe output location or no output location

Do not append private source names or paths. Do not overwrite a prior result; append a chronological row or section.
