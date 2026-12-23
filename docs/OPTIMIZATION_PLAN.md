# Photo Mosaic Optimization and Implementation Plan

## Objective

Produce a visually convincing mosaic in a reasonable time, even when that means choosing an approximate assignment or altering tile colors. Preserve the existing exact full-color behavior as the default reference until alternatives have passed correctness tests and are available as selectable options.

This plan is implementation-first. Do not spend substantial time running performance benchmarks between stages. Each stage is gated by focused correctness tests, not by a measured speedup. Defer broad timing and visual comparisons until the implementation stages are complete or the user requests them. Do not claim a performance improvement until it has been measured.

## Working Rules

- Before implementation, inspect the current owners and callers in `layout.py`, `assignment.py`, `ranking.py`, `renderer.py`, `server.py`, `cli.py`, and `static/`. Keep a short architecture and bottleneck note in the implementation handoff. Do not delay implementation for an expensive profiling campaign.
- Preserve existing behavior when all new settings use their defaults. Keep exact full-color, one-use assignment selectable throughout.
- Add focused deterministic unit tests for each changed contract and run the relevant existing tests. Run the full suite at integration and final validation, not repeatedly as a substitute for focused tests.
- The benchmark harness may be minimally extended when needed to accept new settings and emit private-safe JSON. Do not require long benchmark runs or benchmark-result entries as stage acceptance criteria.
- Keep feature settings independently selectable. Do not silently change a setting to make another mode work. Validate unsupported combinations explicitly.
- An assignment is either complete and valid or fails explicitly. Never render a partial result as if it were complete.

## Shared Contracts

### Settings

Use the repository's existing settings/data-class patterns. The names below describe the public concepts; adapt types to local conventions without changing their meaning.

```python
matching_algorithm: Literal["exact", "greedy", "greedy_swaps", "sparse"] = "exact"
sparse_candidate_count: int = 20
sparse_fallback: Literal["greedy_swaps", "none"] = "greedy_swaps"
swap_iteration_limit: int = 100
image_mode: Literal["full_color", "grayscale"] = "full_color"
descriptor_mode: Literal["4x4", "multiscale"] = "4x4"
source_reuse_limit: Literal["one", "two", "three", "unlimited"] = "one"
blend_strength: float = 0.0
color_correction_mode: Literal["linear_blend", "lab_mean_shift"] = "linear_blend"
```

Defaults must preserve current output and assignment behavior. Until the color-correction stage, retain the current blend-strength range of 0 through 0.5. That stage may extend the maximum to 1.0. Validate finite numeric values and reject booleans where an integer or float is expected.

The main workflow should expose understandable choices for image mode (Full Color / Black and White), descriptor mode, correction, and source reuse, plus two matching choices: Exact and Fast Approximate. Exact remains the default/reference. Fast Approximate initially maps explicitly to `greedy_swaps`; Stage 10 may recommend a different documented preset if measurements support it. Never silently change the selected algorithm or preset based on pool size. Keep Greedy, Greedy Swaps, Sparse, K, sparse fallback, and swap limit available programmatically or in an advanced solver-comparison workflow, not as required primary UI choices.

The primary algorithm choice applies to the whole generation run and is persisted in its results. An optional advanced solver-comparison workflow may compare selected algorithms against the same imported pool, target candidates, layout, and visual settings; changing the algorithm invalidates and rebuilds matching-dependent results but does not require reimporting photos. Present each compared result and its effective solver metadata. Do not automatically choose or promote a universally “best” algorithm. The user decides based on visual output and matching metrics that are comparable only within the same cost mode.

Other user-selectable visual/output options include 4x4 versus Multiscale descriptors, the supported correction mode and strength, source reuse limit, tile shape and fill/pad fitting, output dimensions, and target candidates. Show only controls supported by the selected settings, and reject unsupported combinations rather than silently changing them.

For visual-feature development, use a fixed imported pool and target/layout fixture while iterating. Prefer the selected Fast Approximate preset; use Sparse when avoiding detailed all-pairs costs is useful, with K/fallback explicit (use `sparse_fallback="none"` to fail when the retained graph cannot be assigned). Keep an Exact run with identical visual settings as the reference. Stage 10 should inform the recommended Fast Approximate preset for representative workloads, not claim one solver is universally best. These are workflow recommendations, not measured speed claims; Sparse may expand K or use retained-graph greedy swaps, and visual quality still requires representative examples.

### Cost and assignment boundary

- Layout owns target crop, grid, cell bounds, and tile geometry. These do not vary by assignment algorithm.
- Cost construction owns target/source descriptors, the finite cost matrix, and the selected crop per cell/source pair. Make returned arrays read-only, as in the current contract.
- Assignment solvers consume that cost representation and return one source choice per slot plus explicit solver metadata. Rendering consumes the resulting cell assignments and does not rerun matching.
- Keep source IDs stable and sort by source ID for deterministic input order. For identical costs, use a documented deterministic policy based on slot index and source ID. Do not require two algorithms to choose different assignments when both may correctly choose the same optimum.
- Exact full-color 4x4 costs preserve current numeric, crop, tie, and rendered-pixel behavior. Any intentional change gets a new cost/algorithm version and an explicit differential test.
- Report matching objective values only within the same image/descriptor/cost mode. Do not compare raw grayscale and full-color errors as if they were the same scale.

### Identity, caching, and failures

- Assignment identity includes every input that can affect its costs or selected assignment: target/source identities, cost version, algorithm and algorithm version, image mode, descriptor mode and weights, blend/correction settings used during matching, reuse limit, and effective sparse/swap settings. Record fallback use and effective K in result metadata.
- Job/preview identity additionally includes rendering-only settings. Keep matching-only and render-only identity fields distinct, but ensure changing a render option cannot reuse a stale preview or output.
- Include every descriptor-affecting field in descriptor cache keys, including image mode, descriptor mode/weights, image content, crop/fit geometry, blend/correction parameters, and relevant implementation version. Bound caches and report hit/miss/entry/byte counts when profiling is enabled.
- For `sparse_fallback="none"`, an infeasible sparse graph raises or returns a clearly typed infeasibility result. Other fallback modes must return a complete assignment and identify the fallback used. No fallback may silently return fewer cells.

## Stage 0: Contracts and Exact Reference

### Scope

Confirm the current exact path and establish small correctness fixtures before adding modes. Preserve the existing exact 4x4 CIELAB cost, fill/pad behavior, crop tie order, blend behavior, source-ID tie breaking, and one-use constraint.

Inspect how `linear_sum_assignment` and the stable tie-resolution code are used, how target candidates are pruned, how blend affects both cost construction and rendering, and how settings flow through backend jobs and previews. Record any mismatch between this plan and current code in the handoff; do not broaden this stage into a general refactor.

Add or retain small deterministic fixtures that capture exact cost arrays, crop indices, assignments, assignment identity, and rendered pixels for fill and pad. Include ties and a rectangular source/slot case. Avoid large photo collections and print-resolution renders in these tests.

### Done when

- The focused exact-path and rendering tests pass unchanged or any existing discrepancy is documented before proceeding.
- The default settings still produce the reference behavior.
- A minimal profile distinguishes cost construction, assignment solving, and rendering wall time if those measurements already exist or can be added locally without restructuring the pipeline. Profiling is diagnostic only and does not require a benchmark run.

## Stage 1: Descriptor Precomputation and Cost-Building Optimization

### Scope

Reduce repeated per-source/per-slot image work while preserving exact mode. Inspect the existing chunking and item-based calculation path before changing it. Prefer bounded source descriptors and vectorized cost comparisons over retaining full-resolution copies or a large unbounded cache.

Precompute target descriptors and target linear means once per target candidate/cell. Reuse prepared source RGB and crop/fit representations. Where source descriptors can be reused across cells, key them by all geometry and matching inputs. Keep memory bounded by chunks or a documented cache limit; do not allocate an unbounded `(slots, sources, crops, pixels, channels)` array.

Prepared full-resolution source representations are transient and processed one source at a time; persistent matching caches retain immutable descriptor payloads only. Cache `bytes` reports descriptor payload bytes, with entry count reported separately; Python key/container overhead is not included. Include the per-source prepared/crop/resize working set in the cost memory estimate. Preserve the historical exact blend order: matching resizes the selected crop to cell geometry before blending and quantizing for its descriptor, while rendering blends and quantizes the selected source crop before resizing. Do not silently align these operations in Stage 1; changing the cost order requires a new cost version and a differential reference fixture.

The existing blend path quantizes blended pixels before describing them. Do not replace it with a blend of averaged descriptors unless a differential test proves equivalence for the supported inputs. If exact equivalence is impossible, keep the current path for exact mode and make the shortcut a separately versioned approximation.

### Tests and done criteria

- Differential tests compare old/reference and optimized exact costs, crop choices, stable assignments, identities, and rendered RGB for fill/pad, rectangular and small images, uniform/random pixels, reverse source order, blend 0 and supported positive strengths, and chunk boundaries.
- Exercise cache hits, misses, key invalidation across settings, and bounded eviction.
- Run only the focused assignment/layout/render tests while iterating. No timing threshold is required to complete this stage.

## Stage 2: Greedy Assignment

### Scope

Add `matching_algorithm="greedy"` without changing the cost matrix. For one-use assignment, enumerate `(cost, slot_index, source_id, source_index)` pairs and sort by cost, slot index, then source ID. Select a pair only when both slot and source are still unassigned. Stop when all slots are assigned; if the pool is infeasible, return the established explicit error/result.

Support rectangular matrices where sources outnumber slots. Do not implement source reuse in this stage. Compute result costs from the original matrix and keep the exact solver unchanged.

### Tests and done criteria

- Every feasible slot gets exactly one source and no source is reused. Empty/undersized cases fail clearly.
- Equal and near-equal costs produce deterministic results from reordered source inputs.
- On fixtures, greedy total cost is greater than or equal to exact within the declared numeric tolerance; this is a property of the exact optimum, not a requirement that selected assignments differ.
- Assignment identity and result metadata identify greedy and its version, even if its chosen pairs happen to equal exact.
- Exact remains the default and existing exact tests pass. No benchmark is required.

## Stage 3: Greedy Assignment with Pairwise Swaps

### Scope

Add `matching_algorithm="greedy_swaps"` using Stage 2's deterministic initial assignment. At each iteration, inspect all unordered pairs of assigned slots in ascending slot-index order. For each pair, calculate the change in the original matrix objective. Apply the first improving swap, restart the scan, and count one iteration per applied swap. Stop at a full scan with no improvement or at `swap_iteration_limit` applied swaps.

Use a documented tolerance, initially `1e-12 * max(1, abs(old_total), abs(new_total))`; accept only a decrease greater than that tolerance. Do not change source membership during a swap. Validate the limit as a non-negative integer, with zero meaning return the greedy seed unchanged.

### Tests and done criteria

- Every accepted swap lowers total cost by more than tolerance; limit zero and a small positive limit are enforced.
- Slot/source uniqueness holds after each swap. Identical, zero, and near-tie matrices are deterministic.
- Final cost is no greater than the greedy seed cost. Greedy remains separately selectable and unchanged.
- Record applied swap count and solver time when profiling is enabled. No benchmark is required.

## Stage 4: Multiscale Descriptors

### Scope

Add independently computed 1x1, 2x2, and 4x4 descriptors. For full color, each cell contains Lab values produced by the existing conversion. For grayscale, each cell contains the `L*` value only; grayscale rendering is implemented in Stage 6. Compute each spatial partition directly from pixels, not by averaging the 4x4 descriptor.

Define multiscale as a cost objective, not as a screening shortcut:

`C_multi = 0.50 * C_1x1 + 0.30 * C_2x2 + 0.20 * C_4x4`

For full color, each scale's bin error is `2 * dL^2 + da^2 + db^2`, averaged over that scale's bins; this is the current 4x4 color cost generalized to each independent scale. For grayscale, each scale's bin error is `dL^2`, averaged over bins. Keep the 0.50/0.30/0.20 scale weights fixed in the public configuration; if weight customization is later added, weights become part of identities and cache keys. Exact multiscale evaluates all sources using this objective. Candidate pruning belongs only to the explicitly approximate sparse mode in Stage 5.

### Tests and done criteria

- Test descriptor shapes and values on uniform, horizontal, vertical, quadrant, and small-dimension fixtures.
- Test the weighted formula and deterministic costs, including ties. Verify 4x4 exact remains unchanged.
- Test cache separation between 4x4/multiscale and full-color/grayscale keys.
- Exact and greedy solvers accept the resulting matrix without depending on descriptor layout. No benchmark is required.

## Stage 5: Sparse Coarse-to-Fine Assignment

### Scope

Add `matching_algorithm="sparse"`. Unlike dense greedy modes, sparse must avoid computing detailed cost entries for every source/slot pair. Compute/cache cheap coarse per-slot/per-source descriptors first, rank sources deterministically for each slot, retain the best K candidates, and compute/cache the selected detailed objective only for graph edges. Use the same detailed objective as the configured descriptor mode; coarse ranking is candidate selection only and must not silently replace final edge costs.

Rank candidates using independently computed 1x1 and 2x2 descriptors, with coarse score `0.625 * C_1x1 + 0.375 * C_2x2` (the Stage 4 weights renormalized to sum to one). For each slot/source candidate pair, choose the crop with the lowest coarse score using the existing crop tie order. Retain up to K distinct source IDs per slot, then compute the full configured descriptor objective for every retained edge, selecting its best crop by that detailed objective. Coarse scores select graph edges only; they are not returned as assignment costs.

Use a complete bipartite matching implementation that can consume the sparse graph (for example SciPy's sparse full bipartite matching API). Represent absent edges structurally, never as an ordinary high/zero cost. Ensure zero-cost edges remain valid; if the chosen library requires positive stored weights, use a documented order-preserving transformation and recompute/report the original objective from the untransformed costs. Apply the deterministic tie policy after matching or through a tested stable resolution method.

Start at `sparse_candidate_count`. For capacity-constrained reuse, if no full matching exists, expand deterministically, for example `K = min(source_count, max(K + 1, 2*K))`, until a complete matching is found or a configured K/edge budget is exhausted. Unlimited reuse selects each cell's best retained detailed edge independently and does not expand source columns. A complete matching at a given K is the sparse solver's result; do not expand solely to improve quality. Distinguish proven infeasibility from exhausted search/time budgets. Any greedy-swap fallback remains within the retained graph and preserves capacities; Fast sparse never invokes Exact matching.

The sparse graph/matcher reports attempted/final K, retained edge count, fallback policy/use, reuse counts, descriptor/cost versions, and fixed K/edge/time budgets (K=256, 100,000 edges, 30 seconds for expansion and solving). A result optimizes only its retained graph and is not claimed to be the global Exact optimum. Cache keys cover content identity, normalization/EXIF/frame state, crop and fit geometry, cell dimensions, descriptor mode, and correction dependencies. Source decoding is avoided when all required descriptors are cached. Tie order is deterministic for fixed source IDs, settings, NumPy/SciPy versions, and floating-point environment; cross-version reproducibility is not promised.

### Tests and done criteria

- Tiny known graphs test complete matching, infeasibility, expansion, zero-cost edges, ties, rectangular matrices, deterministic source ordering, and no reuse.
- Verify selected costs are the original detailed matrix costs and all returned assignments are complete.
- Test all fallback policies and assert fallback metadata/identity. Ensure sparse fallback does not recurse into sparse.
- No large pool or performance benchmark is required.

## Stage 6: Grayscale Matching and Rendering

### Scope

Add `image_mode="grayscale"` independently of algorithm and descriptor mode. Convert input sRGB pixels through the existing linear-sRGB to D65 Lab conversion and retain `L*` only. For 4x4 mode, compute 16 independently partitioned lightness means and use `mean((L_target - L_source)^2)` as the cell/source cost. For multiscale mode, apply the same per-scale lightness cost and Stage 4 weights. Do not include source chroma after the defined sRGB-to-lightness conversion.

Render selected tiles as achromatic RGB. For neutral color, convert `L*` to relative linear luminance using `fy = (L* + 16) / 116`; use `Y = fy^3` when `L* > 8`, otherwise `Y = L* / 903.3`. Set linear R=G=B=Y, encode with the existing sRGB transfer function, clamp to [0, 1], and quantize with the established nearest-even rule. Apply matching-time correction consistently if enabled. Preview and final render must use the same prepared grayscale tile path; do not grayscale a completed color mosaic.

### Tests and done criteria

- Same-lightness colors produce equal grayscale descriptors within the conversion/quantization contract; different lightness produces the expected cost.
- Verify grayscale RGB output has equal channels after quantization in preview and final render.
- Cover algorithm/descriptor combinations, complete one-use assignments, blend boundaries, and cache/identity separation.
- Preserve full-color defaults and golden outputs. No benchmark is required.

## Stage 7: Color Correction and Matching/Rendering Separation

### Scope

Keep correction independent from algorithm, descriptor, and image mode. Preserve current linear-light mean blending as the default and preserve current output at its default strength. Extend its allowed strength to 1.0 only in this stage. Strength 1.0 is expected to remove tile detail; implement it as a valid boundary for evaluation, not as a recommended default.

Add optional Lab mean adjustment as a separate correction mode:

`Lab_adjusted = Lab_source + strength * (Lab_target_mean - Lab_source_mean)`

Compute source and target means as arithmetic means of their per-pixel D65 Lab values in each selected rendered tile/cell. Invert Lab to XYZ and linear sRGB using the matching D65/sRGB matrices used by the forward conversion, clamp linear RGB channels to [0, 1] for deterministic gamut handling, encode to sRGB, and quantize using nearest-even rounding. Add and test the inverse conversion rather than relying on a Pillow color conversion with different semantics. Ensure the same correction operation is used for matching descriptors when the mode says correction affects matching, and for preview/final rendering. Also support an explicit render-only correction mode in which assignment costs use uncorrected source descriptors; label this distinction in settings and identities.

### Tests and done criteria

- Test strengths 0, current maximum, intermediate values, and 1; reject non-finite/out-of-range values.
- Test Lab conversion, gamut clipping, deterministic quantization, and preservation of detail at strengths below 1 on controlled fixtures.
- Verify matching/rendering agreement for matching-correction mode and intentionally distinct cost/render behavior for render-only mode.
- Existing default renders remain byte-identical. No benchmark is required.

## Stage 8: Limited Source Reuse

### Scope

Add source capacities for reuse limits one, two, three, and unlimited. “Unlimited” means a source may fill every slot; it does not mean creating duplicate source identities or bypassing source eligibility. Implement capacitated assignment by expanding each source into the required number of solver capacity nodes (up to slot count) with the same original source cost, then collapse chosen nodes back to the original source ID. For finite limits, create only that many nodes. Keep deterministic ties by original source ID then capacity index.

Apply capacity semantics consistently to exact, greedy, greedy-swaps, and sparse. Sparse graph feasibility and K expansion must count capacities, not just distinct source IDs. Render each assigned occurrence normally and report repeated source counts. If a mode cannot yet support capacities, reject that combination rather than silently reverting to one-use.

### Tests and done criteria

- Limit one preserves existing assignments and rendered pixels.
- Limits two/three never exceed per-source counts; unlimited permits repeated use and remains complete when at least one source is eligible.
- Test rectangular cases, tie determinism, capacity-node collapse, sparse feasibility/fallback, and result metadata.
- No benchmark is required.

## Stage 9: Application and UI Integration

### Scope

Wire supported settings end-to-end through request validation, job settings, comparison, preview, rendering, cancellation, and result metadata. The primary UI offers Exact (default) and Fast Approximate (initially `greedy_swaps`). Keep Greedy and Sparse as programmatic/advanced comparison choices, with K, fallback, and iteration limit in advanced controls if exposed. An advanced comparison may run selected algorithms against the same already-imported pool, target candidates, layout, and visual settings. Algorithm changes rebuild dependent assignments/previews/outputs without reimporting the pool. Do not auto-select a winner; show each result and effective solver metadata. Also expose Full Color/Black and White, 4x4/Multiscale, relevant correction controls, and optional source reuse.

Reject invalid settings at the request boundary with a useful error. Persist effective settings in the job/result. Verify a setting change invalidates/rebuilds any dependent preview/cache and cannot publish a stale render.

### Tests and done criteria

- API validation and browser tests cover defaults, valid option combinations, invalid values, job identity, cancellation, preview consistency, render consistency, and algorithm changes reusing the imported pool while invalidating dependent results.
- The primary UI presents Exact and Fast Approximate; any direct Greedy/Sparse comparison remains optional and advanced. Compared results use identical inputs/settings, and the application does not automatically promote one algorithm as universally best.
- Run the existing focused browser and backend workflows plus the full test suite once at integration.
- No performance benchmark is required.

## Stage 10: Deferred Performance and Visual Evaluation

This stage is intentionally deferred until the implementation stages pass. Running it is not a prerequisite for implementing or merging individual feature stages unless the user asks for measured performance claims.

Run the benchmark harness directly as a developer/agent task, not through the end-user UI. Stage 10 is measurement and visual evaluation, not a feature that chooses an algorithm at runtime for an individual user. Use comparative evidence to recommend the Fast Approximate preset for stated representative workloads and document its speed/quality tradeoffs; do not claim a universal winner. Keep Exact available as the reference, and leave the user's Exact/Fast Approximate choice explicit. Expensive trials remain deferred unless explicitly authorized.

Use a repeatable, privacy-safe fixture set with a small correctness smoke case and larger workloads. Vary source count and slot count independently, including approximately 100, 250, 500, and 1,000 sources/slots where runtime permits, plus more sources than slots. Record candidate target count separately from source count and slot count. Keep the same inputs/settings across compared modes. Import/prepare each photo pool once per warm comparison session, then run the selected algorithms and visual settings against that same in-memory pool and target/layout inputs; do not re-import for every algorithm variant. Measure import separately. Also retain a cold end-to-end trial with a fresh session/cache so import-inclusive latency is visible. Identify both boundaries in reported results.

When practical, run repeated trials and report median plus range. Define cold versus warm explicitly: cold includes a fresh session and photo import; warm algorithm comparisons reuse one already-imported pool in the same session/process and report whether descriptor/source caches are warm. Capture import separately from comparison, assignment, preview, and render wall times; also capture peak RSS, cache stats, final grid, effective K/expansions/fallback, assignment metrics, and render metrics. Do not interpret nested stage timings as additive wall time.

Compare exact, greedy, greedy-swaps, and sparse; full color and grayscale; 4x4 and multiscale; correction/reuse options as implemented. Evaluate speed and quality across representative source/slot counts and settings; the preferred approximate preset may differ by workload, and recommendations must state their tested conditions. Separate assignment-objective error from rendered-image similarity. Define the rendered similarity procedure (color space, downsampling filter/size, alignment, and metric) once and apply it identically. Save private-safe output images or hashes for visual inspection; do not record private source paths/names. Treat numeric metrics as evidence, not a substitute for visual review.

Extend the benchmark harness to accept algorithm/visual settings and run multiple variants against the same imported pool; its current per-trial import flow is not sufficient for isolated warm algorithm comparisons. The harness may emit stable JSON and append results to `docs/BENCHMARK_RESULTS.md`. Report versions, machine, fixture description, source count, slot count, candidate count, settings, trial/cache state, import and processing timings, memory, errors, reuse, and fallback. Keep private paths/names out of reports. If expensive runs are unavailable, record them as deferred rather than blocking feature work or inventing results. Benchmark evidence may inform recommendations, but it does not remove the user's ability to choose an algorithm.

## Handoff Checklist for Each Stage

Each implementation prompt should name exactly one stage and ask the agent to:

1. Read this plan and the stage's owning code/tests before editing.
2. Implement only that stage and its required integration points; preserve unrelated worktree changes.
3. Add the listed focused tests and run them immediately after the edit, then run directly affected existing tests.
4. Report files changed, behavior/API decisions, tests run and outcomes, unsupported combinations, and any remaining plan ambiguity.
5. Do not run broad or expensive performance benchmarks unless explicitly requested. State “not benchmarked” rather than implying a speedup.