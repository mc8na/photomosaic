# T13 optimization and benchmark handoff

## Objective

Continue the Photo Mosaic performance upgrade on this Mac from the verified
10/50/100 synthetic baseline toward a complete 1,500-photo, three-candidate,
24 x 36-inch, 300-DPI exact workflow.

This is an implementation-and-profile task. Do not spend the next phase repeating
500-, 1,000-, or 1,500-photo end-to-end attempts before the first 10/50/100
real-folder baseline and at least one major optimization are measured.

## Repository state

- Handoff commit: `511c250`
- Working tree: only `.DS_Store` was untracked when this document was created
- No benchmark or app process should be left running before new work starts
- Full Python suite: 151 tests passing
- Browser intake suite: 9 tests passing
- Assignment suite: exact rectangular, tie, fill/pad, blend, and lazy-item tests passing

The 100 real images are now at `photos/`. They are private user files and must not
be copied, renamed, deleted, uploaded, or exposed in benchmark reports. Do not
commit the image files or benchmark report private data.

The available real dataset has 100 files, 435.7 MiB compressed, 84 MPO and 16 JPEG,
widths from 1,200 to 5,712 pixels, and heights from 1,200 to 5,120 pixels. All
100 files were successfully opened by Pillow in the handoff probe.

## What is already implemented

### Exact matching optimizations

- Lazy `PoolItem` cost construction loads one source and releases it after cost construction.
- The server uses pool items directly instead of retaining `SourceImage` arrays for every source.
- Cross-candidate descriptor entries are cached by source ID, crop index, target cell dimensions,
  fit mode, nominal aspect, blend strength, target mean, and descriptor chunk size.
- The descriptor cache is bounded and cleared after comparison terminal, cancellation, or failure.
- Stable exact assignment subproblems are memoized within `_stable_assignment()`.
- No cost formula, crop tie order, blend rule, source-ID tie rule, assignment objective,
  or exact assignment contract was changed.

Relevant implementation:

- `photomosaic/assignment.py`: `_stable_assignment()`, `_assignment_costs()`,
  `calculate_costs_from_items()`, `build_preview_data_from_items()`
- `photomosaic/server.py`: comparison job setup and candidate loop
- `tests/test_assignment_t4.py`: lazy item/canonical exact differential coverage
- `tests/benchmark_capacity.py`: synthetic and source-folder benchmark harness

### Capacity changes already in the committed baseline

- Pool/import/Photos album limit: 1,500 files
- Session storage limit: 8 GiB
- Per-file compressed limit: 100 MB
- Per-file decoded-pixel limit: 250 million pixels
- Cumulative analysis budget: 20 billion pixels
- 24 x 36-inch and 300-DPI final render support

These are configurable resource limits, not proof that every 1,500-image workload fits.

## Missing evidence

Do not claim success without a complete measured run.

Missing evidence includes:

- A real 10-photo cold/warm folder baseline
- A real 50-photo cold/warm folder baseline
- A real 100-photo cold/warm folder baseline
- Before/after cache optimization timings on the same real or synthetic workload
- A 500-photo real or synthetic completed exact run
- A 1,500-photo completed exact run
- A complete three-candidate real 1,500-photo preview and 7,200 x 10,800 PNG
- Cache hit/miss and per-stage memory measurements

The previous AppleScript benchmark attempts were not accepted results. They timed out
before export/trial reporting completed. Do not repeat AppleScript as the first benchmark;
use the real folder in `photos/`.

## Benchmark policy

The first implementation loop is a 10-photo, one-candidate benchmark. It is fast
enough for repeated stage-by-stage comparisons and will be the initial result
baseline for all speed stages. Do not require larger visual benchmarks until a
stage reduces enough runtime to make them practical.

After speed stages are accepted, use 100 real or synthetic photos for visual
comparison. A 100-photo pool is a planned visual checkpoint, not a requirement
for proving a small algorithm implementation correct.

For every optimization phase:

1. Run exact regressions.
2. Run real 10-photo cold and warm one-candidate comparisons first.
3. Use three candidates only after the one-candidate stage is stable.
4. Add 50- and 100-photo comparisons only when the later speed gates permit it.
5. Record import, source preparation, candidate cost construction, assignment, preview,
   final render, end-to-end time, peak RSS, temporary disk, and errors.
6. Re-run identical settings after the optimization.
7. Keep exact cost matrices and assignment identities unchanged where exact mode is claimed.

The initial benchmark command for each implemented stage is:

```sh
.venv/bin/python tests/benchmark_capacity.py --count 10 --candidate-count 1 --trial-type cold --timeout 600
.venv/bin/python tests/benchmark_capacity.py --count 10 --candidate-count 1 --trial-type warm --timeout 600
```

Use `--final` only when a stage specifically adds render or a renderer-change gate;
otherwise the stage checkpoint can stop after comparison and preview. Once the
10-photo stage passes, add one-candidate visual benchmarks at 100 photos if runtime
makes that practical. Larger 50/100/500/1,500 runs remain later gates, not early
implementation requirements.

Run one-candidate variants before three-candidate variants where isolation is useful:

```sh
.venv/bin/python tests/benchmark_capacity.py --source-dir photos --count 10 --candidate-count 1 --final --timeout 600
.venv/bin/python tests/benchmark_capacity.py --source-dir photos --count 50 --candidate-count 1 --final --timeout 600
.venv/bin/python tests/benchmark_capacity.py --source-dir photos --count 100 --candidate-count 1 --final --timeout 600
```

Run existing verification after every substantive implementation change:

```sh
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_browser_intake.js
.venv/bin/python -m py_compile photomosaic/assignment.py photomosaic/pool.py photomosaic/server.py photomosaic/renderer.py
```

A cold run is a fresh private backend/session/cache and OS/Python process. A warm run
is a repeat against the same dataset after a cold run. Do not expose private source
names or paths in reports.

500-, 1,000-, and 1,500-photo runs should be used after several stable 10/50/100
iterations, not after every small optimization.

## Optimization implementation order

### Phase 1: Complete real 10/50/100 baseline

Do not optimize a second path until the same real-folder baseline completes.

Task:

- Fix or harden `tests/benchmark_capacity.py` if needed.
- Use `photos/` as the source folder.
- Measure 10, 50, and 100 inputs for one and three candidates.
- Record full stage results and final PNG dimensions/DPI.
- Stop a trial at the documented timeout and record terminal status.

Gate: each 10/50/100 trial has a terminal `complete`, `failed`, `cancelled`, or
`timeout` result with an actual report.

### Phase 2: Profile and optimize import

Primary file: `photomosaic/pool.py`

Current flow copies, probes, decodes, hashes, and creates thumbnails serially.
Profile this with real MPO/JPEG inputs.

Implement in this order:

1. Hash once and avoid repeated full compressed-file reads.
2. Probe and decode once per import, retaining only the thumbnail and metadata after import.
3. Replace repeated `session.root.rglob()` storage scans with an incremental session-byte counter.
4. Batch cache metadata and thumbnail writes.
5. Preserve source snapshots and source verification semantics.
6. Preserve duplicate policy, EXIF orientation, ICC fallback, transparency, mixed formats,
   cancellation, individual failures, and cleanup.

Do not parallelize import until serial profiling identifies import as a bottleneck.

Gate: real 10/50/100 import remains complete and the full suite passes.

### Phase 3: Reuse exact source and target descriptors

Primary file: `photomosaic/assignment.py`

The exact cost API already has target descriptors and target means. Add reusable preparation
for source work only if cache keys represent every input affecting the result.

Cache key fields:

- Source content ID
- Source metadata affecting normalization
- EXIF orientation state
- Original normalized dimensions
- Fit mode
- Nominal aspect
- Crop position and bounds
- Cell width and height
- Blend strength
- Target cell mean for blend
- Descriptor chunk size
- Cost and cache versions

Do not use thumbnail arrays as exact descriptors. Downsampling is not exact unless
it is opt-in and clearly labeled separate from exact mode.

Gate: existing lazy/canonical differential tests pass, randomized exact cost tests pass,
and cache hit/miss measurements show a real benefit or the cache is removed.

### Phase 4: Optimize descriptor arithmetic

Primary file: `photomosaic/assignment.py`

Profile `_actual_crop_descriptor()`, `_descriptor_for_bounds()`, `_mean_linear()`,
`srgb_to_linear()`, and Lab conversion.

Allowed changes:

- Vectorize 4 x 4 bin sums without changing float64 or round-half-even behavior.
- Reduce repeated crop and resize calls.
- Precompute source crop/fit representations where geometry is identical.
- Reuse target descriptors and target means.

Required differential tests:

- Fill and pad.
- Blend 0.0, positive blend, and 0.5.
- Random rectangular source/target shapes.
- Reverse source ordering.
- Equal, near-equal, and exact-tie costs.
- Chunk sizes 1, 3, 32, and default.
- Uniform and near-uniform pixels.

Gate: exact cost arrays, crop indices, target descriptors, means, assignment IDs,
and stable assignments are identical on tractable fixtures.

### Phase 5: Reduce exact stable-assignment work

Primary file: `photomosaic/assignment.py`

The subproblem memoization already committed is only a first optimization.

Further implementation must preserve:

- `_objective()` exact `Fraction` representation.
- Existing float64 cost values.
- Lexicographic source-ID row selection.
- Existing SciPy result handling.
- Rectangular matrices.
- Cancellation between stable assignment rows.
- Existing source/crop tie contracts.

Do not use cost perturbation to force a tie. Do not assume SciPy's rectangular
assignment result itself provides the final stable contract.

Investigate one efficient method that reproduces the existing algorithm, including
exact and randomized brute-force differential testing.

Gate: tractable randomized matrices match the existing canonical solver exactly,
including assignment ID and every crop index.

### Phase 6: Improve server/candidate orchestration

Primary file: `photomosaic/server.py`

- Precompute target-independent layout/descriptor work once where safe.
- Keep at most one cost matrix active when possible.
- Reuse source work across candidates only with exact cache keys.
- Remove all comparison cache entries after success, failure, cancellation, or invalidation.
- Keep candidate arrays and preview data bounded.
- Preserve source verification, stale comparison invalidation, and preview identity checks.

Gate: 10/50/100 candidate jobs complete and source cleanup is measurable.

### Phase 7: Optimize full-resolution rendering

Primary file: `photomosaic/renderer.py`

- Reuse prepared source/crop/tile arrays within a bounded render cache.
- Avoid resizing the same tile repeatedly across strips.
- Preserve strip memory limits and streaming output.
- Preserve original fitting, crop, orientation, blend, resampling, metadata, ICC/sRGB,
  source verification, atomic publication, collision protection, and cancellation.

Gate: compare output pixels against the existing renderer on representative fixtures
for fill, pad, zero/nonzero blend, orientation, and uneven cells.

### Phase 8: Optional bounded parallelism

Only implement after serial profiling identifies a dominant stage.

- Profile import worker counts first, if import is dominant.
- Profile comparison worker counts only if the exact implementation is safe.
- Profile render worker counts only if strip rendering is dominant.
- Cap concurrent full-resolution allocations, disk I/O, process RSS, and temporary files.
- Preserve cancellation and failure cleanup.

Do not add parallelism merely to make benchmark code look faster.

### Phase 9: Approximate mode only if exact mode misses one hour

Do not implement this before exact 10/50/100 improvements are measured.

If required:

- Make it a separately selectable UI/API mode.
- Clearly label numerical scores and assignments as approximate.
- Preserve the exact grid, one-photo-per-cell policy, original rendering, and full-resolution PNG.
- Record changed descriptor resolution, pruning, assignment algorithm, and resource tradeoffs.
- Compare against exact mode on tractable real or synthetic fixtures.
- Do not claim visual quality from numerical metrics alone.

## Incremental large-scale gates

After stable 10/50/100 real-folder improvements:

1. 500 eligible sources, 1 candidate.
2. 500 eligible sources, 3 candidates.
3. 1,000 eligible sources if resource and time remain practical.
4. 1,500 eligible sources if resource and time remain practical.

A 500/1,000/1,500 run may be rejected for clear resource limits. It must never silently
ignore failed imports or lower grid size.

For a 1,500 run, acceptance requires:

- 1,500 eligible inputs accepted or every rejection explicitly reported.
- Three distinct candidate targets.
- The largest exactly fitted regular grid preserved.
- No source reuse.
- Target inclusion policy preserved unless explicitly changed.
- Preview generated.
- Complete 7,200 x 10,800 PNG at 300 DPI.
- End-to-end wall time below 3,600 seconds.
- RSS, disk, errors, and stage times recorded.

## Independent reviewer gate

After each substantive optimization phase:

- Review exactness, cancellations, cache keys, resource bounds, source verification,
  duplicate behavior, and regressions.
- Run differential tests.
- Run relevant and full suites.
- Report measured before/after timings only from same-settings runs.
- Do not declare an improvement unless both exactness and speed evidence are present.

## Prompt for the next agent

```text
Continue Photo Mosaic performance implementation from commit 511c250.
Read docs/T13_HANDOFF.md first, then inspect the current git status and diff.
Do not reset or commit unrelated changes.

Begin with a real-folder benchmark using photos/; do not use AppleScript or repeat
500/1500-photo acceptance attempts yet. Build or fix the smallest benchmark
necessary to run 10, 50, and 100 real eligible images through the actual app entry
points with 1 candidate and 3 candidates. Include cold/warm runs where practical,
preview generation, and the 24 x 36-inch 300-DPI final PNG for completed runs.
Record import, comparison, preview, render, end-to-end wall time, peak RSS,
temporary disk, grid size, formats/dimensions, and all failures. Keep private data
and filenames out of reports.

Do not claim success based on projections or synthetic-only tests. After the baseline,
profile photomosaic/pool.py and prioritize import versus matching versus rendering
based on measured stage share. Implement only the highest-value optimization first.
Use small, reviewed changes and preserve exact mode, stable tie-breaking, source
verification, cancellation, duplicate policy, one-use assignment, fitting, crop,
blending, metadata, and final resolution.

Before and after each optimization, run:
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_browser_intake.js

For exact matching changes, add randomized differential tests against the canonical
implementation and brute-force tractable matrices. Do not introduce an approximate
mode unless exact mode still misses the target after measured exact optimizations.

Report findings, measurements, reviewer findings, fixes, and remaining risks after
each phase. Stop any benchmark process you leave running if it exceeds the documented
timeout or is no longer needed.
```

## Optional commit command for the next agent

Only commit changes when requested:

```sh
git add docs/T13_HANDOFF.md

git diff --cached --check
git -c user.name="GitHub Copilot" -c user.email="copilot@github.com" commit -m "Document performance optimization handoff"
```
