# Photo Mosaic Benchmark Results

Append a section after each implementation stage. Do not overwrite prior results.
Do not include private source names or absolute source paths.

## Required result format

```markdown
## YYYY-MM-DD - Stage N: Name

- Commit or worktree: `<identifier>`
- Machine:
- Python / NumPy / SciPy / Pillow:
- Fixture: `<synthetic fixture or private-safe real-photo description>`
- Benchmark contract: `<10 or 100> photos, <1 or 3> candidates, <cold or warm>`
- Settings: `<algorithm, image mode, descriptor mode, tile shape, fit, blend>`
- Grid: `<columns>x<rows>, <used> used photos, <cell count> slots`

| Mode | Cold seconds | Warm seconds | Assignment seconds | Mean error | RMSE | Relative score | Peak RSS | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| exact reference | | | | | | | | pass |

### Stage timings

- Import:
- Target/source load:
- Target descriptors:
- Source descriptors:
- Cost matrix:
- Assignment/swaps:
- Preview:
- Render:
- Publish:

### Cache and validation

- Descriptor cache hits/misses:
- Source cache hits/misses:
- Reused sources:
- Sparse expansion/fallback count:
- Exact differential failures:
- Acceptance criteria:
- Notes:
```

## Initial exact baseline

No stage benchmark rows have been recorded yet. Stage 0 must append the exact 10-photo, one-candidate cold and warm results before any algorithm changes are compared.

## 2026-12-24 - CLI matching and staged real-photo sweep

- Commit or worktree: working tree with implementation changes; no image files modified
- Machine: macOS 12.7.6, 4 logical CPUs, Python 3.11.9, NumPy 2.3.2
- Fixture: private real-photo folder, privacy-safe content fingerprint only
- Dataset availability: 126 usable files currently available; benchmark subsets requested as 10/50/100 with the selected target included as the sole candidate
- Benchmark contract: one candidate, fixed 3x3/9-cell checkpoint at 10 sources, 4x4 descriptors, full color, fill fit, blend 0, reuse one, and a 600-second job timeout
- Sparse Fast Approximate configuration: sparse, reuse one, K 30, fallback none, 4x4 descriptors, full color, blend 0

| Mode | Pool | Cold wall median/range | Warm wall median/range | Grid/cells | Assignment RMSE/error | Peak process RSS | Status |
|---|---:|---:|---:|---|---|---:|---|
| exact | 10 | 6.46 s / 6.46 s | 10.45 s / 10.45 s | 3x3 / 9 | not recorded in the current harness row | 76.25 MiB cold; 81.72 MiB warm | complete |
| exact | 50 | 25.29 s / 25.29 s | 10.69 s / 10.69 s | 7x7 / 49 | not recorded in this aggregate row | 80.42 MiB cold; 80.02 MiB warm | complete |
| greedy | 50 | 22.68 s / 22.68 s | 9.13 s / 9.13 s | 7x7 / 49 | not recorded in this aggregate row | 80.05 MiB cold; 80.31 MiB warm | complete |
| greedy_swaps | 50 | 22.45 s / 22.45 s | 9.65 s / 9.65 s | 7x7 / 49 | not recorded in this aggregate row | 79.98 MiB cold; 79.38 MiB warm | complete |
| sparse Fast Approximate | 50 | 62.72 s / 62.72 s | 5.73 s / 5.73 s | 7x7 / 49 | not recorded in this aggregate row | 82.34 MiB cold; 79.35 MiB warm | complete |
| exact | 100 | 74.69 s / 74.69 s | 33.89 s / 33.89 s | 10x10 / 100 | not recorded in this aggregate row | 108.84 MiB cold; 116.45 MiB warm | complete |
| greedy | 100 | 90.63 s / 90.63 s | 171.50 s / 171.50 s | 10x10 / 100 | not recorded in this aggregate row | 112.61 MiB cold; 117.46 MiB warm | complete |
| greedy_swaps | 100 | 73.92 s / 73.92 s | 42.43 s / 42.43 s | 10x10 / 100 | not recorded in this aggregate row | 111.75 MiB cold; 100.91 MiB warm | complete |
| sparse Fast Approximate | 100 | 292.13 s / 292.13 s | interrupted after exceeding six minutes without a completed report | 10x10 / 100 | not recorded in this aggregate row | 116.38 MiB cold; pending | cold complete; warm interrupted, no timeout evidence |

### 10-source stage timings

- Cold import: 1.03 s; compare: 5.35 s; end-to-end: 6.46 s
- Warm import: 1.02 s; compare: 8.66 s; end-to-end: 10.45 s
- Target/source load: 0.165 s cold; source descriptors: 1.945 s cold
- Target descriptors: 0.500 s cold; cost calculation: 5.007 s cold; stable assignment: 0.006 s cold
- Render/preview: not run in the core checkpoint

### Cache and validation

- Dataset fingerprint: privacy-safe aggregate hash recorded in raw private reports; no filenames or absolute paths
- Cold descriptor cache: 150 hits, 120 misses; warm pair also used the persistent private cache directory
- Import cache misses: 10; persistent cache remains private outside the repository
- 10-source grid: 3 columns x 3 rows, 9 slots
- Validation: 263 Python tests and 34 browser intake tests passed
- Caveats: The 10-source exact values are initial real-photo measurements, not 100/1,500-source evidence. Approximate modes are tradeoffs against exact on the same objective settings. The 100-source sparse warm trial was interrupted after more than six minutes and has no timeout or complete status. No PNG or raw JSON has been committed; private raw reports remain in temporary storage outside the repository.
