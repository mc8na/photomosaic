# T5 ranking benchmark

## Method

Measured on a MacBookPro12,1 (`x86_64`, Darwin 21.6.0), Python 3.11.9,
NumPy 2.3.2, and SciPy 1.16.1. Each pool used deterministic random 64 x 64
RGB `uint8` images. The target candidates were the full pool: 4, 8, or 12 synthetic source photos.
The benchmark grid had exactly 4 target cells (8 x 8 output, square tile shape,
cell limit 4). Ranking used the
default T4 assignment settings with pruning enabled and K=5. Pool creation
was outside the timed interval. Ranking elapsed time used `time.perf_counter`;
peak process RSS was measured separately for each fresh Python process with
macOS `/usr/bin/time -l` (includes interpreter and library imports).

## Results

| Pool photos | Target cells | Source images per exact candidate | Ranking time | Exact targets | Pruned targets | Peak process RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 4 | 4.14 s | 4 | 0 | 60,145,664 bytes |
| 8 | 4 | 8 | 19.43 s | 7 | 1 | 60,375,040 bytes |
| 12 | 4 | 12 | 28.61 s | 7 | 5 | 60,448,768 bytes |

The measured workload is a small-grid synthetic benchmark, not a representative
photo-resolution or full-size-grid guarantee. RSS is dominated by the Python,
NumPy, and SciPy process baseline at these sizes. Candidate count and exact
assignment work noticeably affect latency even with only four cells; pruning
helped at 8 and 12 photos but did not make those runs cheap. Larger grids,
source arrays, blending, or concurrent jobs were not measured.

## Resource policy proposal

The implementation evaluates candidates sequentially and retains only one
candidate's T4 cost matrix at a time. Each matrix is subject to
`AssignmentSettings.max_cost_matrix_bytes`, default 512 MiB, which is T4's
estimated working-set guard rather than a process RSS guarantee. Imported pool
count remains governed by T2's `PoolLimits.max_pool_count` (default 5,000).
Ranking itself has no lower hard pool-count cap; it does not allocate a
pool-by-candidate tensor.

The benchmark is a single-run synthetic signal, not sufficient evidence for a
new exact-ranking support limit. It suggests further measurement is needed for
8 or more photos, but it is not used to claim or enforce an 8-photo limit.
Representative photographs, larger grids, blending, repeated runs, concurrency,
and process-RSS baselines must be measured before changing the product scope.
The benchmark source limit remains unchanged unless the user approves a later
proposal based on adequate evidence.

Cancellation is observed between candidate calculations. A single T4 cost
calculation and stable assignment solve are not interruptible, so cancellation
latency can be as long as one candidate's processing time.