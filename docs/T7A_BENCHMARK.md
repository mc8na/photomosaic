# T7a performance and correctness checkpoint

## Environment

- Machine: `Miles-MacBook-Pro.local`
- OS: macOS 12.7.6 (`21H1320`)
- Architecture: `x86_64`
- CPU: Intel Core i5-5257U at 2.70 GHz
- Python: 3.11.9
- Pillow: 11.3.0
- NumPy: 2.3.2
- SciPy: 1.16.1
- JPEG/MPO decoder available; HEIC was not present in the collection.

## Collection limitation

The workspace `photos/` collection contains 12 files totaling 2,450,087 bytes.
Eleven were usable. The collection is too small for the 500-, 1,000-, and
1,500-photo benchmarks required by the T7a plan. These pool sizes were not
fabricated by duplicating the available files and no 500-photo result was
extrapolated from synthetic or small-collection measurements.

Available real-image dimensions ranged from 665 x 1182, 768 x 1024, and
1182 x 665. The 720 x 480 preview used 6 cells; the 7200 x 10800 print also
used 6 cells with the square tile shape and cell limit 12.

## Real-photo measurements

| Run | Blend | Result |
|---|---:|---:|
| Cold inventory/import | 0.0 | 0.801 s; 12 inventory entries, 11 usable |
| Warm inventory/import | 0.0 | 0.457 s; 11 usable |
| Cold preview | 0.0 | 27.956 s; 6 cells |
| Warm preview | 0.0 | 28.980 s; 6 cells |
| Warm preview | 0.25 | 23.977 s; 6 cells |
| Three-candidate exact ranking/preview | 0.0 | 14.507 s; 3 completed, 11 pool sources |
| 24 x 36 inch print, 300 DPI | 0.0 | 119.945 s; 73654569-byte PNG |

Peak process RSS for the print/preview process was 276,770,816 bytes. A separate
three-candidate process peak RSS was 97,300,480 bytes. These are single-run
sample measurements, not guarantees.

## Not measured

- Representative 500-, 1,000-, and 1,500-photo real collections. These are deferred to the plan's later large-pool benchmark stage.
- Cold/warm 1,000- and 1,500-photo three-candidate comparisons.
- Candidate comparisons at both blend settings across larger pools.
- Multiple trials and a practical cross-session cache state.
- HEIC decoding because no HEIC source was available.
- Cancellation latency for cost construction and in-process solving.

## Resource and correctness status

The implementation has bounded per-file and pool limits, versioned private
thumbnail cache keys, source snapshots, lazy full-resolution reload, explicit
full-resolution release, per-candidate exact assignment, source/crop verification
for rendering, actual-cell crop resize equivalence, and collision-safe publication.
Publication is no-replace only: `replace=True` is refused and existing destinations are never overwritten.
Assignment solving remains interruptible only between candidates in the ranking
workflow; cost construction observes cancellation at chunk boundaries, while an
individual SciPy solve is not interrupted in-process. This limitation is not
represented as stronger cancellation than it is.

The T7a goal for 500-photo warm preview was not reached or falsified: no
500-photo real collection was available. The 1,000/1,500 goals are not claimed.
