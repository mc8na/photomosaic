# T12 capacity benchmark checkpoint

## Environment

- Machine: MacBookPro12,1
- CPU: Intel Core i5-5257U, 2.70 GHz, 4 logical CPUs
- Memory: 8 GiB
- OS: macOS 12.7.6 (`21H1320`)
- Free disk at measurement start: approximately 178 GiB
- Python 3.11.9
- NumPy 2.3.2, SciPy 1.16.1, Pillow 11.3.0, pypng 0.20220715.0

## Method

The benchmark harness uses `LocalAppBackend` for authorized import and comparison,
`create_preview` for preview generation, and the print worker for final PNG
rendering. Private datasets and reports are created under macOS private temporary
directories. Dataset generation is outside stage timing.

## Measured baselines

- Existing real-photo collection: 11 usable photos, one 665 x 1182 target candidate.
  Import took 1.263 seconds. One-candidate exact comparison took 44.604 seconds.
  The 24 x 36-inch layout resolved to a 3 x 3, 9-cell exact grid. Peak process
  RSS was 101,474,304 bytes.
- 500 synthetic 512 x 512 JPEG fixtures, one candidate: stopped after 7 minutes
  41 seconds because matching remained CPU-bound. The run did not complete, so
  no stage report or acceptance result is claimed.
- 1,500 synthetic 512 x 512 JPEG fixtures, import-only: stopped after 6 minutes
  7 seconds while active at approximately 349 MB RSS. The run did not complete,
  so no successful 1,500-import count is claimed.

## Capacity changes

- App pool and album limits: 1,500 files.
- Private session storage: 8 GiB.
- Per-file decode limit: 250 million pixels.
- Per-file compressed limit: 100 MB.
- Cumulative analysis budget: 20 billion pixels.
- Exact server comparison now releases full-resolution source arrays after each
  source is costed. Candidate cache references are not retained by comparison jobs.
- Exact cost and assignment contracts are unchanged. A pool-item differential test
  compares against canonical exact cost matrices for fill/pad and zero/nonzero blend.

## Acceptance status

Full 1,500-photo three-candidate, preview, and 7,200 x 10,800 PNG acceptance is
**unverified**. Exact mode is available and its differential path is covered, but
measured one-candidate 500-photo matching did not complete within the bounded
observation. No faster mode or faster-result score is claimed.

## Verification commands

```sh
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_browser_intake.js
.venv/bin/python tests/benchmark_capacity.py --source-dir photos --count 12 --candidate-count 1 --timeout 600
.venv/bin/python tests/benchmark_capacity.py --count 500 --candidate-count 1 --width 512 --height 512 --timeout 600
.venv/bin/python tests/benchmark_capacity.py --count 1500 --candidate-count 1 --width 512 --height 512 --import-only --timeout 600
```
