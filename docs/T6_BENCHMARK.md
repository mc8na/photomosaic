# T6 Print Rendering Benchmark

## Environment

- Machine: MacBook Pro (`Miles-MacBook-Pro.local`)
- OS: macOS
- CPU: Apple Silicon per local `uname`/process environment
- Python: project `.venv` Python 3.11
- Dependency: PyPNG 0.20220715.0 for row-wise PNG encoding

## Method

Generated an in-memory 400 x 300 target and eight 400 x 300 source images with
seeded random RGB pixels. T3/T4 produced a 16-cell preview layout for a
4000 x 3000 output, and T6 rendered the 12,000,000-pixel RGB PNG with a
64-pixel bounded strip and 300 DPI metadata. The run used
`resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` for process peak RSS,
with wall time from `time.perf_counter()`. The benchmark image was written to a
temporary directory and decoded only by the renderer's own validation path.

## Result

- Output: 4000 x 3000 pixels (12 MP)
- Grid: 16 target cells
- Sources: 8 synthetic 400 x 300 RGB images
- PNG size: 35,736,113 bytes
- Wall time: 22.455 seconds
- Peak process RSS: 9,765,632 bytes (approximately 9.77 MB)

The 400 MP output limit is enforced but was not exercised. This result is a
12 MP bounded-strip measurement, not evidence that every 400 MP configuration
can render successfully.
