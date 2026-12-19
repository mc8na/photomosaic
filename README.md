# Photomosaic

Photomosaic is a local application for building print-resolution mosaics from a
collection of photographs. T0 establishes the Python package and its test and
dependency setup. Image processing and application functionality begin in later
tasks.

## Requirements

- macOS or another supported local platform
- Python 3.11, 3.12, or 3.13
- `pip` or another Python package installer

## Setup

Create an isolated environment and install the declared dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
python -m pip install -e .
```

## Test

```sh
python -m unittest discover -s tests -v
```

The foundation test uses a programmatically generated synthetic PNG fixture and
does not require personal photographs or external fixtures.

## T1 image records

`photomosaic.probe_image()` and `photomosaic.decode_image()` provide image-only
probing and normalization for JPEG, PNG, TIFF, still WebP, P6 PPM, HEIC/HEIF,
and formats whose installed decoder support is verified. Decoding selects the
first frame, applies image orientation exactly once, and records the policy.
Untagged images are explicitly assumed to be sRGB. ICC profiles are converted
to sRGB; malformed or unsupported color metadata requires
`approved_color_fallback=True` and that approval is recorded. Alpha is
composited over white in linear sRGB light. The default decoded-pixel limit is
250 million pixels and may be configured per call.

Malformed, unsupported, corrupt, codec-unavailable, memory-limited, and
oversized files return a per-file `ImageRecord.error` instead of raising through
a batch boundary. Original files are never modified.

## PNG dependency

T6 uses the maintained PyPNG package (`pypng==0.20220715.0`) for bounded,
row-wise PNG encoding. Pillow remains responsible for orientation/normalization
and temporary PNG decoding validation. PyPNG's public writer emits RGB PNG rows
without creating a full uncompressed output image in Python.

## T6 print rendering

`photomosaic.render_print()` renders an approved T4 `PreviewData` and T2/T4
sources to an explicitly chosen destination. It uses T3 pixel edges and source
crops, T4 blend settings, 64-row strips by default, and linear-sRGB blending.
Output PNGs are RGB, tagged sRGB, and carry exact integer PNG pHYs metadata for
the requested DPI (DPI is recovered to nearest rendered pixels per meter).

Rendering enforces the T3 40,000-pixel side and 400 MP limits, configurable
strip-memory limits, destination disk space checks, source-file protection,
cancellation cleanup, temporary validation, and collision-safe publication.
An existing destination is never replaced unless `replace=True` and the caller
supplies or rechecks an approved `DestinationSnapshot`.

Benchmark methodology and measured 12 MP results are in
`docs/T6_BENCHMARK.md`. The 400 MP limit has not been exercised by a benchmark.

## T2 image pool and private cache

`ImagePool` inventories T1 image records, hashes source bytes to identify exact
duplicates, and lets callers include or exclude duplicate files through
`include_duplicates` or `set_duplicate_inclusion()`. `PrivateAnalysisCache`
stores normalized thumbnails and metadata in private per-session directories.
Cache entries use a versioned key derived from source content and normalization
settings. Pool, file, storage, and analysis limits are configurable through
`PoolLimits`. Cache directories and files are cleaned explicitly and on context
manager exit.
