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

## T2 image pool and private cache

`ImagePool` inventories T1 image records, hashes source bytes to identify exact
duplicates, and lets callers include or exclude duplicate files through
`include_duplicates` or `set_duplicate_inclusion()`. `PrivateAnalysisCache`
stores normalized thumbnails and metadata in private per-session directories.
Cache entries use a versioned key derived from source content and normalization
settings. Pool, file, storage, and analysis limits are configurable through
`PoolLimits`. Cache directories and files are cleaned explicitly and on context
manager exit.
