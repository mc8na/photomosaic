# Photomosaic

Photomosaic is a local application for building print-resolution mosaics from a
collection of photographs. A command-line engine supports import, single-target
scoring, explicit candidate comparison, preview, and print rendering; the browser
application is not yet built.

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

## T7 command-line workflow

Run the commands from the activated environment. Select one to three targets
with repeated `--candidate` options. All listed source paths form the frozen
eligible tile pool for every fit, including every selected candidate. To replace
a candidate, run `compare` again with the replacement selection. The pool and
cache are private to each command and are not persisted.

```sh
python -m photomosaic import photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --width 2400 --height 3600 photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --target photos/target-a.jpg --width 2400 --height 3600 --dpi 200 --preview preview.png photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --target photos/target-a.jpg --width 2400 --height 3600 --dpi 200 --output print.png --expected-job-id "$JOB_ID" photos/*
```

Set `JOB_ID` to the `job_id` in the reviewed comparison/preview JSON. The CLI
recalculates the selected candidates and refuses print publication if the ID
does not match. The ID binds the chosen assignment, comparison candidates,
layout, shared pool, blend and DPI; it is not a persistent saved job. A grid
aspect mismatch above 2% also requires `--approve-grid-mismatch` for printing.
Preview and print paths must be new; replacement is not offered. Original
input paths are protected, including excluded duplicates and files that failed
to import.

Output is JSON on stdout; candidate progress and errors are JSON on stderr.
Ctrl-C during comparison requests cancellation between candidates and returns
`partial` results. Candidate results are ordered by exact mean assignment error
and stable target ID; the relative match score is supplementary, not percent
fidelity. RMSE is reported exactly and no advisory threshold is configured
pending real-photo visual assessment. Individual import failures do not stop
other files. Duplicates are excluded by default; `--include-duplicates`
includes separate files with identical bytes. Color fallback requires
`--approve-color-fallback`. See `python -m photomosaic compare --help` and
`score --help` for tile shape, cell limit, blending and single-target scoring.

Width and height are explicit output pixels; DPI determines physical size.
The CLI uses the fixed output aspect and does not provide paper presets,
centimeter conversion, or keep-target-shape controls. Preview scales the same
assignment and crops to a smaller integer grid; rounding can change cell
shapes slightly, so preview pixels need not exactly match the print. Scores
are relative, not probabilities or promises of print quality. Blending changes
tile colors. Review crop, upscaling, grid and output warnings before printing;
the renderer's resource estimate is not a guarantee of available memory or
disk space. PNG size varies with image content. A small pool produces few
cells and may not resemble a complex target at normal viewing distance.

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

## T8 local app backend

Start the loopback-only HTTP backend with:

```sh
python -m photomosaic serve --host 127.0.0.1 --port 8765
```

The server binds only to loopback and requires an exact loopback `Host`, matching
loopback `Origin`, and per-session bearer token or `X-Session-Token`. Create a
session with `POST /api/session`, then authorize a folder with
`POST /api/authorize-folder`, or upload base64 files with `POST /api/upload`.
Pool import and comparison use `POST /api/import` and `POST /api/compare`.
Preview, status, cancellation, render, and private preview download use
`POST /api/preview`, `GET /api/status/{job_id}`, `POST /api/cancel/{job_id}`,
`POST /api/render`, and `GET /api/download/{preview_id}`.

Browser folder upload and private downloads are separate workflows; a browser
is not given arbitrary server filesystem access. Replacing a destination with
`replace=True` is always refused, and existing destinations are never
overwritten. Session files and cache data are private and removed on deletion.

## T2 image pool and private cache

`ImagePool` inventories T1 image records, hashes source bytes to identify exact
duplicates, and lets callers include or exclude duplicate files through
`include_duplicates` or `set_duplicate_inclusion()`. `PrivateAnalysisCache`
stores normalized thumbnails and metadata in private per-session directories.
Cache entries use a versioned key derived from source content and normalization
settings. Pool, file, storage, and analysis limits are configurable through
`PoolLimits`. Cache directories and files are cleaned explicitly and on context
manager exit.
