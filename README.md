# Photomosaic

Photomosaic is a local application for building print-resolution mosaics from a
collection of photographs. It provides a command-line engine and a loopback-only
browser workflow for import, explicit candidate comparison, preview, and print
rendering.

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
python -m pip install --only-binary=:all: -e .
```

This setup does not require administrator privileges and does not run Homebrew,
install operating-system packages, or modify system Python. The project pins
Pillow, pillow-heif, NumPy, SciPy, and PyPNG. Package installation needs access
to package indexes unless all wheels are already cached. The install command
requires binary wheels for external dependencies; if a compatible wheel is
unavailable, setup fails instead of source-building a dependency that may need
native libraries.
The supported release setup is Python 3.11 through 3.13 on macOS. Other local
platforms may work but have not been release-verified.

### HEIC and HEIF

HEIC/HEIF decoding is provided by the pinned `pillow-heif` Python package and
its available codec build. No separate system codec is installed by the
launcher. Support depends on the wheel available for the machine and the
specific container, image, and metadata features in a file; not every HEIF
variant is guaranteed. If a file's decoder or color metadata is unsupported,
the app reports an import error or asks for explicit color-fallback approval.
It does not silently install codecs or reinterpret unsupported metadata.

## Fast workflow evaluation envelope

The planned evaluation workload is 1,500 distinct eligible local-folder photos
after duplicate policy, three target candidates, sparse K=30, detailed 4x4
descriptors, correction strength 0, unlimited reuse, and a final assignment of
100-300 cells. The review image will have a longest side of 600-1,200 pixels;
the print target is a 7,200 x 10,800 RGB sRGB PNG at 300 DPI. This describes the
evaluation contract, not a performance result or a currently guaranteed
supported workload. Photos export and browser upload are separate intake
contracts from local-folder import.

The reference Mac documented for existing capacity work is a MacBookPro12,1
(Intel Core i5-5257U, 4 logical CPUs, 8 GiB RAM) running macOS 12.7.6. This is a
reference machine, not a verified minimum hardware requirement. Release setup
supports Python 3.11-3.13 on macOS with Pillow 11.3.0, pillow-heif 1.1.1,
NumPy 2.3.2, SciPy 1.16.1, and PyPNG 0.20220715.0.

The initial workload admission envelope is at most 1,500 files, 100 MB per
file, 8 GiB total compressed inputs, and 20 billion cumulative source pixels
(20,000 megapixels).
Supported containers are JPEG/MPO, PNG, TIFF, still WebP, P6 PPM, and decoder-
supported HEIC/HEIF. Unsupported formats or variants remain per-file failures.
The browser upload and Photos export paths additionally use up to 8 GiB of
private session storage for copies and temporary data; folder imports hash and
read originals in place. The persistent content cache is separately capped at
8 GiB.

For evaluation on the 8 GiB reference Mac, proposed process-tree RSS is at most
6 GiB. Proposed disk budgets are 8 GiB for persistent cache, 8 GiB for session
copies and transient work, and 1 GiB for output staging plus publication, with
at least 3 GiB additional free-space reserve (20 GiB total when on one volume).
These are admission and measurement budgets, not measured usage. Cache misses
reserve an estimated 32 bytes per probed pixel, up to 2 GiB for one decode;
native codecs may use more, so measured process-tree RSS remains authoritative.

### macOS launch

After setup, double-click `launch-macos.command` in Finder, or run it from a
terminal:

```sh
./launch-macos.command
```

The launcher starts the loopback-only browser app using `.venv`, opens the
environment or install packages; complete Setup
default browser at `http://127.0.0.1:8765/`. Closing an app tab ends its private
session; closing the last app tab stops the server and removes its temporary
data. If the browser misses the close notification, a five-minute inactivity
timeout provides a fallback. Quitting the browser or pressing Ctrl-C in
Terminal also stops the server. To use another port, set `PHOTOMOSAIC_PORT`
before launching. The launcher chooses another available port if the requested
one is already in use and prints the actual address in Terminal. Close older
app tabs or servers if they report an unavailable endpoint. The launcher does
not create an environment or install packages; complete Setup first.
Alternatively, start the app directly with
`python -m photomosaic serve --host 127.0.0.1 --port 8765` from the activated
environment.

The Desktop `Photo Mosaic.command` shortcut starts the launcher in the
background and attempts to close its own single-tab Terminal window. macOS may
ask for permission to control Terminal. Other Terminal windows and windows with
multiple tabs are left alone. If startup fails, an alert gives the path to a
temporary log file.

## Test

```sh
python -m unittest discover -s tests -v
```

The focused browser intake tests also use Node.js 18 or newer:

```sh
node --test tests/test_browser_intake.js
```

The foundation test uses a programmatically generated synthetic PNG fixture and
does not require personal photographs or external fixtures.

## T7 command-line workflow

Run the commands from the activated environment. Select one to three targets
with repeated `--candidate` options. All listed source paths form the frozen
eligible tile pool for every fit, including every selected candidate. To replace
a candidate, run `compare` again with the replacement selection. Each command
builds its own pool; the private analysis cache persists across commands.

Final and preview PNG encoding accepts `--compression-level 1`, `2`, or `3`
(default `1`). PNG output remains lossless; level 1 favors encoding speed and
the effective level is included in render results. The browser Print step
offers the same setting.

```sh
python -m photomosaic import photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --width 2400 --height 3600 photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --target photos/target-a.jpg --width 2400 --height 3600 --dpi 200 --preview preview.png photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --target photos/target-a.jpg --width 2400 --height 3600 --dpi 200 --output print.png --expected-job-id "$JOB_ID" photos/*
python -m photomosaic score --target photos/target-a.jpg --width 2400 --height 3600 --preview preview.png photos/*
python -m photomosaic score --target photos/target-a.jpg --width 2400 --height 3600 --output print.png --expected-job-id "$JOB_ID" photos/*
```

For fast grayscale structure matching:

```sh
python -m photomosaic compare \
  --image-mode grayscale \
  --matching-algorithm ranked_grayscale \
  --ranked-candidate-window 32 \
  --candidate photos/target.jpg \
  --width 2400 --height 3600 photos/*
```

For fast full-color rank matching:

```sh
photomosaic compare \
  --image-mode full_color \
  --matching-algorithm mean_oklab_pca \
  --oklab-candidate-window 32 \
  --candidate photos/target.jpg \
  --width 2400 --height 3600 photos/*
```

Set `JOB_ID` to the `job_id` in the reviewed score or comparison JSON for the
corresponding command. The CLI recalculates the assignment and refuses
publication if the ID does not match. The ID binds the chosen assignment,
layout, pool, blend, DPI, and PNG compression level; the comparison ID also
binds its candidates. It is not a
persistent saved job. A grid aspect mismatch above 2% also requires
`--approve-grid-mismatch` for printing.
Preview and print paths must be new; replacement is not offered. Original
input paths are protected, including excluded duplicates and files that failed
to import.

For a one-pass export without reviewing a prior preview, explicitly opt in:

```sh
python -m photomosaic score --target photos/target-a.jpg --width 2400 --height 3600 --output print.png --export-without-review photos/*
python -m photomosaic compare --candidate photos/target-a.jpg --candidate photos/target-b.jpg --target photos/target-a.jpg --width 2400 --height 3600 --output print.png --export-without-review photos/*
```

The opt-in requires `--output` and cannot be combined with `--expected-job-id`.
It does not approve grid mismatches or bypass source and output safety checks.
Use `--preview` as well if a preview is wanted in the same invocation.

Output is JSON on stdout; candidate progress and errors are JSON on stderr.
Ctrl-C during comparison requests cancellation between candidates and returns
`partial` results. Candidate results are ordered by exact mean assignment error
and stable target ID; the relative match score is supplementary, not percent
fidelity. RMSE is reported exactly. A provisional advisory threshold of 20.0
RMSE warns at and above that value; it maps to a 33.3 relative match score under
score v1. This is not an empirically calibrated fidelity or print-quality
threshold and must be revised after real-photo assessment. Individual import failures do not stop
other files. Duplicates are excluded by default; `--include-duplicates`
includes separate files with identical bytes. Color fallback requires
`--approve-color-fallback`. Use `--tile-fit fill` to rotate as needed and crop
only as much as necessary to fill each tile, or `--tile-fit pad` to rotate as
needed and place the entire photo on deterministic 128/128/128 padding.
Clockwise 90-degree rotation is used when source and tile orientations differ;
In fill/crop mode, the browser can review only mismatched source/tile ratios and
optionally pin a subject crop or a 90/180-degree explicit rotation. Fixed crops
are stored as normalized post-rotation coordinates and are reused unchanged in
matching, preview and print; reset restores automatic start/center/end crop
behavior. Pad mode ignores fixed-crop intent and preserves the full source.
EXIF orientation is applied before that step and original files are unchanged.
See `python -m photomosaic compare --help` and `score --help` for tile shape,
cell limit, blending and single-target scoring.

CLI score and compare commands expose `--matching-algorithm exact|greedy|greedy_swaps|sparse|ranked_grayscale|mean_oklab_pca` (Exact is the default). They also accept `--source-reuse-limit one|two|three|unlimited`, `--swap-iteration-limit`, `--sparse-candidate-count`, `--sparse-fallback none|greedy_swaps`, `--descriptor-mode 4x4|multiscale`, and `--image-mode full_color|grayscale`. Existing `--blend`, tile shape, and tile-fit options remain unchanged. For explicit Fast Approximate parity use sparse, reuse one, K 30, fallback none, 4x4 descriptors, full color, and blend 0.

Ranked Structure is a grayscale-only heuristic, requires `--blend 0` and
`--descriptor-mode 4x4`, and uses CIELAB lightness descriptors. Its `--ranked-candidate-window`
defaults to 32 and is limited to 1–256. Source reuse limits still apply;
infeasible capacity or an incomplete candidate graph fails explicitly.
Each source is loaded once and described using the rendered fit for each
distinct output cell size.
Score and comparison JSON identify the algorithm, window, version, heuristic
optimality scope, and source reuse counts; the result is not globally optimal.
For M sources, N cells and a fixed window K, descriptor and PCA setup is
O(M+N), sorting is O(M log M + N log N), and the retained candidate graph
requires O(NK) time and space instead of an M-by-N cost matrix.

Fast Color Rank (OKLab) is a full-color heuristic using mean linear-light
color converted to OKLab and a PCA rank fitted to the combined source and
target means. It compares squared OKLab distances only within the configured
`--oklab-candidate-window` (default 32, range 1–256). It preserves mean color
and brightness but not tile structure, and is neither globally optimal nor a
CIEDE2000 comparison. Source reuse capacity applies; the bounded greedy
assignment can fail even when the candidate graph is feasible, and never
falls back to another algorithm. Matching
correction cannot use a nonzero blend; render-only correction does not change
the ranking. JSON metadata identifies the heuristic, window and reuse counts.
OKLab RMSE uses OKLab distance units; its relative score v2 is
`100 * max(0, 1 - RMSE)` and its advisory threshold is unconfigured.
The provisional 20.0 threshold applies only to the other matching modes.
For M sources, N cells and a fixed window K, PCA setup is O(M+N), sorting is
O(M log M + N log N), and the candidate graph requires O(NK) time and space;
no M-by-N cost matrix is constructed.
The synthetic mean-only complexity benchmark (not a visual-quality test) is
run with `PYTHONPATH=. python tests/benchmark_mean_oklab.py --sizes 2000 4000 --window 32`.

Matching modes expose Exact as the quality reference and Fast Approximate,
Greedy Approximate, or Sparse Approximate for larger pools. Sparse mode uses
bounded coarse-to-fine candidate search, versioned persistent descriptors, and
never falls back to Exact matching. Its optional greedy-swap fallback is
restricted to retained edges. Repeated-source use remains "once per source"
by default; finite and unlimited reuse settings are supported.
Sparse search is capped at K=256, 100,000 retained cell/source edges, and 30
seconds each for graph-feasibility expansion and assignment solving. A result
optimizes only the retained graph; it is not claimed to be the global Exact
optimum. Exhausted budgets and proven graph infeasibility fail explicitly.

The app keeps import metadata, browser thumbnails and compact immutable
descriptors in a private, versioned persistent cache. On macOS its default location is
`~/Library/Caches/Photomosaic/v2`; elsewhere it is
`${XDG_CACHE_HOME:-~/.cache}/photomosaic/v2`. Set `PHOTOMOSAIC_CACHE_DIR` to
choose a different base directory (the version directory is added beneath it).
CLI imports reuse metadata without creating or reading thumbnails; browser
imports create thumbnails when needed. The cache is bounded to 8 GiB by default
with least-recently used entry eviction. `python -m photomosaic clear-cache`
explicitly clears the current version. Session cleanup removes uploads and temporary files but keeps
cache artifacts. Originals and full-resolution RGB pixels are never persisted.

Every import hashes the source bytes before looking up cached artifacts. The
cache key is content-derived and does not contain source paths. Each imported
pool item separately retains a path-specific device/inode/size/mtime snapshot
and content hash. Comparison, preview, and print continue to hash and verify
their source files against that snapshot; a cache hit never substitutes for
source verification or silently accepts a changed file. Files are checked for
state changes while hashing and decoding. Folder imports read originals in
place; browser uploads and Photos album exports copy originals into temporary
session storage and remove those copies at session cleanup. They remain distinct
intake contracts: each file is limited to 100 MB and a pool import is limited to
8 GiB of compressed input. The separate 8 GiB session limit applies to copied
uploads/exports and temporary session data; folder imports read originals in
place and are not charged against that copy-storage limit.

Import currently uses one ordered worker and a queue capacity of one. Before a
cache-miss decode, probed dimensions reserve an estimated 32 bytes per pixel,
including normalization and native-buffer allowance, with a default 2 GiB
per-decode working-set ceiling. This is a conservative admission estimate, not
a promise about native decoder RSS. The separate cumulative analysis limit is
20 billion pixels. Cache keys include source content, normalization,
EXIF/container orientation, effective rotation, fixed crop, tile aspect, fit,
blend/correction, image/descriptor mode, chunk settings, and cost/correction
versions.

The Python API also accepts `AssignmentSettings(matching_algorithm="greedy")`
for preview building and target ranking, or `matching_algorithm="greedy"` in
`solve_assignment`. Exact remains the default. Greedy sorts the existing full
cost matrix by cost, cell index, and source ID, subject to the selected reuse
limit; its result need not be optimal. The API also supports greedy swaps and
sparse matching, and finite or unlimited reuse. Assignment results include the
algorithm and its version; assignment IDs use `assignment-v2` and differ from
Stage 1 IDs, including for exact results. The CLI exposes the same matching
algorithms through `--matching-algorithm`; the browser offers matching presets.

Width and height are explicit output pixels; DPI determines physical size.
The app selects the best-fitting regular grid using at least 90% of the feasible
cell capacity. Capacity is bounded by eligible sources and their reuse limit,
the optional cell limit, the output pixel dimensions, and a 1,500-cell safety
limit (including with unlimited reuse). Integer partition edges cover every
output pixel without gaps or overlaps. Layout JSON reports
`perfectly_fitted`; it is true when integer grid geometry has the exact selected
nominal ratio. If the output dimensions and selected tile shape cannot achieve
the requested geometry, the UI or JSON
reports the grid mismatch for explicit approval instead of silently accepting
an incorrect fit. Matching, preview, and final rendering use the same rotation,
fill/crop or pad, and padding-color rules.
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
probing and normalization for JPEG, MPO, PNG, TIFF, still WebP, P6 PPM, HEIC/HEIF,
and formats whose installed decoder support is verified. Decoding selects the
first frame, applies EXIF/container image orientation exactly once, and records
the policy. For MPO, this is the primary image stored in the file; other images
are ignored. Tile fitting may then rotate the oriented pixels clockwise by 90
degrees to match a different landscape or portrait tile shape; the source file
is never modified. Untagged images are explicitly assumed to be sRGB. ICC profiles are converted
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
An existing destination is never replaced; `replace=True` is refused.

Benchmark methodology and measured 12 MP results are in
`docs/T6_BENCHMARK.md`. The 400 MP limit has not been exercised by a benchmark.

## T8/T9 local browser app

Start the loopback-only HTTP backend with:

```sh
python -m photomosaic serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` in a browser on the same Mac when starting it
directly. The app binds only to loopback and is not a remote service.

The server requires an exact loopback `Host`, matching loopback `Origin`, and a
per-session bearer token or `X-Session-Token`. The browser holds its token in
memory and does not receive arbitrary server filesystem access. To import a
local folder, enter its absolute path or use **Browse**, then explicitly
authorize it and choose whether to include subfolders. Browse uses macOS
`/usr/bin/osascript` and a native folder dialog on the machine running the
server; it requires an interactive macOS desktop session and may be blocked by
system permissions. Cancellation leaves the path unchanged. On other platforms,
or if the dialog is unavailable, enter the path manually. Browser folder
pickers do not provide the absolute path needed for in-place imports.

On macOS, **Browse Photos albums** selects a user-created album from the Photos
library currently open in Photos. macOS may ask permission for Terminal or
Python to automate Photos; allow it in Privacy & Security if prompted. Confirm
the temporary-copy checkbox and choose **Import Photos album** to export
unmodified originals into private session storage. Originals in Photos are not
modified. Photos may need to download iCloud originals; videos are skipped and
reported, and edited versions are not used. If Photos cannot report an
original's size or export it, that item is reported as a failure. Live Photo
motion components are not imported.

Albums must contain no more than 1,500 items, including videos; the app refuses an
oversized album before copying. The configurable backend constants
`MAX_PHOTOS_ALBUM_ITEMS` and `MAX_POOL_FILES` set the 1,500-item limit.
The app uses a 100 MB per-file limit, an 8 GiB private session-storage limit,
and a 20 billion-pixel cumulative analysis budget, plus a 250 million-pixel
per-file decode limit. Oversized workloads are reported as resource-limit
failures rather than silently imported. During an active Photos export, cancellation and session cleanup wait
for the current item to finish or be cancelled. Session copies are removed when
the session ends, including on tab close or after the five-minute idle timeout.
Forced process or system termination can prevent cleanup and may leave
temporary files.

Alternatively, select individual files in the browser upload control or drop
them onto the drop target, then choose **Upload and import**. Dropping folders
is rejected; authorize a folder instead. Browsers unable to identify dropped
folders must use the file picker. A new selection replaces the previous one.
Uploads are copied to private session storage; folder imports read originals
in place. Both routes limit imports to 1,500 files, 100 MB per file, and the
configured 8 GiB private session-storage budget. Imports show progress and individual
failures. Exact duplicates are excluded by default and can be included as
separate tiles.

Select one to three target candidates explicitly. Each comparison fits only
those candidates against one shared pool that includes all selected targets;
replace candidates and compare again as needed. Results show RMSE, exact mean
assignment error, and the supplementary 0-100 relative match score. The RMSE
warning threshold is provisionally 20.0 and warns at and above the boundary;
the UI labels it provisional pending real-photo validation. Paper
presets, custom inches or centimeters, fill-paper or keep-target-shape fitting,
DPI, nominal tile shape, cell limit, and blending are available. Review the
paper-fit notice when shown: it compares `abs(paper aspect / target aspect - 1)`
with a 2% threshold after orienting presets for each candidate. Fill paper crops
the target; Keep target shape preserves its ratio and may leave the sheet unfilled.
Automatic tile shape follows the paper aspect for Fill and each target aspect
for Keep; manual shapes remain available. Review the
private preview and crop, upscaling, grid, output, memory, and disk warnings
before approval. In the preview, retouch can change the correction method and
strength without rematching or changing tile choices, crops, rotations, or
positions. Update and review the preview again before rendering. Retouch starts
from the original assigned tiles and is available after Fast preview (Sparse),
whose matching correction remains zero. Comparison scores and matching settings
still describe the original match. Lab mean shift is unavailable in grayscale.
Enter a new absolute destination path to render; the browser
can also download the private preview PNG.

Imports, comparisons, previews, and renders expose status and cancellation.
Changing pool, candidate, or comparison settings invalidates prior comparison
and preview state. Session files and cache data are private; use **End private
session** to delete them. `replace=True` is refused and existing output files
are never overwritten. The local process can read only a folder the user
explicitly authorizes in the app, or files explicitly selected for upload; it
does not transmit images to a remote service. Imported source files are read in
place and are not modified. Private normalized data and job artifacts are
stored in the local session and removed when the session is ended. Do not use a
shared or untrusted machine for sensitive images.

### Scores, output limits, and resources

Candidates are compared only when explicitly selected (one to three), against
the same eligible tile pool and settings. The 0-100 relative match score is a
bounded comparison aid, not a percent-fidelity estimate, probability, or print
quality guarantee. The exact mean assignment error and RMSE are the more direct
metrics; candidates are ordered by exact mean assignment error. RMSE 20.0 is a
provisional advisory warning boundary, inclusive at 20.0. It has not been
calibrated against real-photo visual assessments and must not be presented as
empirically calibrated. A warning does not reject a candidate.

Output is limited to 40,000 pixels on either side and 400 million pixels in
total. Outputs above 200 million pixels require resource review. These are
enforced upper bounds, not evidence that the maximum will render on a given
machine. The largest release smoke test is 12 MP; the 400 MP limit has not been
exercised. Check free space on the output volume, allow for temporary PNG and
validation data, and expect memory and runtime to vary with image dimensions,
pool size, cell count, and native image libraries. Estimates are guidance, not
guarantees. A large photo pool does not imply a large number of mosaic cells:
each source can be used at most once, so a complex target may look coarse at
normal viewing distance. Inspect the preview before rendering. PNG size depends
on image content.

### Troubleshooting

- `No module named ...`: activate `.venv` and rerun
  `python -m pip install --only-binary=:all: -e .`.
- HEIC/HEIF import fails: confirm setup completed and check the reported codec
	or metadata error. The launcher will not install a system codec; unsupported
	variants need an explicitly approved conversion or color fallback.
- Port 8765 is already in use: stop the other local server or set
	`PHOTOMOSAIC_PORT` to an unused port before launching.
- Output or resource check fails: choose a smaller output, reduce the cell
	count, free disk space on the destination volume, or use a machine with more
	available memory. Do not treat the configured maximum as a recommended size.
- Comparison or rendering is cancelled: the partial comparison is not a
	completed ranking, and cancelled output is not published. Start a new
	comparison or render after reviewing the settings.

## T2 image pool and private cache

`ImagePool` inventories T1 image records, hashes source bytes to identify exact
duplicates, and lets callers include or exclude duplicate files through
`include_duplicates` or `set_duplicate_inclusion()`. `PrivateAnalysisCache`
stores normalized thumbnails and metadata in a private, versioned cache
directory. Its persistent mode is used by the server and CLI; session cleanup
leaves content-derived artifacts intact. Temporary mode remains available for
isolated callers and removes its data on cleanup. Pool, file, storage,
cumulative-analysis, and per-decode working-set limits are configurable through
`PoolLimits`.
