# Photomosaic implementation plan

Status: ready for task-by-task implementation. This repository starts with the
plan only; no task below should be assumed complete. Work one task at a time
and stop at its checkpoint. The user approves each task and any substantive
change in scope or design. Do not start a later task opportunistically.

## Product and constraints

Build a local application that accepts a collection of photographs, chooses a
target from that collection, and creates a single gap-free PNG resembling the
target when seen at a distance. Each source photo may appear at most once in
the mosaic. The target photo may also be used as one tile; include it by
default, with an option to exclude it. Extra sources can be unused. A user can
score a chosen target, request the five best targets, approve a preview, and
save a print-resolution result.

This is a new, independent project, not an extension of ASCII-Art. Its existing
local app may be consulted for security and workflow ideas, but must not be a
runtime dependency. Do not modify the ASCII-Art repository. macOS is the
primary initial platform; document other platforms honestly.

Use Python, Pillow, pillow-heif, NumPy, and SciPy. A maintained PNG streaming
library may be added when needed. Use a simple browser interface and unittest.
Declare dependencies in a manifest before installing them. Do not use admin
privileges or silently install native system packages.

## User experience and defaults

1. Import a batch of files, see progress and individual errors, and review the
   usable pool. Keep processing if an individual file is invalid. The collection
   can include HEIC/HEIF, JPEG, PNG, still WebP, TIFF, and P6 PPM where decoder
   support is verified. For multiple-frame or multiple-image inputs, use the
   first displayed image and report that choice; do not imply all frames were
   imported. Clearly report unsupported formats and metadata.
2. Choose a target and score it, or request the five best candidates. Show a
   preview and a relative match score; neither is a promise of print quality or
   a probability. Allow the target itself to be included in the tile pool.
3. Choose an automatic or explicit tile shape. Tiles are all the same nominal
   shape, not necessarily the same orientation as the original photographs.
   Portrait and landscape photos both work by cropping; never rotate a photo
   sideways just to make it fit. Show the average and worst retained photo area
   and flag heavily cropped images. Default to the shape among square, 3:2, and
   2:3 that maximizes mean retained photo area across the eligible pool; use a
   documented deterministic tie break. Users may choose any of those shapes.
   These are nominal shapes: the actual cell shape depends on the output and
   grid dimensions. Show the actual shape and any material deviation.
4. Offer an optional color-blending control, off by default. Preview, scoring,
   matching, and final output must use the same setting. Original files are
   never modified. The display must make clear that blending changes tile
   colors. Do not claim that it preserves exact original colors.
5. Choose print size and DPI. Offer 12 x 18, 18 x 24, 24 x 36, 36 x 48, and
   48 x 72 inch presets, plus custom inches or centimeters; offer 150, 200, and
   300 DPI, default 300. Presets follow target orientation. Custom dimensions
   are explicitly width and height: require the orientation to match the
   target, or ask the user to swap them; do not silently change custom input.
   Show actual pixel dimensions and physical size after rounding.
6. Offer `Fill paper` (default: crop the target to the chosen paper aspect)
   and `Keep target shape` (fit its long edge to the selected long edge, with
   the other edge derived from the target). Round the resulting pixel dimensions
   and use their aspect for the final target crop. Show any target crop and
   actual output dimensions before approval. Neither mode stretches the target.
7. Warn before rendering about tile upscaling, substantial source or target
   crops, output size, and estimated disk and memory needs. Explain that 256
   unique photos provide only roughly 256 mosaic cells, so a complex target
   may not be recognizable at normal viewing distance. The preview is the
   primary aid in judging quality.

Default hard output limits: 40,000 pixels per side and 400 million pixels.
Reject settings exceeding either limit, including after rounding. Warn above
200 million pixels. These are upper bounds, not a guarantee that every
machine can render the maximum; enforce measured resource requirements and
fail gracefully if resources are insufficient. At 24 x 36 inches and 300 DPI,
the result is 7200 x 10800 pixels. PNG size varies substantially with content;
show an estimate as a range, not a promise.

## Core technical decisions

### Image handling

Keep uploads, normalized thumbnails, previews, temporary files, and job data
in private per-session storage. Preserve originals. Apply image orientation
exactly once. Convert recognized embedded color profiles to sRGB for analysis
and rendering; treat untagged images as sRGB and disclose that assumption.
Implement and test HEIF container transformations and ICC/NCLX metadata with
the chosen decoder: do not blindly apply EXIF rotation a second time or claim
wide-gamut conversion works if it has not been verified. Unsupported or
malformed color metadata must produce a clear error or explicit user-approved
fallback; never silently misrepresent a color conversion. Record which policy
was applied. Handle transparency consistently by compositing over white in
linear light for both analysis and rendering. Output an RGB PNG tagged sRGB,
with DPI metadata.

Set a configurable per-image decoded-pixel limit, initially 250 million,
and enforce it before full decode where the format allows. Decompression-bomb
warnings, corrupt input, malformed metadata, unavailable codecs, and memory
errors must be handled without crashing the server. Set explicit per-file,
pool-count, session-storage and analysis-resource limits during implementation;
show limits and failures to the user. Do not promise 5,000-photo exact ranking
before it is measured. Obtain disk-space checks using the destination and
session filesystems separately when they differ.

Use content hashes to identify exact byte-for-byte duplicates; show duplicates
and let the user choose whether to include them. Separate uploads count as
separate photos only when the user explicitly includes duplicate files. Do not
silently remove images. Near-duplicate detection is optional later work, not a
release requirement. Cache private, oriented, color-normalized thumbnails and
metadata using a versioned cache key. Cache invalidation must reflect source
content and all normalization settings. For target analysis, provide enough
resolution for the grid and descriptor size rather than relying on a fixed
256-pixel thumbnail when it is too small.

### Grid and crops

For `P` eligible photos, use at most `P` cells. The user may optionally set a
lower cell-count limit. Excluding the target reduces `P` by one. Choose a grid
whose nominal `columns * tile_aspect / rows` approximates the requested
output aspect and uses as many photos as practical. The rounded output width
and height determined by the paper and fit settings take precedence over the
nominal tile shape. They determine the output orientation and the aspect of
the target crop; grid selection must not add another target crop or change the
output dimensions to force a nominal shape.

For output width `W`, height `H`, columns `C`, and rows `R`, the average cell
aspect is `(W / C) / (H / R)`. It can differ from the selected nominal tile
aspect, even before integer pixel partitioning. Specify and test a deterministic
ranking of candidate grids that balances source count and this aspect deviation.
Measure relative aspect error as `abs(average_cell_aspect / nominal_aspect - 1)`.
An initial 2% goal is desirable but not guaranteed for small pools or extreme
shapes. Show the actual cell aspect, deviation, and resulting source crops;
whenever the selected grid exceeds the goal, warn and require explicit
approval. Never stretch a target or source to hide the deviation. Select the
automatic nominal shape based on mean retained area at each candidate nominal
aspect; report actual retained areas using the resulting cell aspects.

Define the target crop in oriented source coordinates and the crop for each
tile in its oriented source coordinates. Try center plus two end positions
along the excess axis; a photo is still eligible only once no matter how many
crops are considered. No blank borders, stretching, or gaps. Actual output
pixel edges partition each axis with integer coordinates; distribute remainder
pixels over rows and columns. Use each cell's actual pixel aspect when
rendering and make the analysis crop consistent within pixel-rounding
tolerance, including when remainder pixels produce different cell aspects.
Target cell boundaries must correspond to those same output pixel edges.
At least one output pixel per row and column is required. Reject an empty
eligible pool or a cell limit below one with a clear error.

### Matching, scores, and ranking

For an initial working model, describe both each target cell and each cropped
tile with a 4 x 4 grid of average colors. Compute means in linear sRGB and
convert to CIELAB with a documented D65 reference. Include spatial samples so a
dark top and light bottom are distinguishable from the reverse. For each
target cell and eligible photo, evaluate every permitted crop and keep the
minimum weighted squared distance, initially `2 * delta_L^2 + delta_a^2 +
delta_b^2`, averaged over the 16 samples. Retain the winning crop. Build a
cells-by-photos cost matrix and use SciPy's linear assignment solver to
minimize total cost, using each photo at most once. A rectangular matrix leaves
surplus photos unused. Specify stable IDs and an explicit, deterministic
policy for crop and assignment ties, including the supported reproducibility
scope across solver versions. Tie handling must not change the primary optimum;
do not assume solver ties are identical across SciPy versions. Record the
chosen assignment and crops so a scored preview and render reuse them.

For blending, use a single documented operation in linear sRGB: move each
tile's pixels toward the corresponding target cell's average color by a user
selected strength between 0% and 50%. The descriptor simulation must match
that operation and clipping/rounding behavior within a tested tolerance.
Compute costs for the selected blend before assignment, not only after it.
This is a first version to calibrate, not a claim that matching the average
will preserve every detail or always improve perceived quality.

Use a score derived directly from the assignment objective, so the ranking
and its bound are mathematically consistent. Version 1:

```
rmse = sqrt(sum(selected cell-photo costs) / number_of_cells)
score = 100 * max(0, 1 - rmse / 30)
```

Here each cost is the mean weighted squared Lab difference above. The
normalizing constant 30 is an initial calibration choice, not a scientific
threshold. Show this as `Relative match score`, not percent accurate. It can
collapse poor matches to zero, so use the underlying error to order tied
scores and disclose that score differences across different grid/crop settings
are imperfect comparisons. The target and assignment used by a preview and
render must be identical to those scored. Do not use a separately weighted SSIM
formula with a bound derived from a different cost.

For a selected target, also calculate the relaxed error that lets each cell
independently pick its best photo, allowing repeats. This is a lower bound on
the one-to-one assignment error and an upper bound on the corresponding
score. Label the relaxed result diagnostic: the final mosaic still never
repeats a photo. To rank candidates, compare each candidate's exact mean
assignment error under the same settings, using deterministic target-ID tie
breaks. Optionally prune using each candidate's relaxed mean error: skip only
when its lower bound is strictly worse than the current fifth exact error.
Take special care with floating-point comparisons and ties. Test pruned
results against exhaustive exact ranking for identical settings, including
different feasible grid sizes. If limits prevent a full ranking, show that it
is incomplete rather than calling an approximation the exact top five.

This calculation can be expensive: there is a separate assignment problem per
candidate, and a dense cost matrix grows with cells times photos. Avoid large
intermediate tensors; calculate costs in chunks. Benchmark real time and peak
RSS before selecting supported pool sizes and concurrency. Report progress,
offer cancellation, and apply an explicit resource limit. No performance claim
is a release criterion without measurements on the target machine.

### Print rendering and publication

Render the approved assignment with the same crop and color settings used for
the preview. Resize source photographs to cover cells without distortion.
Account for each source's native resolution and warn about upscaling. Render
and encode in bounded strips using a maintained PNG encoder or another proven
approach; do not require a hand-written PNG codec. Plan for the decoded source,
resized tile, color transforms, native library allocations, and any staging
files, not just the output buffer. Measure process peak RSS, not only Python's
tracemalloc. The 400 MP limit is allowed only if resource checks pass; fail
with an actionable message otherwise.

Write and validate a temporary PNG, including sRGB and DPI metadata, before
publishing. Never overwrite an original source. Publish without replacing an
existing destination unless the user explicitly approved that replacement;
protect against races rather than relying on a check followed by an overwriting
rename. If replacement of the approved file cannot be done without risking a
different file created or changed in the meantime, refuse and request a new
destination or approval. Handle cross-volume destinations and disk-full errors.
Clean only files created by the job after success, failure, and cancellation;
never delete an existing destination as cleanup. Provide a download and/or an
explicitly chosen local destination. The local interface must not assume a
browser can directly select arbitrary server-side paths: document and test the
chosen download or local destination workflow, including collision behavior.

## Agent process and checkpoints

1. Start a fresh agent conversation for each task. Give it this plan and ask
   it to implement only the named task, run the task's checks, report changes,
   test counts, skips and limitations, then stop. Use the prompt below.
2. After each task, review the diff and run its focused checks. Ask a separate
   agent for a findings-first review against the task's acceptance criteria,
   including correctness, security where applicable, and missing tests. Have
   the implementer fix findings, then rerun the checks. The user controls
   commits and any branches; agents must not commit or create branches unless
   explicitly asked.
3. Update this plan when the user approves a design change or records a
   checkpoint. Never quietly redefine earlier contracts. Tasks are sequential:
   an agent begins only after the previous checkpoint is accepted. A task may
   extend interfaces introduced earlier, but must preserve prior accepted
   behavior and tests unless the user approves a change.
4. At the calibration checkpoint, try real photographs and decide whether
   previews and ranking match human judgment. If not, revise the metric and
   its mathematically valid ranking bound together before implementing the UI.
5. At final verification, distinguish automated checks from tests actually
   performed in a macOS browser and from untested platform combinations.

Suggested first task prompt:

> Read `docs/PLAN.md`. Implement only Task T0. Run its focused acceptance
> checks. Stop at the checkpoint and report changed files, commands, test
> counts, failures, skips, platform limitations, and any design decision
> requiring approval. Do not commit, create a branch, create agent
> customization, or start a later task.

For later tasks, replace `T0` with the approved task number, preserve all
previously accepted behavior, and follow any separately approved instructions.
Suggested independent review prompt:

> Review the current diff against Task T0 and `docs/PLAN.md`. Report defects,
> regressions, missing tests, and contract deviations first, with file and line
> references. Do not modify files.

Replace `T0` in the review prompt with the task under review. Approval of a
checkpoint, not merely a passing test, is required before starting the next
task. A review is separate from the implementer's self-check.

## Tasks

### T0: Foundation

Create the Python package, test layout, dependency manifests, `.gitignore`,
and a minimal README with supported Python version and setup. Select compatible
versions of Pillow, pillow-heif, NumPy, and SciPy. Use synthetic fixtures that
do not include personal photos. Do not add an `AGENTS.md` or other agent
customization without explicit user approval.

Checkpoint: dependency imports and a minimal test pass on the target platform;
report installed packages and any setup limitations. Verify the plan is still
the only product specification and no runtime functionality is claimed.

### T1: Image decoding and normalization

Implement image probing, format support, limits, orientation, color
normalization, transparency and per-file errors. Establish an image record
contract for following tasks. Investigate HEIC/HEIF decoder behavior before
settling metadata policy; surface unsupported cases instead of silently
producing incorrect color or orientation.

Checkpoint: test supported formats, all eight EXIF orientations, HEIF
container/orientation interactions, tagged wide-gamut and untagged images,
transparency, corrupt input, oversized images, and first-frame handling.
Include real HEIC fixtures with appropriate rights where programmatically
generated fixtures cannot exercise iPhone metadata. Record any unverified
HEIF variants as limitations.

### T2: Pool and private analysis cache

Implement image inventory, exact-duplicate identification and explicit user
choice, metadata, thumbnails, cache invalidation, resource limits, per-file
errors, and cleanup. Keep analysis independent of a browser interface.

Checkpoint: tests cover duplicate inclusion/exclusion, changed inputs, cache
invalidation, broken files, private storage permissions, limits, and cleanup.

### T3: Layout and descriptors

Implement target and tile crop geometry, automatic tile-shape selection,
grid choice, output size and limits, exact integer pixel partitions, and
linear-sRGB/Lab spatial descriptors. Define the shared layout and crop
contracts for later tasks. Add no UI or renderer.

Checkpoint: test known colors and transfer functions; both target
orientations; portrait, landscape and square sources; extreme and small
pools; both fit modes; target inclusion/exclusion; crop bounds; exact pixel
coverage and no gaps; output size limits; and deterministic choices. Include
an infeasible 2% grid, an aspect mismatch before pixel rounding, unequal cell
sizes from remainder pixels, and consistency of target and tile geometry with
the fixed output dimensions. Verify the mismatch is reported for approval.

### T4: Assignment, score, and preview data

Implement chunked cost calculation, candidate crops, optional blending,
one-to-one assignment, relaxed bound, the versioned score, and preview data.
Make decisions and numerical conventions explicit in code-level interfaces.

Checkpoint: reconstruct synthetic solid-color cases, prove each source is
used at most once, verify surplus photos and crop choice, compare cost and
bound with brute-force small cases, and test that blending and preview match
the documented simulation. Test reproducibility, memory bounds, and zero
and extreme inputs. Verify crop and assignment tie handling does not change the
primary minimum and document its reproducibility scope. A perfect synthetic
match scores 100.

### T5: Target ranking

Implement exact top-K ranking, optional valid pruning, progress and
cancellation. Make partial results clearly distinct from completed rankings.

Checkpoint: compare exact pruned and exhaustive results across randomized
small pools, tie cases, both target-inclusion settings, and varying candidate
grid sizes. Verify cancellation and report benchmark time and peak RSS for
several pool sizes on the actual test machine; document a proposed supported
limit and ask for approval if it changes the product scope.

### T6: Print renderer

Implement bounded-strip PNG encoding, pixel partitioning, source crops,
blending, sRGB and DPI metadata, resolution warnings, resource checks,
temporary output, collision-safe publication, and cancellation cleanup.
Add a maintained encoder dependency if needed and document why.

Checkpoint: decode generated PNGs and verify dimensions, color, orientation,
DPI within PNG metadata precision, and full coverage; compare rendered tiles
with preview within declared tolerances. Test existing-file races, disk-full
and cross-filesystem failure handling, approved replacement races, source-file
protection, and cancellation cleanup. If safe replacement is unavailable,
verify that the operation refuses rather than risking another file. Measure
peak process RSS on a meaningful large render and record the actual size and
machine. Do not claim the 400 MP limit was verified unless it was exercised.

### T7: End-to-end engine and calibration

Add a minimal CLI for importing a pool, scoring one target, ranking, generating
a preview, and rendering. Use explicit options and machine-readable output
where useful. Test a complete synthetic workflow and unchanged input files.
Then the user tries a representative real photo collection at a practical
print size and compares preview, ranking, crops, blending, and output.

Checkpoint: report automated tests, timing and memory measurements, and the
user's visual assessment. Adjust the metric only with approval; if it changes,
update score version, matching, pruning proof and tests together. Do not begin
the UI until this checkpoint is accepted.

### T8: Local app backend

Implement a loopback-only server with session token and Host/Origin checks,
private per-session storage, pool import, background analysis/ranking,
preview, render and publication endpoints. Serialize expensive jobs unless
the user approves a measured alternative. A separate worker process is
recommended for cancellation and resource isolation; use argument arrays,
never shell commands assembled from user input. Validate paths, upload sizes,
and settings; handle stale requests, session cleanup, and destination races.

Checkpoint: automated HTTP tests cover authentication and origin failures,
upload limits, import errors, stale or cancelled work, private files, path
handling, collision safety, subprocess failures, and cleanup. Document and
test the chosen browser download or local destination workflow without
assuming browser access to arbitrary server-side paths. Report which security
properties were tested and any platform limitations.

### T9: Local app interface

Implement the complete workflow: pool import and progress, per-file failures
and duplicates, target selection, individual score, exact top five and
progress, preview, include-target option, tile shape and crop warnings,
blending, paper/fit/DPI controls, actual dimensions and resource warnings,
download and/or destination selection, approval, render progress, cancel and
errors. Invalidate old scores and previews when any relevant inputs or settings
change, and ensure approval applies to the exact rendered job. Support desktop
and mobile layouts and keyboard access.

Checkpoint: automated workflow tests where practical; exercise selected
target, top-five, blending, settings changes, error and cancellation paths in
a real macOS browser. Record browser, viewport and any unverified behaviors.

### T10: Release preparation

Add a launcher and macOS shortcut if appropriate, plus README setup, dependency
and HEIC notes, launch steps, score interpretation, output limits, privacy,
resource guidance, and troubleshooting. Test from a clean checkout without
silently installing native dependencies or requesting admin privileges.

Checkpoint: run focused tests and the complete suite; report counts and skips.
Verify a fresh setup, launcher, real-photo ranking, preview, cancellation, and
PNG export on macOS, with a large-output test sized to available resources.
List any untested maximum-size or platform cases and stop for final review.

## Later possibilities

Near-duplicate suggestions, subject-aware crops, neighbor-diversity
optimization, mixed tile sizes, and richer comparison metrics are explicitly
out of scope until the baseline works and the user approves them. Mixed-size
tiles change the underlying optimization problem and must not be presented as
a small change to one-to-one assignment.