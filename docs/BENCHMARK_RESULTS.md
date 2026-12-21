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
