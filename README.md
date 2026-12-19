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
