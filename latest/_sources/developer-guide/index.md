# Developer guide

```{toctree}
:hidden:

documentation
terminology
internals/index
```

## Development install

```bash
git clone --recursive https://github.com/pulserver/pypulseqpp.git
cd pypulseqpp
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,design]' -r tests/requirements.txt
pre-commit install
```

The native extension needs a C++17 compiler and CMake. The submodules
`external/MRArbGrad` and `viewer/seqeyes` are part of the build.

## Repo structure

**src/cpp/pulseq/**
: Python-independent C++17 storage, codecs, I/O and analysis. Per-block loops live here.

**src/cpp/bindings/**
: CPython and pybind11 bindings for `pypulseqpp._ext`. No sequence logic.

**src/pypulseqpp/**
: Python facade, event conversion, sequence operations, design and checks. Sampling, ordering, angle and schedule helpers are private modules re-exported by name.

**src/pypulseqpp/sequences/**
: Reusable excitation, preparation and readout modules and the sequence-function helpers.

**src/pypulseqpp/cli/**
: Signature-driven command-line parsing and sequence writing.

**src/pypulseqpp/plot/**
: Figures: SeqEyes view, publication diagram, k-space and RF profiles.

**examples/sequence/**
: Complete sequence functions, installed as `pypulseqpp.sequences.<name>`. Nothing is imported from this directory.

**gallery/**
: sphinx-gallery scripts, executed when the documentation is built.

**tests/**
: pytest suite; its layout follows `src/pypulseqpp`.

**docs/**
: Sphinx sources: user guide, developer guide, explanations, examples landing pages, API pages.

**external/**, **viewer/**
: Vendored gradient solver and the separately distributed viewer. Not edited as part of core maintenance.

## Linting

We use Ruff for formatting and linting.

```bash
bash scripts/format_and_lint.sh          # rewrites in place
bash scripts/format_and_lint.sh --check  # verifies only
pre-commit run --all-files
```

Run the hooks before requesting a review. A bypass with `--no-verify` does not bypass CI.

## Naming convention

- PEP 8; names state the quantity, with the unit in the docstring (SI unless stated).
- Event and sequence vocabulary follows PyPulseq and the Pulseq specification.
- Terminology, units and frames: the project conventions in {doc}`terminology`.

## Testing

```bash
pytest -q
pytest -q -m slow
```

- Tests are plain functions and fixtures, never `unittest.TestCase`; a test name states the invariant it protects.
- Format changes keep reference byte parity with deduplication on and off, and text and binary round trips.
- The `slow` marker selects the tests excluded from the default run.

## Docstrings

NumPy style: Parameters, Returns and a short Examples section, with the unit of every physical quantity. Doctests run under `pytest tests/test_docstrings.py`. The writing rules are in {doc}`documentation`.

## Building the Documentation

```bash
bash scripts/build_docs.sh
```

Warnings are errors. Check how the additions render before requesting a review. A build without executing the gallery:

```bash
python -m sphinx -b html -n -D plot_gallery=0 docs docs/_build
```

## Adding new Examples

Gallery scripts are `.py` files in `gallery/`, with `# %%` text cells and the module docstring as the page title and opening. Every script runs at build time, so a script that does not run cannot be merged. Data are generated in the script, not committed. A new sequence in `examples/sequence/` needs a row in `docs/sequence_reference.py` and a gallery script named after it.

## Compiled extension

`pypulseqpp._ext` is compiled at install and does not follow a branch. After switching to a branch that touches `src/cpp/`, reinstall:

```bash
pip install -e '.[dev,design]'
```

## Pull requests

1. Fork `pulserver/pypulseqpp` and clone the fork with submodules.
2. Add `https://github.com/pulserver/pypulseqpp.git` as the `upstream` remote.
3. Branch from `main`.
4. Implement the change with its tests; run `bash scripts/format_and_lint.sh`, `pytest -q` and the documentation build.
5. Commit and push to the fork.
6. Open a pull request against `main`: what changed, why, the commands run with their results, and the documentation impact.

CI runs the Tests workflow (Linux, macOS, Windows and a sanitizer build) and the Style workflow. A maintainer starts the documentation build on a pull request with the comment `/build-docs`. All project spaces follow the [code of conduct](https://github.com/pulserver/pypulseqpp/blob/main/CODE_OF_CONDUCT.md).

## Release strategy

The version is derived from the git tag by `setuptools_scm`. A tag starts the Release workflow, which builds the wheels and the sdist, publishes to PyPI and attaches the manual to the release.

## Compatibility

- Python 3.10 to 3.14, tested on Linux, macOS and Windows.
- PyPulseq 1.5.0.post2: signatures and event conventions are preserved.
- Pulseq files: written as 1.5.1 by default, with a 1.4.1 writer.
