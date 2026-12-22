# Developer guide

This guide describes development and contribution procedures. Internal algorithms
and data representations are specified in the {doc}`../technical-reference/index`.

```{toctree}
:hidden:

documentation
terminology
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

## Repository structure

**src/cpp/pulseq/**
: Python-independent C++17 storage, codecs, I/O and analysis. Implement per-block loops here.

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
: Complete sequence functions, installed as `pypulseqpp.sequences.<name>`. Do not import them via the repository's `examples` directory.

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

- Follow PEP 8. Name the quantity and specify its unit in the docstring (SI unless stated otherwise).
- Event and sequence vocabulary follows PyPulseq and the Pulseq specification.
- Terminology, units and frames: the project conventions in {doc}`terminology`.

## Testing

```bash
pytest -q
pytest -q -m slow
```

- Tests are plain functions and fixtures, never `unittest.TestCase`; a test name states the invariant it protects.
- For file-format changes, preserve byte-for-byte agreement with the reference implementation, with and without deduplication, and test text and binary round trips.
- The `slow` marker selects the tests excluded from the default run.

## Docstrings

Use NumPy-style docstrings with Parameters, Returns and a short Examples section. Specify the unit of every physical quantity. Doctests run under `pytest tests/test_docstrings.py`. The writing rules are in {doc}`documentation`.

## Building the Documentation

```bash
bash scripts/build_docs.sh
```

Warnings are errors. Check how the additions render before requesting a review. A build without executing the gallery:

```bash
python -m sphinx -b html -n -D plot_gallery=0 docs docs/_build
```

## Adding gallery examples

Gallery examples are Python scripts in `gallery/`. The module docstring provides the page title and introduction, and `# %%` introduces a text cell. The documentation build executes every gallery script; fix any execution failures before merging. Generate data in the script instead of committing it. A new sequence in `examples/sequence/` needs a row in `docs/sequence_reference.py` and a gallery script named after it.

## Compiled extension

`pypulseqpp._ext` is compiled at installation and is not rebuilt when the repository changes branches. After switching to a branch that touches `src/cpp/`, reinstall:

```bash
pip install -e '.[dev,design]'
```

## Pull requests

1. Fork `pulserver/pypulseqpp` and clone the fork with submodules.
2. Add `https://github.com/pulserver/pypulseqpp.git` as the `upstream` remote.
3. Branch from `main`.
4. Implement the change with its tests; run `bash scripts/format_and_lint.sh`, `pytest -q` and the documentation build.
5. Commit and push to the fork.
6. Open a pull request against `main`. Describe the changes, their purpose, the validation commands and results, and any documentation impact.

CI runs the Tests workflow (Linux, Windows and a sanitizer build) and the Style workflow. A maintainer starts the documentation build on a pull request with the comment `/build-docs`. All project spaces follow the [code of conduct](https://github.com/pulserver/pypulseqpp/blob/main/CODE_OF_CONDUCT.md).

## Release strategy

The version is derived from the git tag by `setuptools_scm`. A tag starts the Release workflow, which builds the wheels and the sdist, publishes to PyPI and attaches the manual to the release. The macOS wheels are built and published in jobs of their own that nothing else waits for, so a release never waits on a macOS runner.

## Compatibility

- Python 3.10 to 3.14, tested on Linux and Windows. The macOS wheels are checked by an import test when they are built.
- PyPulseq 1.5.0.post2: signatures and event conventions are preserved.
- Pulseq files: written as 1.5.1 by default, with a 1.4.1 writer.
