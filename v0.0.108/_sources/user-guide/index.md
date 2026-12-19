# User guide

```{toctree}
:hidden:

command-line
from-pypulseq
```

## Installation

```bash
pip install pypulseqpp
```

Supported Python versions: 3.10–3.14.

| Extra | Command | Adds |
| --- | --- | --- |
| `plot` | `pip install 'pypulseqpp[plot]'` | The interactive SeqEyes viewer, distributed separately under the GPL |
| `mkl` | `pip install 'pypulseqpp[mkl]'` | Intel MKL as the FFT backend of `mech_resonance_spectrum`, on x86-64 |
| `design` | `pip install 'pypulseqpp[design]'` | `blochsim`, for the Busse and PD refocusing trains, their effective TE and optimized fast-spin-echo refocusing trains |

## Platforms

| Platform | Wheels |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| Windows | AMD64 |

Each wheel includes the compiled C++ core. macOS support, CI and new wheels are
temporarily suspended; existing wheels remain available. Installation on other
platforms requires a source build, with a C++17 compiler, CMake and Python
development headers. These platforms are not tested as part of the release. For
development installation instructions, see
{doc}`../developer-guide/index`.

## Getting help

| Topic | Where |
| --- | --- |
| Reproducible defect, documentation error, narrow feature request | [Issue tracker](https://github.com/pulserver/pypulseqpp/issues): include the pypulseqpp, PyPulseq and Python versions, the operating system and the smallest script that reproduces the problem |
| Usage question, broad design idea | [GitHub Discussions](https://github.com/pulserver/pypulseqpp/discussions) |
| Vulnerability | [Private vulnerability reporting](https://github.com/pulserver/pypulseqpp/security/advisories/new), never a public issue; policy in [`SECURITY.md`](https://github.com/pulserver/pypulseqpp/blob/main/SECURITY.md) |
