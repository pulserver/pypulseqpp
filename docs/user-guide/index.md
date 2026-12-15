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

Python 3.10 to 3.14.

| Extra | Command | Adds |
| --- | --- | --- |
| `plot` | `pip install 'pypulseqpp[plot]'` | The interactive SeqEyes viewer, distributed separately under the GPL |
| `mkl` | `pip install 'pypulseqpp[mkl]'` | Intel MKL as the FFT backend of `mech_resonance_spectrum`, on x86-64 |
| `design` | `pip install 'pypulseqpp[design]'` | `blochsim`, for the Busse and PD refocusing trains, their effective TE and the optimized trains of the fast spin echo |

## Platforms

| Platform | Wheels |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| macOS | arm64 and x86-64 |
| Windows | AMD64 |

Each wheel carries the compiled C++ core. The macOS wheels can be added to a
release after the Linux and Windows wheels are published. Other platforms build
from source, which needs a C++17 compiler, CMake and the Python development
headers; those builds are not release-tested. Development setup:
{doc}`../developer-guide/installation`.

## Getting help

| Topic | Where |
| --- | --- |
| Reproducible defect, documentation error, narrow feature request | [Issue tracker](https://github.com/pulserver/pypulseqpp/issues): include the pypulseqpp, PyPulseq and Python versions, the operating system and the smallest script that reproduces the problem |
| Usage question, broad design idea | [GitHub Discussions](https://github.com/pulserver/pypulseqpp/discussions) |
| Vulnerability | [Private vulnerability reporting](https://github.com/pulserver/pypulseqpp/security/advisories/new), never a public issue; policy in [`SECURITY.md`](https://github.com/pulserver/pypulseqpp/blob/main/SECURITY.md) |
