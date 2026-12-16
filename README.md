[![Tests](https://github.com/pulserver/pypulseqpp/actions/workflows/test-ci.yml/badge.svg)](https://github.com/pulserver/pypulseqpp/actions/workflows/test-ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pypulseqpp.svg)](https://pypi.org/project/pypulseqpp/)
[![Python](https://img.shields.io/pypi/pyversions/pypulseqpp.svg)](https://pypi.org/project/pypulseqpp/)
[![Docs: stable](https://img.shields.io/badge/docs-stable-2b76ad)](https://pulserver.github.io/pypulseqpp/stable/)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffbd28.svg)](https://github.com/pulserver/pypulseqpp/blob/main/LICENSE)

<!-- docs-start -->

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/pypulseqpp-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/pypulseqpp-logo.svg" alt="pypulseqpp" width="620">
</picture></p>

**pypulseqpp is a Python library for designing, checking and writing MR pulse sequences as** [**PyPulseq**](https://pypulseq.readthedocs.io/) **scripts, with a C++ core.**

A PyPulseq script runs after replacing `import pypulseq as pp` with `import pypulseqpp as pp`.

- **Documentation:** <https://pulserver.github.io/pypulseqpp/stable/>
- **Source code:** <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/github-mark.svg" alt="" width="16" height="16"> [pulserver/pypulseqpp](https://github.com/pulserver/pypulseqpp)
- **Bug reports:** <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/github-mark.svg" alt="" width="16" height="16"> [pulserver/pypulseqpp#issues](https://github.com/pulserver/pypulseqpp/issues)
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/pypulseqpp/stable/generated/gallery/01-course/01_first_gradient_echo.html)

## Main features

- **Drop-in for PyPulseq.** The event factories, `Opts` and the `Sequence`
  methods keep the names, arguments and units of
  [PyPulseq](https://pypulseq.readthedocs.io/).
- **Pulseq files.** Text and binary, Pulseq 1.5.1 and 1.4.1.
- **Checks.** Timing, gradient amplitude and slew rate, peripheral nerve
  stimulation, mechanical resonances, acoustic noise and SAR. A passing check
  is an estimate and does not establish scanner or patient safety.
- **Sequence functions and modules.** Shipped gradient-echo, spin-echo, 3D FSE,
  MPRAGE, bSSFP and EPI sequences with Cartesian, radial, spiral and
  stack-of-stars readouts, built from reusable excitations, preparations and
  readouts.
- **Companion packages.** [blochsim](https://pulserver.github.io/blochsim/latest/)
  simulates the sequences, and [pulserver](https://pulserver.github.io/pulserver/stable/)
  plays them on clinical scanners.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/architecture.svg" alt="pypulseqpp architecture" width="900">
</picture></p>

## How it works

1. The script describes the scanner limits and rasters in `pp.Opts`.
2. The pypulseqpp factories design the events, each solved against those limits.
3. The script adds the events to a `pp.Sequence` block by block.
4. pypulseqpp checks timing and the safety models, then writes the `.seq` file.

## Installation

```bash
pip install pypulseqpp
```

Requires Python 3.10 to 3.14; wheels for Linux x86-64, macOS and Windows AMD64.

## Usage

```python
import numpy as np

import pypulseqpp as pp

system = pp.Opts(max_grad=32, grad_unit="mT/m", max_slew=130, slew_unit="T/m/s")
fov, n = 256e-3, 64

rf, gz, gz_reph = pp.make_sinc_pulse(
    flip_angle=np.deg2rad(15),
    duration=2e-3,
    slice_thickness=5e-3,
    time_bw_product=4,
    system=system,
    return_gz=True,
)
gx = pp.make_trapezoid("x", flat_area=n / fov, flat_time=3.2e-3, system=system)
adc = pp.make_adc(n, duration=gx.flat_time, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, duration=1e-3, system=system)

seq = pp.Sequence(system)
for line in range(n):
    gy_pre = pp.make_trapezoid(
        "y", area=(line - n / 2) / fov, duration=1e-3, system=system
    )
    seq.add_block(rf, gz)
    seq.add_block(gx_pre, gy_pre, gz_reph)
    seq.add_block(gx, adc)
    seq.add_block(pp.make_delay(10e-3))

ok, errors = seq.check_timing()
seq.write("gre.seq")
```

## Documentation

- [User guide](https://pulserver.github.io/pypulseqpp/stable/user-guide/index.html): installation, platforms, PyPulseq compatibility.
- [Explanations](https://pulserver.github.io/pypulseqpp/stable/explanations/index.html): background and concepts.
- [Course](https://pulserver.github.io/pypulseqpp/stable/examples/course.html): ten lessons from a gradient echo to a custom sequence module.
- [API reference](https://pulserver.github.io/pypulseqpp/stable/api/index.html)
- [Developer guide](https://pulserver.github.io/pypulseqpp/stable/developer-guide/index.html)

## Citation

pypulseqpp has no publication of its own; cite Pulseq and PyPulseq:

```bibtex
@article{layton2017pulseq,
  title   = {Pulseq: a rapid and hardware-independent pulse sequence prototyping framework},
  author  = {Layton, Kelvin J and Kroboth, Stefan and Jia, Feng and Littin, Sebastian
             and Yu, Huijun and Leupold, Jochen and Nielsen, Jon-Fredrik
             and St{\"o}cker, Tony and Zaitsev, Maxim},
  journal = {Magnetic Resonance in Medicine},
  volume  = {77},
  number  = {4},
  pages   = {1544--1552},
  year    = {2017},
  doi     = {10.1002/mrm.26235}
}

@article{ravi2019pypulseq,
  title   = {PyPulseq: A Python Package for MRI Pulse Sequence Design},
  author  = {Ravi, Keerthi Sravan and Geethanath, Sairam and Vaughan, John Thomas},
  journal = {Journal of Open Source Software},
  volume  = {4},
  number  = {42},
  pages   = {1725},
  year    = {2019},
  doi     = {10.21105/joss.01725}
}
```

## Contributing

Contributions follow the [developer guide](https://pulserver.github.io/pypulseqpp/stable/developer-guide/index.html).

## License

MIT, except bundled or vendored third-party components, which keep their own
licences. See [License and third-party notices](https://pulserver.github.io/pypulseqpp/stable/misc/license.html).
