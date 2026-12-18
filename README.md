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

**pypulseqpp is a Python library for designing and checking MRI pulse sequences in the Pulseq format.** Its C++ core implements sequence storage, I/O and analysis through a [PyPulseq](https://pypulseq.readthedocs.io/)-compatible Python API.

Scripts using supported PyPulseq functions and methods can use `import pypulseqpp as pp` in place of `import pypulseq as pp`.

- **Documentation:** <https://pulserver.github.io/pypulseqpp/stable/>
- **Source code:** <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/github-mark.svg" alt="" width="16" height="16"> [pulserver/pypulseqpp](https://github.com/pulserver/pypulseqpp)
- **Bug reports:** <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/github-mark.svg" alt="" width="16" height="16"> [pulserver/pypulseqpp#issues](https://github.com/pulserver/pypulseqpp/issues)
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/pypulseqpp/stable/generated/gallery/01-course/01_first_gradient_echo.html)

## Main features

- **PyPulseq-compatible API.** Supported event factories, `Opts` and
  `Sequence` methods preserve [PyPulseq](https://pypulseq.readthedocs.io/)
  names, arguments and units. See the [compatibility guide](https://pulserver.github.io/pypulseqpp/stable/user-guide/from-pypulseq.html)
  for limitations.
- **Pulseq files.** Text and binary, Pulseq 1.5.1 and 1.4.1.
- **Checks.** Timing, gradient amplitude and slew rate, peripheral nerve
  stimulation, mechanical resonances, acoustic noise and SAR. A passing check
  is an estimate and does not establish scanner or patient safety.
- **Sequence functions and modules.** Shipped gradient-echo, spin-echo, 3D FSE,
  MPRAGE, bSSFP and EPI sequences with Cartesian, radial, spiral and
  stack-of-stars readouts, built from reusable excitations, preparations and
  readouts.
- **Companion packages.** [blochsim](https://pulserver.github.io/blochsim/latest/)
  simulates MR signals, and [pulserver](https://pulserver.github.io/pulserver/stable/)
  coordinates sequence execution and reconstruction on supported scanner systems.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pypulseqpp/main/docs/_static/architecture.svg" alt="pypulseqpp architecture" width="900">
</picture></p>

## How it works

1. Specify hardware limits and rasters in `pp.Opts`.
2. Design RF, gradient and ADC events with those system parameters.
3. Assemble events into blocks in a `pp.Sequence`, reusing event definitions
   across repetitions.
4. Check sequence timing and evaluate the applicable physical models before
   exporting the sequence as a `.seq` file. The physical checks require
   appropriate scanner and model parameters.

## Installation

```bash
pip install pypulseqpp
```

Requires Python 3.10 to 3.14; wheels for Linux x86-64 and Windows AMD64. macOS support and wheel builds are temporarily suspended; existing releases are unchanged.

## Usage

This 2D Cartesian RF-spoiled gradient echo acquires a 64 by 64 matrix over a
256 mm field of view with TR = 20 ms. The illustrative GE-style system
specifies explicit RF, gradient, ADC and block-duration rasters; RF and ADC
dead times and RF ringdown time are left at zero. The waveform designs and
phase-encoding gradients are prepared before the acquisition loop. Each
repetition rewinds the phase encoding, leaves a fixed readout-axis spoiling
moment corresponding to four phase cycles across one pixel, and applies a
common RF and ADC phase offset according to a 117° RF spoiling schedule.
Dummy repetitions are calculated for the ideally spoiled signal at a reference
T1 of 1 s and nominal B1.

```python
import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

system = pp.Opts(
    max_grad=50,
    grad_unit="mT/m",
    max_slew=200,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
fov, n, thickness = 256e-3, 64, 5e-3
flip_deg, tr = 15, 20e-3

rf, gz, gz_reph = pp.make_sinc_pulse(
    flip_angle=np.deg2rad(flip_deg),
    duration=2e-3,
    slice_thickness=thickness,
    time_bw_product=4,
    system=system,
    return_gz=True,
    use="excitation",
)
gx = pp.make_trapezoid("x", flat_area=n / fov, flat_time=3.2e-3, system=system)
adc = pp.make_adc(n, duration=gx.flat_time, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
gy_pre = pp.make_phase_encoding("y", fov / n, system=system)
gy_rew = pp.scale_grad(gy_pre, -1.0)
gx_spoil = pp.make_trapezoid("x", area=-gx.area / 2 + 4 * n / fov, system=system)

blocks = ((rf, gz), (gx_pre, gy_pre, gz_reph), (gx, adc), (gx_spoil, gy_rew))
raster = system.block_duration_raster
played = sum(pp.ceil_to_raster(pp.calc_duration(*b), raster) for b in blocks)
wait = pp.make_delay(pp.round_to_raster(tr - played, raster))

encodes = [
    (pp.scale_grad(gy_pre, step), pp.scale_grad(gy_rew, step))
    for step in (np.arange(n) - n // 2) / (n / 2)
]
n_dummy = sequences.steady_state_dummies(tr, flip_deg, t1_s=1.0, b1=1.0)
lines = [n // 2] * n_dummy + list(range(n))
phases = pp.make_rf_spoiling_schedule(len(lines), increment=np.deg2rad(117))

seq = pp.Sequence(system)
for i, (line, phase) in enumerate(zip(lines, phases, strict=True)):
    rf.phase_offset = adc.phase_offset = phase
    encode, rewind = encodes[line]
    seq.add_block(rf, gz)
    seq.add_block(gx_pre, encode, gz_reph)
    if i < n_dummy:
        seq.add_block(gx)
    else:
        seq.add_block(gx, adc)
    seq.add_block(gx_spoil, rewind)
    seq.add_block(wait)

ok, errors = seq.check_timing()
if not ok:
    raise RuntimeError(errors)
seq.set_definition("FOV", [fov, fov, thickness])
seq.write("gre.seq")
```

This is a sequence-design example, not a scanner prescription. Acquisition
labels and hardware-specific settings are omitted. The Course develops these
steps in detail, including echo-time control and acquisition metadata.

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
