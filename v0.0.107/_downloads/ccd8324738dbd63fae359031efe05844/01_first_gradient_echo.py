r"""
===========================
1. Your first gradient echo
===========================

The course progresses from a 2D Cartesian gradient echo to a 3D radial
MPRAGE. Each lesson develops part of a complete sequence from
:doc:`/sequences`, beginning with
:func:`~pypulseqpp.sequences.gre2D_sequence`.

Design the RF, gradient and ADC events of a repetition, assemble them
into blocks, acquire a line of k-space per repetition, and write the
resulting Pulseq file. pypulseqpp preserves PyPulseq's event conventions,
names and units.

**Learning objectives**

- Describe your scanner with a ``system`` object, and know which raster each
  event is aligned to.
- Design the slice-selective SLR excitation, the readout and the phase
  encoding from the protocol, each once and as short as the scanner allows.
- Play one repetition per k-space line in blocks, and check the timing.
- Read the sequence diagram and the k-space trajectory, and write the
  ``.seq`` file.

Next: :doc:`02_echo_and_repetition_time`, where you place the echo at the
echo time you ask for.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Repetition structure
# --------------------
#
# A Cartesian gradient-echo repetition consists of three encoding steps:
#
# 1. **Excitation.** Apply an RF pulse during a z gradient to select a slice.
# 2. **Spatial encoding.** The y phase encoder specifies the k-space line.
#    The x prephaser shifts the trajectory to the beginning of that line.
#    A slice rephaser compensates the slice-selection gradient moment.
# 3. **Acquisition.** The x readout gradient is applied with the ADC.
#    The gradient echo occurs at kx = 0, halfway through the acquisition window.
#
# Repeat this pattern with a different phase-encoding amplitude for each line.

# sphinx_gallery_start_ignore
import numpy as np
from figure_style import SERIES

import pypulseqpp as pp
from pypulseqpp import sequences

_system = pp.Opts(
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=200.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
_exc = sequences.SpatialSelectiveExcitation(_system, 12.0, 5e-3)
_ro = sequences.LineReadout2D(
    _system, _exc.rf, _exc.gz, _exc.gz_reph, fov=0.22, matrix=128, oversampling=2
)
_seq = pp.Sequence(_system)
_phase_gradients = [
    pp.scale_grad(_ro.gy_pre, step) for step in np.arange(-64, 64, 8) / 64
]
_wait = pp.make_delay(2e-3)
for _encode in _phase_gradients:
    _seq.add_block(_exc.rf, _exc.gz)
    _seq.add_block(_ro.gx_pre, _encode, _ro.gz_reph)
    _seq.add_block(_ro.gx, _ro.adc)
    _seq.add_block(_wait)
_seq.paper_plot(tr=1)
_axes = plt.gcf().axes
_edges = np.cumsum([0.0] + [_seq.block_durations[i] for i in (1, 2, 3)])
for _i, _label in enumerate(("excite", "encode", "read out")):
    for _ax in _axes:
        _ax.axvspan(_edges[_i], _edges[_i + 1], color=SERIES[_i], alpha=0.12, lw=0)
    _axes[0].annotate(
        _label,
        ((_edges[_i] + _edges[_i + 1]) / 2, 1.0),
        xycoords=("data", "axes fraction"),
        ha="center",
        va="bottom",
        color=SERIES[_i],
    )
plt.show()
# sphinx_gallery_end_ignore

# %%
# System limits
# -------------
#
# A :class:`~pypulseqpp.Opts` object specifies the gradient amplitude and
# slew-rate limits, RF and ADC dead times, and the timing rasters. All
# event factories use these parameters to design the sequence.
#
# The course uses an illustrative GE-style profile: 50 mT/m, 200 T/m/s,
# RF and ADC rasters of 2 µs and gradient and block rasters of 4 µs.
# Dead and ringdown times are left at zero for this example. Actual
# scanner limits and hardware timings must be supplied for a hardware
# assessment. The shipped GRE functions additionally cap gradient
# amplitude and slew rate at 80 mT/m and 200 T/m/s using
# :func:`~pypulseqpp.cap_system`.
import numpy as np

import pypulseqpp as pp

system = pp.Opts(
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=200.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
print(f"max gradient {system.max_grad / system.gamma * 1e3:.0f} mT/m")
print(f"max slew     {system.max_slew / system.gamma:.0f} T/m/s")

# %%
# Gradient amplitude is stored in Hz/m and slew rate in Hz/m/s. The time
# integral of a gradient in Hz/m is the k-space displacement in 1/m.
#
# The gradient, RF, ADC and block-duration rasters determine the permitted
# waveform and event timing. In particular, ADC dwell times must be integer
# multiples of the ADC raster and block durations of the block raster.
print(f"gradient raster {1e6 * system.grad_raster_time:g} us")
print(f"RF raster       {1e6 * system.rf_raster_time:g} us")
print(f"ADC raster      {1e6 * system.adc_raster_time:g} us")
print(f"block raster    {1e6 * system.block_duration_raster:g} us")

# %%
# The factories place every event they design on its raster. Times you choose
# yourself, such as a delay or a dwell time, have to be placed on the raster
# explicitly.
#
# Protocol
# --------
#
# A field of view of 220 mm, a 128 by 128 matrix, a 5 mm slice, a 12 degree
# flip angle and a TR of 20 ms. The field of view and the matrix fix k-space:
# lines are :math:`\Delta k = 1/\mathrm{FOV}` apart, and the encoding reaches
# :math:`\pm N\Delta k/2`.
FOV = 220e-3
MATRIX = 128
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 12.0
TR = 20e-3

# %%
# Excitation
# ----------
#
# :func:`~pypulseqpp.make_slr_pulse` uses the Shinnar-Le Roux algorithm
# to design a slice-selective RF pulse. The flip angle, duration (3 ms),
# time-bandwidth product (4) and slice thickness determine the RF waveform.
# With ``return_gz=True``, it also returns the slice-selection gradient and
# a slice rephaser that compensates the gradient moment accumulated after
# the RF centre.
#
# The RF delay accounts for the specified dead time, and
# ``use="excitation"`` identifies the RF event for k-space analysis and
# compatible interpreters.
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0

rf, gz, gz_reph = pp.make_slr_pulse(
    np.deg2rad(FLIP_ANGLE_DEG),
    duration=PULSE_DURATION,
    time_bw_product=TIME_BW_PRODUCT,
    slice_thickness=THICKNESS,
    delay=system.rf_dead_time,
    use="excitation",
    return_gz=True,
    system=system,
)

# %%
# The selection gradient is sized for the *nominal* bandwidth, the
# time-bandwidth product over the duration. The slice the pulse selects is
# its *measured* bandwidth, :func:`~pypulseqpp.calc_rf_bandwidth`, over the
# selection amplitude, and the two differ:
nominal = abs(gz.amplitude) * THICKNESS
measured = pp.calc_rf_bandwidth(rf)
print(f"nominal bandwidth {nominal:.0f} Hz, measured {measured:.0f} Hz")
print(f"selected slice {1e3 * measured / abs(gz.amplitude):.2f} mm")

# %%
# Redesign with the nominal slice-thickness parameter scaled by the ratio of
# nominal to measured RF bandwidth. This adjusts the selection gradient to
# obtain the prescribed 5 mm thickness:
rf, gz, gz_reph = pp.make_slr_pulse(
    np.deg2rad(FLIP_ANGLE_DEG),
    duration=PULSE_DURATION,
    time_bw_product=TIME_BW_PRODUCT,
    slice_thickness=THICKNESS * nominal / measured,
    delay=system.rf_dead_time,
    use="excitation",
    return_gz=True,
    system=system,
)
print(f"selected slice {1e3 * pp.calc_rf_bandwidth(rf) / abs(gz.amplitude):.2f} mm")

# %%
# Readout
# -------
#
# The readout gradient has constant amplitude during ADC sampling. Its
# plateau area specifies the sampled k-space extent; its duration
# specifies the acquisition time. The receiver bandwidth is the reciprocal
# of the ADC dwell time.
#
# Twofold readout oversampling doubles the sampled FOV in the readout
# direction, reducing aliasing from outside the nominal image FOV.
# There are 256 samples separated by :math:`\Delta k_x = 1/(2\,\mathrm{FOV})`.
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3  # Hz, the sampling rate you ask for

delta_kx = 1 / (OVERSAMPLING * FOV)
n_samples = OVERSAMPLING * MATRIX
readout_area = n_samples * delta_kx

# %%
# Both the ADC dwell and the gradient flat time must be on their respective
# rasters. Deliberately request a dwell of 3 µs, which does not satisfy the
# 2 µs ADC raster even though the total duration is on the gradient raster.
# The timing check identifies the invalid dwell:
gx = pp.make_trapezoid(
    "x", flat_area=readout_area, flat_time=n_samples * 3e-6, system=system
)
adc = pp.make_adc(n_samples, dwell=3e-6, delay=gx.rise_time, system=system)

seq = pp.Sequence(system)
seq.add_block(gx, adc)
ok, errors = seq.check_timing()
print(f"timing ok: {ok}")
if ok:
    raise AssertionError("Sequence invariant failed: not ok")
for error in errors:
    print(f"  block {error.block}, {error.event}.{error.field}: {error.error_type}")

# %%
# :meth:`~pypulseqpp.Sequence.check_timing` walks every block and reports each
# event that is off its raster or too close to a dead time.
#
# :func:`~pypulseqpp.calc_adc_timing` returns the shortest dwell at or above
# the one you ask for for which both rasters hold, and the flat time it sets.
# ``min_readout_duration`` keeps the readout gradient at or below 80 % of the
# limit, which leaves room for the gradients played on the other axes. The ADC
# starts after the gradient's ramp (``delay=gx.rise_time``), so every sample
# is taken on the flat top.
dwell, readout_time = pp.calc_adc_timing(
    n_samples,
    1 / READOUT_BANDWIDTH,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
    min_readout_duration=readout_area / (0.8 * system.max_grad),
)
gx = pp.make_trapezoid(
    "x", flat_area=readout_area, flat_time=readout_time, system=system
)
adc = pp.make_adc(n_samples, dwell=dwell, delay=gx.rise_time, system=system)

print(
    f"dwell {1e6 * dwell:.0f} us, sampling rate {1e-3 / dwell:.0f} kHz, "
    f"readout {1e3 * readout_time:.2f} ms"
)

# %%
# With this system, the requested 250 kHz receiver bandwidth corresponds
# to a 4 µs dwell and 1.024 ms acquisition duration. Both are on the
# specified rasters. A different raster or gradient limit could require
# a longer acquisition.
#
# The readout prephaser subtracts half the area of the plateau and
# the area of the rising ramp. As a result, kx = 0 occurs at the
# midpoint of the acquisition window, between the two middle ADC
# samples for an even sample count. Use :func:`~pypulseqpp.make_trapezoid`
# to design the gradient for this area.
gx_pre = pp.make_trapezoid(
    "x",
    area=-n_samples // 2 * delta_kx - 0.5 * gx.rise_time * gx.amplitude,
    system=system,
)

# %%
# Phase encoding
# --------------
#
# Each repetition acquires a different line, :math:`k_y = m\,\Delta k` with
# :math:`m` from :math:`-N/2` to :math:`N/2 - 1`. You design one
# phase-encoding gradient, the largest, and in the loop you only scale it with
# :func:`~pypulseqpp.scale_grad`. :func:`~pypulseqpp.make_phase_encoding`
# designs it from the resolution, the shortest trapezoid of area
# :math:`1/(2\,\mathrm{FOV}/N)`.
gy_pre = pp.make_phase_encoding("y", FOV / MATRIX, system=system)
phase_steps = (np.arange(MATRIX) - MATRIX // 2) / (MATRIX / 2)

# %%
# Design waveforms and timing once before the acquisition loop.
# Phase encoding requires a set of scaled copies of one gradient
# shape, not independent waveform designs. Reuse these events in the
# blocks of the sequence; Pulseq stores shared event and shape definitions.
#
# Scan loop
# ---------
#
# One repetition is four blocks. A block holds at most one event per channel
# (RF, ADC and each gradient axis), with each event offset by its own delay.
# The block duration accommodates all events and is aligned to the block raster.
# Blocks execute in sequence.
#
# 1. the pulse and the slice-selection gradient;
# 2. the simultaneous x prephaser, y phase encoder and z slice rephaser;
# 3. the readout gradient and the ADC;
# 4. a delay that fills the rest of the TR.
#
# Calculate the remaining TR and quantize it onto the block-duration raster
# with :func:`~pypulseqpp.round_to_raster`. Construct the delay event once
# with :func:`~pypulseqpp.make_delay`.
played = sum(
    pp.ceil_to_raster(pp.calc_duration(*events), system.block_duration_raster)
    for events in ((rf, gz), (gx_pre, gy_pre, gz_reph), (gx, adc))
)
wait_tr = pp.make_delay(pp.round_to_raster(TR - played, system.block_duration_raster))

seq = pp.Sequence(system)
phase_gradients = [pp.scale_grad(gy_pre, step) for step in phase_steps]
for encode in phase_gradients:
    seq.add_block(rf, gz)
    seq.add_block(gx_pre, encode, gz_reph)
    seq.add_block(gx, adc)
    seq.add_block(wait_tr)

ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
np.testing.assert_allclose(
    seq.duration()[0], MATRIX * TR, atol=system.block_duration_raster
)
print(f"timing ok: {ok}, {seq.num_blocks} blocks, scan time {seq.duration()[0]:.2f} s")

# %%
# Sequence diagram
# ----------------
#
# :meth:`~pypulseqpp.Sequence.paper_plot` draws one repetition, one row per
# channel. The solid trace is the repetition you pick (here the first); the
# shaded traces are all the others, so you can see what changes from one TR
# to the next: only the phase-encoding amplitude.
seq.paper_plot(tr=1)

# %%
# k-space trajectory
# ------------------
#
# :func:`pypulseqpp.plot.plot_kspace` integrates the gradients from each
# excitation and marks where the ADC samples. Each repetition jumps to its
# line during the prewinder and sweeps it left to right during the readout:
# 128 lines on a Cartesian grid; oversampling halves their along-readout
# sample spacing without doubling the nominal k-space extent.
pp.plot.plot_kspace(seq, plane="xy")

# %%
# Pulseq file
# -----------
#
# Set the sequence definitions used by compatible interpreters and
# reconstruction software before writing the Pulseq file. Lesson 4 describes
# acquisition metadata in detail.
from pathlib import Path
from tempfile import mkdtemp

seq.set_definition("Name", "gre_2d")
seq.set_definition("FOV", [FOV, FOV, THICKNESS])
path = Path(mkdtemp()) / "gre_2d.seq"
seq.write(str(path))
print("\n".join(path.read_text().splitlines()[:8]))

# %%
# A compatible Pulseq interpreter can execute the file subject to its hardware
# and format limits. The representation (blocks, events, shared shape
# libraries and timing rasters) is explained
# in :doc:`/explanations/pulseq-file`.
#
# Shipped sequence
# ----------------
#
# The shipped gradient echo builds the same events through two sequence
# modules, which lesson 9 introduces:
# :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` holds the two
# SLR designs above, and :class:`~pypulseqpp.sequences.LineReadout2D` the
# readout, the prewinder and the phase encoding. Built with the same
# protocol, they hold the same events:
from pypulseqpp import sequences

excitation = sequences.SpatialSelectiveExcitation(
    system,
    FLIP_ANGLE_DEG,
    THICKNESS,
    duration_s=PULSE_DURATION,
    time_bw_product=TIME_BW_PRODUCT,
)
readout = sequences.LineReadout2D(
    system,
    excitation.rf,
    excitation.gz,
    excitation.gz_reph,
    fov=FOV,
    matrix=MATRIX,
    oversampling=OVERSAMPLING,
    readout_bandwidth_hz=READOUT_BANDWIDTH,
)
print("pulse     ", np.allclose(rf.signal, excitation.rf.signal))
for name, yours, shipped in (
    ("selection", gz, excitation.gz),
    ("rephaser", gz_reph, excitation.gz_reph),
    ("readout", gx, readout.gx),
    ("prewinder", gx_pre, readout.gx_pre),
    ("encoding", gy_pre, readout.gy_pre),
):
    print(f"{name:10s} {np.isclose(yours.area, shipped.area)}")
print(
    "adc       ",
    (adc.num_samples, adc.dwell) == (readout.adc.num_samples, readout.adc.dwell),
)

# %%
# The modules also start the prewinder late, so it ends where the readout
# begins, and place the echo at the echo time you ask for: that is lesson 2.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Write a pypulseqpp 2D Cartesian gradient echo with the example system
#    (50 mT/m, 200 T/m/s; RF/gradient/ADC/block rasters 2/4/2/4 us). Protocol: 220 mm FOV, 128x128 matrix, one 5 mm
#    slice, 12 degree SLR excitation (3 ms, time-bandwidth product 4),
#    designed twice so the measured bandwidth selects 5 mm; readout
#    oversampled 2x at a requested 250 kHz through calc_adc_timing, readout
#    gradient at most 80 % of the limit; shortest prewinder including the
#    half ramp, make_phase_encoding for y; TR 20 ms. Design every event,
#    the TR delay included, before the loop, scale the phase encoding in
#    the loop, check the timing, and write gre_2d.seq with the Name and FOV
#    definitions.
