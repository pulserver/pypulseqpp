r"""
===========================
1. Your first gradient echo
===========================

This course takes you from a 2D Cartesian gradient echo to a 3D radial
MPRAGE, one step per lesson, and each step is a part of a sequence shipped in
:doc:`/sequences`. This lesson starts with the gradient echo of
:func:`~pypulseqpp.sequences.gre2D_sequence`.

It covers the Pulseq basics: you describe your scanner, design the events of
one repetition (the excitation, the readout, the phase encoding) once, play
them in blocks, one k-space line per repetition, and write the file the
scanner plays. pypulseqpp keeps PyPulseq's names, arguments and units.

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
# Each repetition (each TR) of the sequence consists of three steps:
#
# 1. **Excite one slice.** An RF pulse is played together with a gradient
#    along z, so only the spins in the slice are on resonance.
# 2. **Encode.** A phase-encoding gradient along y moves k-space to the line
#    this repetition acquires, and a prewinder along x moves it to the start
#    of that line.
# 3. **Read out.** A gradient along x sweeps the line while the ADC samples
#    it. The echo forms in the middle of the readout, where the readout
#    gradient has undone the prewinder.
#
# The scan repeats this once per line, changing only the phase-encoding
# amplitude. By the end of the lesson your sequence draws this diagram:

# sphinx_gallery_start_ignore
import numpy as np
from figure_style import SERIES

import pypulseqpp as pp
from pypulseqpp import sequences

_system = pp.cap_system(pp.Opts(), max_grad=80.0, max_slew=200.0)
_exc = sequences.SpatialSelectiveExcitation(_system, 12.0, 5e-3)
_ro = sequences.LineReadout2D(
    _system, _exc.rf, _exc.gz, _exc.gz_reph, fov=0.22, matrix=128, oversampling=2
)
_seq = pp.Sequence(_system)
for _step in np.arange(-64, 64, 8) / 64:
    _seq.add_block(_exc.rf, _exc.gz)
    _seq.add_block(_ro.gx_pre, pp.scale_grad(_ro.gy_pre, _step), _ro.gz_reph)
    _seq.add_block(_ro.gx, _ro.adc)
    _seq.add_block(pp.make_delay(2e-3))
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
# Before you design anything, you tell pypulseqpp what your scanner can do.
# This is the ``system`` object, a :class:`~pypulseqpp.Opts`: the gradient
# amplitude and slew-rate limits, and the dead times the RF and receive chains
# need around an event. Every factory below designs its event against it, so
# the same code gives a different, but always playable, event on a different
# scanner.
#
# The defaults describe a 40 mT/m, 170 T/m/s gradient system with no dead
# times: the interpreter that plays the file on the scanner adds the dead
# times its hardware needs. Every shipped sequence takes ``system`` from its
# caller and lowers it to its own ceilings with
# :func:`~pypulseqpp.cap_system`, 80 mT/m and 200 T/m/s for the gradient
# echo, which leave these defaults as they are.
import numpy as np

import pypulseqpp as pp

system = pp.cap_system(pp.Opts(), max_grad=80.0, max_slew=200.0)
print(f"max gradient {system.max_grad / system.gamma * 1e3:.0f} mT/m")
print(f"max slew     {system.max_slew / system.gamma:.0f} T/m/s")

# %%
# Gradient limits are stored in Hz/m and Hz/m/s, the units every event
# carries: a gradient in Hz/m winds k-space, in 1/m, at its amplitude per
# second.
#
# The scanner does not play arbitrary times: each kind of event starts and
# changes on its own clock, its *raster*. Gradient waveforms are defined on
# the gradient raster, RF samples on the RF raster, ADC dwell times on the ADC
# raster, and every block lasts a whole number of block-duration rasters.
# They are part of ``system`` too:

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
# :func:`~pypulseqpp.make_slr_pulse` designs a slice-selective pulse with the
# Shinnar-Le Roux algorithm: a sharper slice profile than a windowed sinc of
# the same duration. You give it the flip angle, the duration (3 ms), the
# time-bandwidth product (4) and the slice thickness, and with
# ``return_gz=True`` it also returns the slice-selection gradient and the
# *rephaser*, a short negative gradient that undoes the phase the slice
# accumulates under the second half of the selection gradient. Without the
# rephaser the signal across the slice would cancel out.
#
# ``delay`` starts the pulse after the RF dead time, and ``use="excitation"``
# records the role of the pulse for the interpreter and the k-space analysis.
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
# So you design the pulse a second time, asking for the thickness scaled by
# the same ratio. The selection gradient then selects the 5 mm you want:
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
# The readout gradient sweeps one line at constant amplitude while the ADC
# samples it, so you ask for the area of its flat top and for a flat time that
# holds the samples. The time between two samples is the *dwell time*, and its
# inverse is the ADC sampling rate.
#
# You sample the line twice as finely as the matrix needs, which doubles the
# field of view along the readout and keeps signal from outside it from folding
# back in: 256 samples, :math:`\Delta k_x = 1/(2\,\mathrm{FOV})` apart.
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3  # Hz, the sampling rate you ask for

delta_kx = 1 / (OVERSAMPLING * FOV)
n_samples = OVERSAMPLING * MATRIX
readout_area = n_samples * delta_kx

# %%
# The dwell has to be on the ADC raster, and the flat time it sets on the
# gradient raster. At 250 kHz the dwell is 4 µs and the 256 samples last
# 1.024 ms, which is not a whole number of 20 µs gradient raster steps. The
# timing check finds it:
gx = pp.make_trapezoid(
    "x", flat_area=readout_area, flat_time=n_samples * 4e-6, system=system
)
adc = pp.make_adc(n_samples, dwell=4e-6, delay=gx.rise_time, system=system)

seq = pp.Sequence(system)
seq.add_block(gx, adc)
ok, errors = seq.check_timing()
print(f"timing ok: {ok}")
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
# You asked for 250 kHz and got 100 kHz, the fastest rate whose 256 samples
# fill whole gradient raster steps. A lower rate means a longer readout and a
# higher signal-to-noise ratio.
#
# The prewinder moves k-space from the centre to the first sample, half a line
# back, so the readout crosses the centre at sample 128. The readout's own
# ramp also winds k-space before the first sample, half the ramp's area, so
# the prewinder takes that off too. Asked for an area alone,
# :func:`~pypulseqpp.make_trapezoid` returns the shortest trapezoid that
# winds it.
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
# This is the main rule of writing a Pulseq sequence: **design every event
# once, before the loop**. A factory solves for the shortest waveform that does
# what you ask, and solving it again in every repetition costs time and
# produces nothing new. Inside the loop, only the amplitudes and phases of
# existing events change. The scan then reuses the same few waveforms, and the
# file stores each of them once.
#
# Scan loop
# ---------
#
# One repetition is four blocks. A block holds at most one event per channel
# (RF, ADC and each gradient axis), all of them start together, and the block
# lasts as long as its longest event. Blocks play one after the other.
#
# 1. the pulse and the slice-selection gradient;
# 2. the prewinder, the phase encoding and the rephaser, which do not
#    interfere and so play together;
# 3. the readout gradient and the ADC;
# 4. a delay that fills the rest of the TR.
#
# The delay is a time you choose, so you put it on the block-duration raster
# with :func:`~pypulseqpp.round_to_raster`, and make it once with
# :func:`~pypulseqpp.make_delay`, like every other event.
played = (
    pp.calc_duration(rf, gz)
    + pp.calc_duration(gx_pre, gy_pre, gz_reph)
    + pp.calc_duration(gx, adc)
)
wait_tr = pp.make_delay(pp.round_to_raster(TR - played, system.block_duration_raster))

seq = pp.Sequence(system)
for step in phase_steps:
    seq.add_block(rf, gz)
    seq.add_block(gx_pre, pp.scale_grad(gy_pre, step), gz_reph)
    seq.add_block(gx, adc)
    seq.add_block(wait_tr)

ok, errors = seq.check_timing()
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
# 128 lines on a Cartesian grid, twice as long as they are apart because of
# the oversampling.
pp.plot.plot_kspace(seq, plane="xy")

# %%
# Pulseq file
# -----------
#
# Last, you write the file the scanner plays. The definitions you set go in
# its header, next to the blocks; a reconstruction reads them to know what was
# acquired. Lesson 4 covers them in detail.
from pathlib import Path
from tempfile import mkdtemp

seq.set_definition("Name", "gre_2d")
seq.set_definition("FOV", [FOV, FOV, THICKNESS])
path = Path(mkdtemp()) / "gre_2d.seq"
seq.write(str(path))
print("\n".join(path.read_text().splitlines()[:8]))

# %%
# Any Pulseq interpreter plays this file. What it holds (blocks, events and
# shared libraries of shapes), and the rasters its times lie on, are explained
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
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Write a pypulseqpp 2D Cartesian gradient echo on pp.Opts() capped at
#    80 mT/m and 200 T/m/s. Protocol: 220 mm FOV, 128x128 matrix, one 5 mm
#    slice, 12 degree SLR excitation (3 ms, time-bandwidth product 4),
#    designed twice so the measured bandwidth selects 5 mm; readout
#    oversampled 2x at a requested 250 kHz through calc_adc_timing, readout
#    gradient at most 80 % of the limit; shortest prewinder including the
#    half ramp, make_phase_encoding for y; TR 20 ms. Design every event,
#    the TR delay included, before the loop, scale the phase encoding in
#    the loop, check the timing, and write gre_2d.seq with the Name and FOV
#    definitions.
