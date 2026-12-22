r"""
===========
3. Spoiling
===========

At TR = 20 ms, residual transverse magnetisation may persist until the
next excitation. Coherence pathways involving successive RF pulses
modify the steady-state signal, making it depend on T2 as well as T1
and flip angle. Gradient and RF spoiling aim to suppress these
contributions and approximate the ideally spoiled steady state.

This lesson implements the Cartesian spoiled gradient echo used by
:func:`~pypulseqpp.sequences.gre2D_sequence`: a fixed readout-axis
spoiler, a phase-encoding rewinder and quadratic RF phase cycling.
Dummy repetitions establish the reference steady state before acquisition.

**Learning objectives**

- Close each repetition with a rewinder that unwinds the phase encoding and
  leaves a spoiler, prescribed in cycles across a voxel, on the readout axis.
- Join the spoiler to the readout with an extended trapezoid.
- Cycle the phase of the RF pulse and of the ADC with
  :func:`~pypulseqpp.make_rf_spoiling_schedule`, and know why 117 degrees is
  the common increment.
- Play the dummy repetitions :func:`~pypulseqpp.sequences.steady_state_dummies`
  asks for.

Previous: :doc:`02_echo_and_repetition_time`. Next: :doc:`04_labels_and_metadata`,
where you tell the reconstruction what each readout is.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import MUTED

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Events
# ------
#
# The scanner, the protocol and the events of lesson 2, with the echo at 8 ms.
import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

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
raster = system.block_duration_raster

FOV = 220e-3
MATRIX = 128
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 12.0
TE = 8e-3
TR = 20e-3
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0


def slr_excitation(thickness):
    """SLR pulse, selection gradient and rephaser for ``thickness`` (m)."""
    return pp.make_slr_pulse(
        np.deg2rad(FLIP_ANGLE_DEG),
        duration=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        slice_thickness=thickness,
        delay=system.rf_dead_time,
        use="excitation",
        return_gz=True,
        system=system,
    )


rf, gz, _ = slr_excitation(THICKNESS)
nominal = abs(gz.amplitude) * THICKNESS
rf, gz, gz_reph = slr_excitation(THICKNESS * nominal / pp.calc_rf_bandwidth(rf))

delta_kx = 1 / (OVERSAMPLING * FOV)
n_samples = OVERSAMPLING * MATRIX
n_pre = n_post = n_samples // 2
dwell, readout_time = pp.calc_adc_timing(
    n_samples,
    1 / READOUT_BANDWIDTH,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
    min_readout_duration=n_samples * delta_kx / (0.8 * system.max_grad),
)
gx = pp.make_trapezoid(
    "x", flat_area=n_samples * delta_kx, flat_time=readout_time, system=system
)
adc = pp.make_adc(n_samples, dwell=dwell, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid(
    "x", area=-n_pre * delta_kx - 0.5 * gx.rise_time * gx.amplitude, system=system
)
gy_pre = pp.make_phase_encoding("y", FOV / MATRIX, system=system)

# %%
# Rewinder and spoiler
# --------------------
#
# A spoiler gradient dephases transverse magnetisation across a voxel.
# Four phase cycles across a voxel of width :math:`\Delta x` require
# a net gradient moment of :math:`4/\Delta x` in 1/m.
#
# The phase-encoding rewinder cancels the y gradient moment. On x,
# the post-readout moment combines the moment that rewinds the remainder
# of the trajectory and the prescribed spoiling moment. The residual
# gradient moment after each excitation is therefore independent of the
# phase-encoding line. Left alignment starts both events at the block
# boundary.
SPOILING_CYCLES = 4.0
voxel = FOV / MATRIX
spoil_area = SPOILING_CYCLES / voxel
post_area = -n_post * delta_kx

gx_spoil = pp.make_trapezoid(
    "x", area=post_area - 0.5 * gx.fall_time * gx.amplitude + spoil_area, system=system
)
gy_rew = pp.scale_grad(gy_pre, -1.0)
gx_spoil, gy_rew = pp.align(left=[gx_spoil, gy_rew])
print(f"rewinder block {1e3 * pp.calc_duration(gx_spoil, gy_rew):.2f} ms")

# %%
# Joined readout and spoiler
# --------------------------
#
# The readout ramps down to zero, and the spoiler, of the same sign, ramps up
# again. You can skip both ramps: hold the readout's plateau to the end of
# its block, and let the spoiler leave from that plateau. Both become
# *extended trapezoids*, gradients given by their corner points rather than by
# a rise, a flat time and a fall.
#
# The readout block has to last past the last sample by the ADC dead time, on
# the block raster, so the plateau is extended to that time. The spoiler
# area accounts for the additional gradient moment of the extended plateau.
# :func:`~pypulseqpp.make_extended_trapezoid_area` returns the shortest
# gradient from one amplitude to another with a given area.
sampled = gx.rise_time + readout_time
hold = pp.ceil_to_raster(sampled + system.adc_dead_time, raster) - sampled
gx_spoil = pp.make_extended_trapezoid_area(
    area=post_area + spoil_area - hold * gx.amplitude,
    channel="x",
    grad_start=gx.amplitude,
    grad_end=0.0,
    system=system,
)[0]
gx_spoil, gy_rew = pp.align(left=[gx_spoil, pp.scale_grad(gy_pre, -1.0)])
gx = pp.make_extended_trapezoid(
    "x",
    amplitudes=np.array([0.0, gx.amplitude, gx.amplitude]),
    times=np.array([0.0, gx.rise_time, gx.rise_time + readout_time + hold]),
    system=system,
)
print(f"rewinder block {1e3 * pp.calc_duration(gx_spoil, gy_rew):.2f} ms")

# %%
# RF spoiling
# -----------
#
# A fixed gradient spoiler does not eliminate all coherence pathways;
# subsequent RF pulses may refocus residual transverse magnetisation.
# RF spoiling uses a quadratic phase sequence (the phase increment grows
# by a constant :math:`\Delta\varphi` each repetition) to alter the relative
# phases of those pathways and suppress their coherent sum.
#
# Set the matched RF and ADC phase offsets in radians to maintain the
# receiver reference phase for the desired signal. Use
# :func:`~pypulseqpp.make_rf_spoiling_schedule` to generate the schedule.
RF_SPOILING_INCREMENT_DEG = 117.0
print(
    np.rad2deg(
        pp.make_rf_spoiling_schedule(6, increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG))
    ).round(1)
)

# %%
# Steady-state signal
# -------------------
#
# To see what each tool does, you simulate the steady state with
# `blochsim <https://pulserver.github.io/blochsim/latest/>`_, which runs the
# repetitions as extended phase graphs: the spoiler winds every repetition by
# one whole cycle across the voxel, and the RF phase follows the quadratic
# cycle you give it. Without a cycle, ``rf_spoiling=None``, the transverse
# magnetisation is removed at the end of each repetition: the *ideally
# spoiled* signal. The tissue has a T1 of 1000 ms and a T2 of 80 ms, and the
# TE and TR are those of your sequence, in milliseconds.
from blochsim.models import SPGRTrainModel


def steady_state(flip_angle_deg, increment_deg=None):
    """Signal of the last of 500 repetitions; ``None`` is ideal spoiling."""
    train = SPGRTrainModel(
        flip=flip_angle_deg,
        TR=1e3 * TR,
        TE=1e3 * TE,
        nshots=500,
        pulse_duration=0.0,
        rf_spoiling=increment_deg,
    )
    return float(abs(train(T1=1000.0, T2=80.0)[-1]))


# %%
# First the phase increment, from 0 to 180 degrees, at three flip angles. The
# signal magnitude is divided by the ideally spoiled magnitude; a ratio of 1
# indicates equal magnitudes, and
# an increment of 0 is the spoiler alone.
INCREMENTS = np.arange(0.0, 181.0, 1.0)
INCREMENT_FLIPS = (FLIP_ANGLE_DEG, 30.0, 60.0)

against_increment = {
    flip: np.array([steady_state(flip, step) for step in INCREMENTS])
    / steady_state(flip)
    for flip in INCREMENT_FLIPS
}

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.4), layout="constrained")
for flip, ratio in against_increment.items():
    axis.plot(INCREMENTS, ratio, lw=1.2, label=f"{flip:.0f} deg")
axis.axhline(1.0, color=MUTED, ls="--", lw=1.0, label="ideally spoiled")
axis.axvline(117.0, color=MUTED, lw=0.8)
axis.annotate(
    "117 deg",
    (117.0, 1.0),
    xycoords=("data", "axes fraction"),
    textcoords="offset points",
    xytext=(4, -12),
    color=MUTED,
)
axis.set_xlabel("phase increment (degrees)")
axis.set_ylabel("signal / ideally spoiled")
axis.set_xlim(0.0, 180.0)
axis.legend(title="flip angle", loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# For these simulation parameters, gradient spoiling alone (0° phase
# increment) can yield substantially larger signals than ideal spoiling,
# particularly at high flip angles. The deviation depends strongly on the
# RF phase increment and on the flip angle. The conventional 117° increment
# gives a close approximation for these simulated conditions; it is not
# universally optimal.
#
# Compare signal magnitude as a function of flip angle for gradient-only,
# combined gradient/RF and ideal spoiling:
FLIP_ANGLES = np.arange(2.0, 61.0, 2.0)

spoiler_only = [steady_state(f, 0.0) for f in FLIP_ANGLES]
rf_spoiled = [steady_state(f, RF_SPOILING_INCREMENT_DEG) for f in FLIP_ANGLES]
ideal = [steady_state(f) for f in FLIP_ANGLES]

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.2), layout="constrained")
axis.plot(FLIP_ANGLES, spoiler_only, lw=1.4, label="spoiler")
axis.plot(FLIP_ANGLES, rf_spoiled, lw=1.4, label="spoiler and\n117 deg cycle")
axis.plot(FLIP_ANGLES, ideal, lw=1.4, ls="--", color=MUTED, label="ideally spoiled")
axis.set_xlabel("flip angle (degrees)")
axis.set_ylabel("steady-state signal")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# With the spoiler alone, the curve peaks far from the Ernst angle, by an
# amount that depends on T2. With the phase cycle it follows the ideally
# spoiled curve, and peaks back at the Ernst angle. A small residue remains,
# which depends on T2 and the flip angle: keep that in mind if you fit T1 from
# this signal with the ideal model.
#
# Dummy repetitions
# -----------------
#
# Transient signal evolves towards steady state. To reduce transient
# weighting of acquired lines, repeat the same RF and gradient pattern,
# with zero phase encoding and no ADC, for the dummy repetitions. :func:`~pypulseqpp.sequences.steady_state_dummies` counts how many
# bring the longitudinal magnetisation within 1 % of its steady state, for a
# reference T1:
n_dummy = sequences.steady_state_dummies(TR, FLIP_ANGLE_DEG)
print(f"{n_dummy} dummy repetitions, {n_dummy * TR:.1f} s")

# %%
# At TR = 20 ms and a 12-degree excitation, the simulated approach to steady
# state requires more dummy repetitions than the 128 acquired repetitions.
# At the built-in gradient echo's default TR = 250 ms, 36 dummy repetitions
# suffice for the assumed tissue parameters.

# %%
# Scan loop
# ---------
#
# The RF spoiling schedule counts every excitation, dummies included, and each
# repetition assigns RF and ADC phases before adding the corresponding events.
# A phase-encoding index of ``None`` denotes a dummy repetition.
wait_te_span = (
    TE
    - (
        pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
        - rf.delay
        - pp.calc_rf_center(rf)[0]
    )
    - pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)
    - adc.delay
    - n_pre * dwell
)
wait_te = pp.make_delay(pp.round_to_raster(wait_te_span, raster))
gx_pre, gy_pre = pp.align(
    right=[
        gx_pre,
        gy_pre,
        pp.make_delay(pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)),
    ]
)[:2]
played = (
    pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
    + pp.calc_duration(wait_te)
    + pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)
    + pp.ceil_to_raster(pp.calc_duration(gx, adc), raster)
    + pp.ceil_to_raster(pp.calc_duration(gx_spoil, gy_rew), raster)
)
wait_tr = pp.make_delay(pp.round_to_raster(TR - played, raster))

lines = [None] * n_dummy + list(range(MATRIX))
phases = pp.make_rf_spoiling_schedule(
    len(lines), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
)

phase_gradients = {
    line: (
        pp.scale_grad(
            gy_pre, (line - MATRIX // 2) / (MATRIX / 2) if line is not None else 0.0
        ),
        pp.scale_grad(
            gy_rew, (line - MATRIX // 2) / (MATRIX / 2) if line is not None else 0.0
        ),
    )
    for line in dict.fromkeys(lines)
}

seq = pp.Sequence(system)
for line, phase in zip(lines, phases, strict=True):
    rf.phase_offset = phase
    adc.phase_offset = phase

    seq.add_block(rf, gz)
    seq.add_block(wait_te, gz_reph)
    seq.add_block(gx_pre, phase_gradients[line][0])
    seq.add_block(*([gx] if line is None else [gx, adc]))
    seq.add_block(gx_spoil, phase_gradients[line][1])
    seq.add_block(wait_tr)

ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.2f} s")
seq.paper_plot(tr=n_dummy + 1)

# %%
# The phases are stored in the blocks, where the scanner and the
# reconstruction read them. The first six, read back from the sequence:
print(
    [
        float(np.rad2deg(seq.get_block(1 + 6 * n).rf.phase_offset).round(1))
        for n in range(6)
    ]
)

# %%
# Shipped sequence
# ----------------
#
# :class:`~pypulseqpp.sequences.LineReadout2D` with ``spoiling_cycles=4``
# joins the spoiler to the readout the same way, and
# :func:`~pypulseqpp.sequences.gre2D_sequence` plays the same dummies and the
# same phase schedule:
readout = sequences.LineReadout2D(
    system,
    rf,
    gz,
    gz_reph,
    fov=FOV,
    matrix=MATRIX,
    te=TE,
    oversampling=OVERSAMPLING,
    readout_bandwidth_hz=READOUT_BANDWIDTH,
    spoiling_cycles=SPOILING_CYCLES,
)
for name, yours, shipped in (
    ("readout", gx, readout.gx),
    ("spoiler", gx_spoil, readout.gx_spoil),
):
    print(
        f"{name:8s}",
        np.allclose(yours.waveform, shipped.waveform),
        np.allclose(yours.tt, shipped.tt),
    )
print(f"echo time {1e3 * readout.echo_time:.2f} ms")

# %%
# How the phase cycle and the spoiler act on the magnetisation, and the
# configuration states blochsim follows, are explained in blochsim's
# explanations.
#
# Exercise
# --------
#
# Reproduce the design using the following requirements.
# Spoil the lesson-2 gradient echo as gre2D_sequence does: a rewinder
# block left-aligned after the readout, with the y encoding negated and,
# on x, the post-echo unwinding plus 4 cycles across the in-plane pixel,
# joined to the readout plateau (held to the ADC dead time on the block
# raster) with make_extended_trapezoid_area. RF spoiling from
# make_rf_spoiling_schedule with a 117 degree increment on the RF and
# ADC phase_offset; steady_state_dummies dummies first (no ADC, zero
# encoding). Simulate the steady state with blochsim's SPGRTrainModel
# (T1 1000 ms, T2 80 ms) against the increment and the flip angle,
# next to the ideally spoiled signal.
