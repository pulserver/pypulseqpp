r"""
===========
3. Spoiling
===========

With a TR of 20 ms and a T2 of tens of milliseconds, your gradient echo still
has transverse magnetisation when the next pulse arrives. That pulse refocuses
part of it, and the leftover from one repetition adds to the signal of the
next: the signal settles into a steady state that depends on T2 as well as on
T1 and the flip angle. A *spoiled* gradient echo removes that leftover, so the
steady state is the simple one that every T1-weighted protocol assumes.

In this lesson you spoil your sequence as
:func:`~pypulseqpp.sequences.gre2D_sequence` does: a spoiler on the readout
axis, joined to the readout, and a quadratic cycle of the RF phase. You then
play dummy repetitions so the first line is already in the steady state.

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

system = pp.cap_system(pp.Opts(), max_grad=80.0, max_slew=200.0)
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
# A spoiler is a gradient played after the readout. It winds the phase of the
# transverse magnetisation across each voxel, so that what is left integrates
# to (nearly) nothing over the voxel. You prescribe it by what it does, the
# number of cycles it winds across a voxel: 4 cycles across the 1.7 mm pixel
# is an area of :math:`4/\Delta x`.
#
# The end of the repetition already has two jobs on two axes. On y, a
# *rewinder*, the phase encoding negated, takes k-space back to
# :math:`k_y = 0`, so every repetition ends at the same point whatever line it
# read. On x, the rest of the line after the echo, ``n_post`` samples and the
# readout's ramp down, still has to be unwound. The spoiler goes on x, added
# to that unwinding: one gradient does both, so the end of every repetition
# sits at the same k-space point, :math:`4/\Delta x` along x. ``align(left=)``
# starts the two gradients with their block.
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
# the block raster, so the plateau is held that long. The extra plateau winds
# k-space of its own, which the spoiler takes back.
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
# The spoiler winds every repetition by the same phase. The leftover a pulse
# refocuses has been wound and unwound by the same amount, and can come back
# coherent. The second tool breaks that: the phase of the RF pulse.
#
# Every RF and ADC event has a ``phase_offset``, in radians, which you change
# from one repetition to the next without designing a new event. *RF
# spoiling* advances the phase by an increment that itself grows by
# :math:`\Delta\varphi` every repetition, a quadratic phase. The leftover a
# pulse refocuses was created some repetitions earlier, and with this phase
# each earlier repetition comes back at a different phase, so their sum
# averages out. The ADC gets the same phase as the pulse, so the signal you
# want is not affected. :func:`~pypulseqpp.make_rf_spoiling_schedule` returns
# the phases:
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
from blochsim.simulators import FLASHSimulator


def steady_state(flip_angle_deg, increment_deg=None):
    """Signal of the last of 500 repetitions; ``None`` is ideal spoiling."""
    train = FLASHSimulator(
        flip=flip_angle_deg,
        TR=1e3 * TR,
        TE=1e3 * TE,
        nshots=500,
        pulse_duration=0.0,
        rf_spoiling=increment_deg,
    )
    return float(abs(train.simulate(T1=1000.0, T2=80.0)[-1]))


# %%
# First the phase increment, from 0 to 180 degrees, at three flip angles. The
# signal is divided by the ideally spoiled one, so 1 is perfect spoiling, and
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
# With the spoiler alone, at 0 degrees, the signal sits well above the ideally
# spoiled one at the larger flip angles: no spoiler area removes this. The
# curve is spiky. An increment that brings the phase back to a few values,
# like 0 or 180 degrees, leaves the leftover as coherent as no cycle at all,
# and each flip angle has a few bad increments of its own. 117 degrees is
# close to the ideal at all three flip angles, which is why it is the common
# choice; its good neighbourhood is narrow.
#
# Then the steady state against the flip angle, with the spoiler alone and
# with the 117 degree cycle:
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
# The steady state is reached after a number of repetitions; the lines read
# before it would be weighted differently from the rest. So the scan starts
# with *dummy* repetitions: the same blocks, phase encoding at zero, without
# the ADC. :func:`~pypulseqpp.sequences.steady_state_dummies` counts how many
# bring the longitudinal magnetisation within 1 % of its steady state, for a
# reference T1:
n_dummy = sequences.steady_state_dummies(TR, FLIP_ANGLE_DEG)
print(f"{n_dummy} dummy repetitions, {n_dummy * TR:.1f} s")

# %%
# At a 20 ms TR and 12 degrees the approach is slow, and the dummies take
# longer than the 128 lines. The shipped gradient echo defaults to a TR of
# 250 ms, where 36 suffice.

# %%
# Scan loop
# ---------
#
# The RF spoiling schedule counts every excitation, dummies included, and each
# repetition sets the phase of the one pulse and the one ADC before it plays
# them. A line of ``None`` is a dummy.
wait_te_span = (
    TE
    - (pp.calc_duration(rf, gz) - rf.delay - pp.calc_rf_center(rf)[0])
    - pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)
    - adc.delay
    - n_pre * dwell
)
wait_te = pp.make_delay(pp.round_to_raster(wait_te_span, raster))
gx_pre, gy_pre = pp.align(
    right=[gx_pre, gy_pre, pp.make_delay(pp.calc_duration(gx_pre, gy_pre))]
)[:2]
played = (
    pp.calc_duration(rf, gz)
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

seq = pp.Sequence(system)
for line, phase in zip(lines, phases, strict=True):
    rf.phase_offset = phase
    adc.phase_offset = phase
    ky = 0.0 if line is None else (line - MATRIX // 2) / (MATRIX / 2)
    seq.add_block(rf, gz)
    seq.add_block(wait_te, gz_reph)
    seq.add_block(gx_pre, pp.scale_grad(gy_pre, ky))
    seq.add_block(*([gx] if line is None else [gx, adc]))
    seq.add_block(gx_spoil, pp.scale_grad(gy_rew, ky))
    seq.add_block(wait_tr)

ok, errors = seq.check_timing()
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
# Specification
# -------------
#
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Spoil the lesson-2 gradient echo as gre2D_sequence does: a rewinder
#    block left-aligned after the readout, with the y encoding negated and,
#    on x, the post-echo unwinding plus 4 cycles across the in-plane pixel,
#    joined to the readout plateau (held to the ADC dead time on the block
#    raster) with make_extended_trapezoid_area. RF spoiling from
#    make_rf_spoiling_schedule with a 117 degree increment on the RF and
#    ADC phase_offset; steady_state_dummies dummies first (no ADC, zero
#    encoding). Simulate the steady state with blochsim's FLASHSimulator
#    (T1 1000 ms, T2 80 ms) against the increment and the flip angle,
#    next to the ideally spoiled signal.
