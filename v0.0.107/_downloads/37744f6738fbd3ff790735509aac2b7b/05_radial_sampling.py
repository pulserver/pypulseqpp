r"""
==================
5. Radial sampling
==================

A radial acquisition replaces parallel Cartesian lines with spokes
through the in-plane k-space origin at different angles. Central
redundancy can reduce some motion artefacts, while angular
undersampling generally produces streaking.

Design a balanced radial spoke and reuse it with Pulseq rotation
extensions. The residual spoiler moment remains fixed in the logical
frame, independently of spoke angle. This is the construction used
by :func:`~pypulseqpp.sequences.gre_radial2D_sequence`.

**Learning objectives**

- Design a balanced spoke as one extended trapezoid, with its prephaser and
  rewinder sharing the plateau's ramps, and the ADC on the plateau.
- Turn the spoke to each angle with a rotation extension from
  :func:`~pypulseqpp.make_rotation`, made once per angle.
- Relate the number of spokes to the matrix.
- Keep the spoiler on z, and know why RF spoiling needs it there.

Previous: :doc:`04_labels_and_metadata`. Next: :doc:`06_radial_mprage`, where
the radial gradient echo becomes the readout of an MPRAGE.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Events
# ------
#
# The scanner and the excitation of the previous lessons, and a readout
# sampled at the same rate, twice as finely as the matrix needs.
import math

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
TR = 20e-3
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
SPOILING_CYCLES = 4.0
RF_SPOILING_INCREMENT_DEG = 117.0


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

# %%
# Balanced spoke
# --------------
#
# A full spoke covers the interval from :math:`-k_\mathrm{max}` to
# :math:`+k_\mathrm{max}`, with a plateau area of :math:`N/\mathrm{FOV}`.
# The prephaser and rewinder each contribute minus half of that area,
# returning the in-plane trajectory to k = 0 after acquisition.
#
# Use :func:`~pypulseqpp.make_extended_trapezoid_area` to design the
# transitions directly from zero to the plateau amplitude and back to
# zero with the prescribed areas. Joining them with the readout plateau
# avoids intermediate ramps.
n_samples = OVERSAMPLING * MATRIX
readout_area = MATRIX / FOV
dwell, readout_time = pp.calc_adc_timing(
    n_samples,
    1 / READOUT_BANDWIDTH,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
    min_readout_duration=readout_area / (0.8 * system.max_grad),
)
amplitude = readout_area / readout_time

_, pre_times, pre_amplitudes = pp.make_extended_trapezoid_area(
    area=-0.5 * readout_area,
    channel="x",
    grad_start=0.0,
    grad_end=amplitude,
    system=system,
)
_, rew_times, rew_amplitudes = pp.make_extended_trapezoid_area(
    area=-0.5 * readout_area,
    channel="x",
    grad_start=amplitude,
    grad_end=0.0,
    system=system,
)
pre_span = pre_times[-1]
plateau_end = pre_span + readout_time
gx = pp.make_extended_trapezoid(
    "x",
    times=np.concatenate([pre_times, [plateau_end], plateau_end + rew_times[1:]]),
    amplitudes=np.concatenate([pre_amplitudes, [amplitude], rew_amplitudes[1:]]),
    system=system,
)

# %%
# The slice rephaser is invariant under rotation about z and can occupy
# the same block as the spoke prephaser. It has to be over before
# the prewinder climbs from zero to the plateau, so the slice is rephased
# before the first sample. The ADC starts on the plateau, ``lead`` after the
# block opens, and the spoke is delayed to begin its plateau there.
grad = system.grad_raster_time
ramp_in = pp.ceil_to_raster(
    pre_span - np.interp(0.0, pre_amplitudes[-2:], pre_times[-2:]), grad
)
lead = max(pre_span, pp.calc_duration(gz_reph) + ramp_in)
gx.delay = lead - pre_span
adc = pp.make_adc(n_samples, dwell=dwell, delay=lead, system=system)

# %%
# The echo, the centre of k-space, is the middle of the plateau.
rf_block = pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
echo_time = rf_block - (rf.delay + rf.center) + lead + 0.5 * readout_time
print(f"TE {1e3 * echo_time:.2f} ms")

# %%
# Rotation
# --------
#
# The in-plane rotation of a spoke by :math:`\varphi` decomposes its
# x gradient into x and y components proportional to cosine and sine.
# :func:`~pypulseqpp.make_rotation` creates a Pulseq rotation extension
# applied to the gradient channels of a block. As a result, all spokes
# can share one waveform instead of storing a different waveform for
# each angle.
#
# The shipped readout template includes a zero-amplitude y gradient with
# the same shape. Use that convention here; rotations can also act on a
# block with only the x gradient event.
gy = pp.scale_grad(gx, 0.0)
gy.channel = "y"
print(pp.make_rotation(np.pi / 4))

# %%
# Number of spokes
# ----------------
#
# Along a spoke, the image needs samples :math:`\Delta k = 1/\mathrm{FOV}`
# apart, as on a Cartesian line. Between two neighbouring spokes the distance
# grows from zero at the centre to an arc of :math:`\pi k_\mathrm{max} / P` at
# the edge, for :math:`P` spokes over half a turn; each spoke covers both
# halves of its line, so half a turn covers the plane. For that arc to be no
# larger than :math:`\Delta k`, you need
#
# .. math::
#
#     P \ge \frac{\pi}{2} N
#
# spokes: 202 for a matrix of 128, more than the 128 lines of the Cartesian
# scan. Undersampling by ``RY`` keeps one spoke in every ``RY`` of that set.
# The rotations are made once, one per angle, before the loop.
RY = 1
n_nyquist = math.ceil(np.pi / 2 * MATRIX)
angles = np.pi * np.arange(0, n_nyquist, RY) / n_nyquist
rotations = [pp.make_rotation(float(angle)) for angle in angles]
print(f"{len(angles)} spokes for a {MATRIX} matrix")

# %%
# Spoiler
# -------
#
# RF spoiling with a fixed residual gradient moment requires the same
# moment vector after every excitation. A spoiler along the rotated
# spoke would change its direction with every angle and thus alter
# the coherence pathways that the RF phase schedule was designed
# to suppress. The balanced in-plane spoke has zero net moment;
# a separate, unrotated spoiler on the logical z axis supplies the
# same residual moment in every repetition. Here it induces four
# phase cycles across the slice thickness. Design
# that gradient with :func:`~pypulseqpp.make_crusher`.
gz_spoil = pp.make_crusher(SPOILING_CYCLES, THICKNESS, "z", system=system)[0]

np.testing.assert_allclose(np.trapezoid(gx.waveform, gx.tt), 0, atol=1e-3 / FOV)
np.testing.assert_allclose(gy.waveform, 0)
if gz_spoil.channel != "z":
    raise AssertionError("Spoiler must be on the fixed z axis")


# %%
# Scan loop
# ---------
#
# One repetition is the excitation, the spoke with its ADC, the rephaser and
# the rotation of its angle, the spoiler and the TR delay; dummies play spoke
# 0 without the ADC. The spokes are labelled ``LIN``, which a radial
# reconstruction reads as the spoke index.
played = (
    rf_block
    + pp.ceil_to_raster(pp.calc_duration(gx, gy, adc, gz_reph), raster)
    + pp.ceil_to_raster(pp.calc_duration(gz_spoil), raster)
)
wait_tr = pp.make_delay(pp.round_to_raster(TR - played, raster))
n_dummy = sequences.steady_state_dummies(TR, FLIP_ANGLE_DEG)
spokes = [None] * n_dummy + list(range(len(angles)))
phases = pp.make_rf_spoiling_schedule(
    len(spokes), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
)

seq = pp.Sequence(system)
labels = sequences.Labels()
for spoke, phase in zip(spokes, phases, strict=True):
    rf.phase_offset = phase
    adc.phase_offset = phase
    if spoke is None:
        seq.add_block(rf, gz, *labels(SLC=0, ONCE=1))
        seq.add_block(gx, gy, gz_reph, rotations[0])
    else:
        seq.add_block(rf, gz, *labels(SLC=0, LIN=spoke, ONCE=0))
        seq.add_block(gx, gy, gz_reph, adc, rotations[spoke])
    seq.add_block(gz_spoil)
    seq.add_block(wait_tr)

ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.2f} s")
# The third block of every repetition is the same unrotated spoiler.
np.testing.assert_array_equal(np.asarray(seq.block_rotations())[2::4], 0)
np.testing.assert_allclose(gz_spoil.area, SPOILING_CYCLES / THICKNESS)
seq.paper_plot(tr=n_dummy + 1)

# %%
# The diagram is the spoke as the file stores it, on x. The k-space plot
# applies the rotations, as the scanner does:
pp.plot.plot_kspace(seq, plane="xy", color_by="shot", show_trajectory=False)
k = seq.adc_kspace().reshape(3, len(angles), n_samples)
expected = (np.arange(n_samples) + 0.5 - n_samples / 2) / (OVERSAMPLING * FOV)
np.testing.assert_allclose(k[0], np.cos(angles)[:, None] * expected, atol=1e-3 / FOV)
np.testing.assert_allclose(k[1], np.sin(angles)[:, None] * expected, atol=1e-3 / FOV)
np.testing.assert_allclose(k[2], 0, atol=1e-3 / FOV)
np.testing.assert_allclose(seq.duration()[0], (n_dummy + len(angles)) * TR, atol=raster)


# %%
# Shipped sequence
# ----------------
#
# :class:`~pypulseqpp.sequences.RadialReadout2D` designs this spoke, with the
# rephaser and the ADC placed the same way, and
# :func:`~pypulseqpp.sequences.gre_radial2D_sequence` plays the same loop.
# Built for your protocol, they agree with what you wrote:
readout = sequences.RadialReadout2D(
    system,
    rf,
    gz,
    gz_reph,
    fov=FOV,
    matrix=MATRIX,
    oversampling=OVERSAMPLING,
    readout_bandwidth_hz=READOUT_BANDWIDTH,
    spoiling_cycles=SPOILING_CYCLES,
    voxel_size_m=THICKNESS,
)
print(
    "spoke    ",
    np.allclose(gx.waveform, readout.gx.waveform),
    gx.delay == readout.gx.delay,
)
print("adc      ", adc.delay == readout.adc.delay, adc.dwell == readout.adc.dwell)
print(
    f"TE       yours {1e3 * echo_time:.2f} ms, shipped {1e3 * readout.echo_time:.2f} ms"
)

shipped = sequences.gre_radial2D_sequence(system, n=MATRIX, tr=TR)
print(
    f"scan time: yours {seq.duration()[0]:.3f} s, shipped {shipped.duration()[0]:.3f} s"
)

# %%
# The shipped function also takes several slices, in packets, as the
# Cartesian one does in lesson 4.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Turn the lesson-4 gradient echo into gre_radial2D_sequence for one
#    slice: a balanced spoke (plateau area N/FOV over 2N samples from
#    calc_adc_timing, prephaser and rewinder from
#    make_extended_trapezoid_area joined into one extended trapezoid), the
#    slice rephaser in the spoke block ending before the climb to the
#    plateau, the ADC on the plateau. A zero copy of the spoke on y and one
#    make_rotation per angle, ceil(pi/2 N) angles over half a turn. A
#    4-cycle z spoiler across the slice thickness in its own block, RF spoiling at
#    117 degrees, steady_state_dummies dummies, LIN = spoke, TR 20 ms.
#    Compare with RadialReadout2D and gre_radial2D_sequence.
