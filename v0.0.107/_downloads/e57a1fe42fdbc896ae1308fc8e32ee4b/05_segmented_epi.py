r"""
=============================
Segmented echo planar imaging
=============================

Segmented EPI distributes the phase-encode lines across multiple
excitations. Each shot acquires an interleaved subset of lines; fewer echoes
per shot reduce the off-resonance phase accumulated over the train. This
example verifies k-space coverage for four shots and compares the
phase-encoding bandwidth per pixel, geometric displacement and acquisition
duration for different shot counts.

**Learning objectives**

- Divide the phase-encode lines of an EPI readout over several shots.
- Check from the k-space analysis that the shots cover every line once.
- Relate the number of shots to the phase-encode bandwidth per pixel, the off-resonance shift and the scan time.

**Prerequisites:** lessons 1 and 2 of the :doc:`course </examples/course>`,
and the :doc:`echo planar imaging Tour </generated/gallery/02-tours/03_epi>`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Phase-encoding blips
# --------------------
#
# Successive echoes within each shot are separated by ``shots`` line
# spacings. :func:`~pypulseqpp.make_phase_blip` designs a gradient with the
# corresponding area (1/m) for the prescribed FOV. The RF and ADC rasters are
# 2 µs, and the gradient and block-duration rasters are 4 µs.
import numpy as np

import pypulseqpp as pp

system = pp.Opts(
    max_grad=32.0,
    grad_unit="mT/m",
    max_slew=130.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
    rf_dead_time=100e-6,
    rf_ringdown_time=20e-6,
    adc_dead_time=10e-6,
)

FOV = 220e-3
MATRIX = 64
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 90.0
REPETITION_TIME = 100e-3
DWELL = 4e-6
SHOTS = 4
COUNTS = (1, 2, 4, 8, 16)

rf, gz, gz_reph = pp.make_sinc_pulse(
    flip_angle=np.deg2rad(FLIP_ANGLE_DEG),
    duration=2e-3,
    slice_thickness=THICKNESS,
    apodization=0.5,
    time_bw_product=4.0,
    delay=system.rf_dead_time,
    system=system,
    use="excitation",
    return_gz=True,
)

# A readout of alternating polarity at a fixed dwell time.
acquisition = MATRIX * DWELL
# Choose one rise duration for the whole sweep, including the largest blip.
largest_blip = pp.make_phase_blip(
    channel="y", fov=FOV, steps=max(COUNTS), system=system
)
rise = pp.ceil_to_raster(
    max(1 / (FOV * DWELL * system.max_slew), pp.calc_duration(largest_blip)),
    system.grad_raster_time,
)
gx = pp.make_trapezoid(
    channel="x",
    amplitude=MATRIX / FOV / acquisition,
    flat_time=acquisition,
    rise_time=rise,
    system=system,
)
adc = pp.make_adc(num_samples=MATRIX, dwell=DWELL, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid(
    channel="x",
    area=-(gx.amplitude * gx.rise_time / 2 + MATRIX / (2 * FOV)),
    duration=5e-4,
    system=system,
)

blip = pp.make_phase_blip(channel="y", fov=FOV, steps=SHOTS, system=system)

print(
    f"echo spacing {1e3 * pp.calc_duration(gx):.3f} ms, "
    f"blip {1e6 * pp.calc_duration(blip):.0f} us for {SHOTS} lines, "
    f"readout {1e3 * gx.amplitude / 42.576e6:.1f} mT/m "
    f"rising in {1e6 * gx.rise_time:.0f} us"
)

# %%
# Shot structure
# --------------
#
# Each shot comprises excitation, prephasing gradients and a train of
# alternating readouts. Its initial phase-encode prewinder sets the first ky
# line. Design the prewinder for the largest required area once, then scale
# its amplitude for each shot while retaining its timing. Each subsequent
# blip occurs during the rise of the readout gradient, before the ADC starts.
# The rise duration accommodates the largest blip in the shot-count sweep,
# keeping echo spacing fixed.


def segmented(shots, lines=MATRIX):
    """A segmented echo planar acquisition covering ``lines`` k-space lines."""
    step = pp.make_phase_blip(channel="y", fov=FOV, steps=shots, system=system)
    train = lines // shots
    seq = pp.Sequence(system=system)
    readouts = (gx, pp.scale_grad(gx, -1.0))
    if pp.calc_duration(step) > gx.rise_time:
        raise RuntimeError("The blip extends into the ADC interval")
    gy_pre = pp.make_trapezoid(
        channel="y", area=-lines / (2 * FOV), duration=5e-4, system=system
    )
    played = (
        pp.calc_duration(rf, gz)
        + pp.calc_duration(gx_pre, gy_pre, gz_reph)
        + train * pp.calc_duration(gx)
    )
    wait_tr = pp.make_delay(
        pp.round_to_raster(REPETITION_TIME - played, system.block_duration_raster)
    )
    for shot in range(shots):
        seq.add_block(rf, gz)
        seq.add_block(gx_pre, pp.scale_grad(gy_pre, 1 - 2 * shot / lines), gz_reph)
        for echo in range(train):
            readout = readouts[echo % 2]
            # The blip advances k-space before every echo but the first, and
            # plays inside the rise of the readout gradient it shares a block
            # with, so it is complete before the acquisition window opens.
            if echo == 0:
                seq.add_block(readout, adc)
            else:
                seq.add_block(readout, step, adc)
        seq.add_block(wait_tr)
    return seq


seq = segmented(SHOTS)

ok, errors = seq.check_timing()
print(
    f"timing {ok}, {seq.num_blocks} blocks, {MATRIX // SHOTS} echoes per shot, "
    f"{seq.duration()[0]:.3f} s"
)

if not ok:
    raise RuntimeError(f"Timing check failed: {errors}")
seq.paper_plot(tr=1)

# %%
# Interleaved k-space raster
# --------------------------
#
# Each of the four shots acquires every fourth phase-encode line. The four
# sets are disjoint and together cover the matrix.

k_adc = seq.calculate_kspace()[0]
# Every sample of one echo shares that echo's phase-encode line.
lines = np.round(k_adc[1] * FOV).astype(int)
covered, samples = np.unique(lines, return_counts=True)
np.testing.assert_array_equal(covered, np.arange(-MATRIX // 2, MATRIX // 2))
np.testing.assert_array_equal(samples, np.full(MATRIX, MATRIX))
print(
    f"{covered.size} lines from {covered.min()} to {covered.max()}, "
    f"each acquired {(samples // MATRIX).min()} to {(samples // MATRIX).max()} times"
)

pp.plot.plot_kspace(seq, color_by="shot", plane="xy")

# %%
# Distortion against shot count
# -----------------------------
#
# An off-resonance frequency offset causes pixel displacement along the
# phase-encode direction. For a regular interleaved trajectory, adjacent
# lines in one shot are separated by :math:`S` nominal line spacings, so the
# effective traversal time per line spacing is :math:`\mathrm{ESP}/S`. The
# phase-encode bandwidth per pixel (Hz/pixel) is
#
# .. math::
#
#     \mathrm{BW}_\mathrm{pe} = \frac{S}{N\,\mathrm{ESP}},
#
# where :math:`S` is the shot count, :math:`N` is the phase-encode matrix
# size, and :math:`\mathrm{ESP}` is echo spacing (s). Dividing the
# off-resonance frequency (Hz) by this bandwidth gives pixel displacement.
# The corresponding bandwidth along the readout direction is usually much
# greater.

OFF_RESONANCE_HZ = 100.0
echo_spacing = pp.calc_duration(gx)

trade_off = []
for shots in COUNTS:
    check = segmented(shots)
    ok, errors = check.check_timing()
    if not ok:
        raise RuntimeError(f"Timing check failed: {errors}")
    ky = np.round(check.calculate_kspace()[0][1] * FOV).astype(int)
    sampled, sample_counts = np.unique(ky, return_counts=True)
    np.testing.assert_array_equal(sampled, np.arange(-MATRIX // 2, MATRIX // 2))
    np.testing.assert_array_equal(sample_counts, np.full(MATRIX, MATRIX))
    phase_bandwidth = shots / (MATRIX * echo_spacing)
    trade_off.append(
        {
            "shots": shots,
            "echoes": MATRIX // shots,
            "train": (MATRIX // shots) * echo_spacing,
            "phase_bandwidth": phase_bandwidth,
            "displacement": OFF_RESONANCE_HZ / phase_bandwidth,
            "scan": shots * REPETITION_TIME,
        }
    )

# sphinx_gallery_start_ignore
print(
    f"\n{'shots':>6}  {'echoes':>7}  {'train':>10}  {'BW per pixel':>15}  "
    f"{'displacement':>13}  {'per slice':>10}"
)
for row in trade_off:
    print(
        f"{row['shots']:6d}  {row['echoes']:7d}  {1e3 * row['train']:7.2f} ms  "
        f"{row['phase_bandwidth']:12.1f} Hz  {row['displacement']:10.2f} px  "
        f"{1e3 * row['scan']:7.0f} ms"
    )

figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.4), layout="constrained")
axis.plot(
    [row["shots"] for row in trade_off],
    [row["displacement"] for row in trade_off],
    "o-",
    lw=1.2,
    ms=5,
    label=f"displacement at {OFF_RESONANCE_HZ:.0f} Hz (pixels)",
)
axis.plot(
    [row["shots"] for row in trade_off],
    [1e3 * row["train"] for row in trade_off],
    "s--",
    lw=1.2,
    ms=5,
    label="echo train (ms)",
)
axis.set_xscale("log", base=2)
axis.set_yscale("log")
axis.set_xticks(COUNTS)
axis.set_xticklabels([str(count) for count in COUNTS])
axis.set_xlabel("shots")
secondary = axis.twinx()
secondary.plot(
    [row["shots"] for row in trade_off],
    [1e3 * row["scan"] for row in trade_off],
    "^:",
    lw=1.2,
    ms=5,
    color="0.5",
    label="time per slice (ms)",
)
secondary.set_yscale("log")
secondary.set_ylabel("time per slice (ms)")
handles = axis.get_legend_handles_labels()
extra = secondary.get_legend_handles_labels()
figure.legend(
    handles[0] + extra[0],
    handles[1] + extra[1],
    loc="outside right upper",
)
# sphinx_gallery_end_ignore

# %%
# At fixed TR and echo spacing, the displacement magnitude and number of
# echoes per shot decrease inversely with shot count, whereas the scan time
# increases proportionally. Reduced displacement is obtained at the cost of
# more excitations. Motion and shot-to-shot phase errors can make interleaved
# data inconsistent; geometric distortion also remains possible and may
# require reconstruction correction.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a segmented 2D echo planar gradient echo with pypulseqpp:
#    220 mm FOV, 64 matrix, 5 mm slice, 90 degree sinc excitation, TR
#    100 ms, 4 us dwell time, 4 shots. Each shot plays the excitation,
#    the readout prewinder and a phase-encode prewinder at line
#    (-32 + shot), then 16 readout gradients of alternating polarity.
#    Each echo after the first includes a make_phase_blip of 4 lines,
#    completed before the ADC opens; choose the readout rise time to
#    allow the largest blip in the sweep. Check the timing and show from
#    calculate_kspace that every line is acquired once. Tabulate, for 1
#    to 16 shots, the echo train, the phase-encode bandwidth per pixel
#    S / (N * ESP), the displacement of a 100 Hz offset and the time per
#    slice.
