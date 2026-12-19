r"""
===================
Echo planar imaging
===================

Single-shot echo-planar imaging (EPI) acquires all phase-encode lines
following one excitation. Alternating readout gradient polarity reverses the
direction of alternate readouts; phase-encoding blips advance the trajectory
to successive lines.

This Tour constructs an EPI readout train and uses its calculated ADC
sampling locations and times to examine transverse signal decay along the
train and odd-even k-space shifts caused by gradient delays.

**Learning objectives**

- Build an echo train of alternating readout gradients, then add phase-encode blips.
- Measure the blurring that signal decay along the train causes.
- Reproduce the half-field-of-view ghost from a gradient-acquisition delay.

**Prerequisites:** lessons 1 and 2 of the :doc:`course </examples/course>`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Readout train
# -------------
#
# Consecutive readout gradients have opposite polarity, with no intervening
# readout rewinder. Each acquisition traverses the same symmetric set of
# readout k-space positions, reversing their order on alternate echoes. The
# echo spacing is the duration of a complete readout block, including its
# ramps. The illustrative system uses 2 µs RF and ADC rasters and 4 µs
# gradient and block rasters, so the 256 µs ADC duration fits the flat top
# exactly.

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
DWELL = 4e-6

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

acquisition = MATRIX * DWELL
gx = pp.make_trapezoid(
    channel="x",
    amplitude=MATRIX / FOV / acquisition,
    flat_time=acquisition,
    system=system,
)
adc = pp.make_adc(num_samples=MATRIX, dwell=DWELL, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid(
    channel="x",
    area=-(gx.amplitude * gx.rise_time / 2 + MATRIX / (2 * FOV)),
    duration=5e-4,
    system=system,
)

ECHOES = 6

train = pp.Sequence(system=system)
train.add_block(rf, gz)
train.add_block(gx_pre, gz_reph)
readouts = (gx, pp.scale_grad(gx, -1.0))
for echo in range(ECHOES):
    train.add_block(readouts[echo % 2], adc)

# %%
# The analysis returns ADC sampling locations in logical k-space and their
# times. Each acquisition crosses the origin of the readout axis halfway
# through the ADC window.

k_train, _, t_train_excitation, _, t_train = train.calculate_kspace()
kx_echo = k_train[0].reshape(ECHOES, MATRIX)
np.testing.assert_allclose(kx_echo[::2], kx_echo[1::2, ::-1], atol=1e-6)
kx_train = k_train[0] * FOV / MATRIX * 2
echo_times = np.array(
    [
        t_train[
            echo * MATRIX + int(np.argmin(np.abs(kx_train[echo * MATRIX :][:MATRIX])))
        ]
        - t_train_excitation[0]
        for echo in range(ECHOES)
    ]
)
print(
    "echo times (ms): "
    + ", ".join(f"{1e3 * time:.2f}" for time in echo_times)
    + f"\nspacing {1e3 * np.diff(echo_times).mean():.3f} ms, "
    f"readout gradient {1e3 * pp.calc_duration(gx):.3f} ms"
)

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.0), layout="constrained")
for echo in range(ECHOES):
    window = slice(echo * MATRIX, (echo + 1) * MATRIX)
    axis.plot(
        1e3 * (t_train[window] - t_train_excitation[0]),
        kx_train[window],
        lw=1.4,
        color="C0" if echo % 2 == 0 else "0.5",
    )
axis.plot([], [], color="C0", label="odd echoes")
axis.plot([], [], color="0.5", label="even echoes")
axis.plot(1e3 * echo_times, np.zeros(ECHOES), "o", color="C2", ms=4, label="echo")
axis.set_xlabel("time from the excitation (ms)")
axis.set_ylabel(r"$k_x$ / $k_\mathrm{max}$")
figure.legend(ncols=3, loc="outside upper left")
# sphinx_gallery_end_ignore

# %%
# Reconstruction must reverse the even echoes to place their samples in the
# same increasing-kx order as the odd echoes.

# %%
# Single-shot acquisition
# -----------------------
#
# A phase-encode prewinder sets the initial ky location. A blip during the
# rise of each subsequent readout increases ky by one line spacing; it must
# finish before the ADC event starts.

gy_pre = pp.make_trapezoid(
    channel="y", area=-MATRIX / (2 * FOV), duration=5e-4, system=system
)
blip = pp.make_phase_blip(channel="y", fov=FOV, steps=1, system=system)

seq = pp.Sequence(system=system)
seq.add_block(rf, gz)
seq.add_block(gx_pre, gy_pre, gz_reph)
for echo in range(MATRIX):
    readout = readouts[echo % 2]
    if echo == 0:
        seq.add_block(readout, adc)
    else:
        seq.add_block(readout, blip, adc)

ok, errors = seq.check_timing()
echo_spacing = pp.calc_duration(gx)
if pp.calc_duration(blip) > gx.rise_time:
    raise RuntimeError("The blip extends into the ADC interval")
print(
    f"timing {ok}, {seq.num_blocks} blocks, "
    f"echo spacing {1e3 * echo_spacing:.3f} ms, "
    f"train {1e3 * MATRIX * echo_spacing:.1f} ms, "
    f"blip {1e6 * pp.calc_duration(blip):.0f} us"
)

if not ok:
    raise RuntimeError(f"Timing check failed: {errors}")
seq.paper_plot()

# %%
# k-space trajectory
# ------------------
#
# The colour identifies echo index. Successive echoes traverse different ky
# lines in alternating readout directions.

pp.plot.plot_kspace(seq, color_by="echo", plane="xy")

# %%
# Signal decay along the train
# ----------------------------
#
# Transverse relaxation modulates the signal over the echo train. In a model
# with one :math:`T_2^*` value and no other effects, the signal at each
# phase-encode line is multiplied by :math:`\exp(-t/T_2^*)`, where :math:`t`
# is the echo time (s). The corresponding image is convolved along the
# phase-encode direction with the Fourier transform of this envelope. Echo
# times and line indices are derived from the calculated ADC sampling
# locations.

k_adc, _, t_excitation, _, t_adc = seq.calculate_kspace()
echo_time = t_adc.reshape(MATRIX, MATRIX).mean(axis=1) - t_excitation[0]
line = np.round(k_adc[1].reshape(MATRIX, MATRIX)[:, 0] * FOV).astype(int)
order = np.argsort(line)

T2_STARS = (20e-3, 40e-3, 60e-3, 100e-3)


def point_spread(t2_star):
    """The phase-encode point-spread function the decay produces."""
    envelope = np.exp(-echo_time[order] / t2_star)
    spread = np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(envelope))))
    return spread / spread.max()


def width(spread):
    """Full width at half maximum, in pixels, by linear interpolation."""
    above = np.flatnonzero(spread >= 0.5)
    first, last = above[0], above[-1]
    left = np.interp(0.5, spread[first - 1 : first + 1], [first - 1, first])
    right = np.interp(0.5, spread[last : last + 2][::-1], [last + 1, last])
    return right - left


widths = {t2_star: width(point_spread(t2_star)) for t2_star in T2_STARS}

# sphinx_gallery_start_ignore
print(f"\n{'T2*':>8}  {'decay over the train':>22}  {'point spread':>14}")
for t2_star in T2_STARS:
    print(
        f"{1e3 * t2_star:5.0f} ms  "
        f"{np.exp(-echo_time[order][-1] / t2_star):22.3f}  "
        f"{widths[t2_star]:11.2f} px"
    )

figure, (envelope_axis, spread_axis) = plt.subplots(
    1, 2, figsize=(PAGE_WIDTH, 3.2), layout="constrained"
)
pixels = np.arange(MATRIX) - MATRIX // 2
for t2_star in T2_STARS:
    label = f"{1e3 * t2_star:.0f} ms"
    envelope_axis.plot(
        line[order], np.exp(-echo_time[order] / t2_star), lw=1.2, label=label
    )
    spread_axis.plot(pixels, point_spread(t2_star), lw=1.2, label=label)
envelope_axis.set_xlabel("phase-encode line")
envelope_axis.set_ylabel("signal")
spread_axis.set_xlim(-8, 8)
spread_axis.set_xlabel("pixels along the phase-encode direction")
spread_axis.set_ylabel("point spread, normalised")
figure.legend(
    *envelope_axis.get_legend_handles_labels(),
    title=r"$T_2^*$",
    ncols=4,
    loc="outside upper left",
)
# sphinx_gallery_end_ignore

# %%
# The monotonic signal decay weights the two sides of ky differently.
# Although the envelope is asymmetric in k-space, the magnitude of its
# complex point-spread function is symmetric because the envelope is real.
# Shorter :math:`T_2^*` broadens this magnitude response. Shorter echo
# spacing, segmentation, partial Fourier and parallel imaging can reduce the
# time required to traverse the acquired phase-encode extent.

# %%
# Gradient delay and odd-echo shift
# ---------------------------------
#
# A gradient delay changes the readout k-space position at each ADC sample.
# Since the readout gradient alternates in polarity, the displacement also
# alternates in sign. :meth:`~pypulseqpp.Sequence.calculate_kspace` evaluates
# the shifted trajectory with ``trajectory_delay``. The displacement is
# measured relative to the zero-delay sampling locations.

DELAYS = np.array([0.0, 1e-6, 2e-6, 4e-6, 8e-6])

reference = seq.calculate_kspace()[0][0].reshape(MATRIX, MATRIX)
displacement = []
for delay in DELAYS:
    delayed = seq.calculate_kspace(trajectory_delay=delay)[0]
    kx = delayed[0].reshape(MATRIX, MATRIX)
    # Displacement relative to the same ADC sample without gradient delay.
    centre = (kx[:, MATRIX // 2] - reference[:, MATRIX // 2]) * FOV
    displacement.append(
        {
            "delay": delay,
            "samples": float(np.abs(centre[::2].mean() - centre[1::2].mean()) / 2),
        }
    )

# sphinx_gallery_start_ignore
print(f"\n{'delay':>10}  {'odd-even displacement':>24}")
for row in displacement:
    print(f"{1e6 * row['delay']:7.1f} us  {row['samples']:20.3f} samples")

figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.58, 3.0), layout="constrained")
axis.plot(
    1e6 * DELAYS,
    [row["samples"] for row in displacement],
    "o-",
    lw=1.2,
    ms=5,
    label="displacement of a line from the ideal",
)
axis.set_xlabel("gradient delay (us)")
axis.set_ylabel("samples")
figure.legend(loc="outside upper left")
# sphinx_gallery_end_ignore

# %%
# For the central samples on the flat top, the magnitude of the displacement
# in units of sample spacing is the gradient delay divided by the dwell time.
# Odd-even differences introduce a modulation with period two along ky and
# generate the characteristic half-FOV ghost.
# :func:`~pypulseqpp.sequences.epi2D_sequence` and
# :func:`~pypulseqpp.sequences.epi3D_sequence` can acquire navigator lines
# without phase-encoding blips at the start of each shot, or a separate dummy
# shot with ``phase_reference`` in which phase encoding is zero and echo
# timing matches the imaging shot. Estimation and correction of the phase
# error take place in reconstruction.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a pypulseqpp single-shot EPI for a scanner with 32 mT/m and
#    130 T/m/s, 100 us RF dead time, 20 us ringdown and 10 us ADC dead
#    time. Protocol: 220 mm FOV, 64x64 matrix, 5 mm slice, 90 degree
#    sinc excitation (2 ms, time-bandwidth product 4), 4 us dwell. First
#    play a train of 6 readouts of alternating polarity and locate the
#    echoes with calculate_kspace. Then play 64 readouts with a one-line
#    phase-encode blip between them, check the timing, and plot the
#    k-space trajectory coloured by echo. Compute the phase-encode
#    point-spread function for T2* of 20, 40, 60 and 100 ms from the
#    echo times, and the odd-even k-space displacement for gradient
#    delays of 0 to 8 us with calculate_kspace(trajectory_delay=...).
