r"""
=========================
Multi-echo gradient echo
=========================

A bipolar multi-echo gradient-echo repetition acquires the same phase-encode
line at several echo times. The readout gradients alternate in polarity, so
every second ADC event samples the line in reverse order. The echoes provide
samples of the :math:`T_2^*` signal decay.

The Tour varies receiver bandwidth to quantify the relationship between echo
spacing, gradient ramp duration and the number of echoes that fit within a
fixed TR.

**Learning objectives**

- Build a multi-echo readout of alternating gradients, one ADC per echo.
- Relate echo spacing to receiver bandwidth.
- Find how many echoes fit in a repetition, and where the amplitude limit stops the sweep.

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
# As in the :doc:`EPI Tour <03_epi>`, each readout gradient has opposite
# polarity to the preceding gradient; here phase encoding is constant within
# a repetition. The readout plateau amplitude produces one k-space sample
# spacing of :math:`1/\mathrm{FOV}` per dwell. The illustrative RF and ADC
# rasters are 2 µs, and the gradient and block-duration rasters are 4 µs.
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
MATRIX = 128
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 20.0
REPETITION_TIME = 40e-3
BANDWIDTH_HZ = 250e3
ECHOES = 6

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


def readout(bandwidth_hz):
    """The readout gradient, its acquisition window and its prewinder.

    The dwell is quantised to the ADC raster, with the system rasters and
    matrix chosen so the full acquisition fits the gradient plateau exactly.
    """
    dwell = pp.round_to_raster(1.0 / bandwidth_hz, system.adc_raster_time)
    acquisition = MATRIX * dwell
    gx = pp.make_trapezoid(
        channel="x",
        amplitude=MATRIX / FOV / acquisition,
        flat_time=acquisition,
        system=system,
    )
    adc = pp.make_adc(
        num_samples=MATRIX, dwell=dwell, delay=gx.rise_time, system=system
    )
    # The prewinder compensates the rise ramp and half the plateau area,
    # giving a symmetric half-sample-centred grid for both polarities.
    gx_pre = pp.make_trapezoid(
        channel="x",
        area=-(gx.amplitude * gx.rise_time / 2 + MATRIX / (2 * FOV)),
        duration=1e-3,
        system=system,
    )
    return gx, adc, gx_pre


gx, adc, gx_pre = readout(BANDWIDTH_HZ)
gy_pre = pp.make_trapezoid(
    channel="y", area=MATRIX / (2 * FOV), duration=1e-3, system=system
)

print(
    f"dwell {1e6 * adc.dwell:.1f} us, "
    f"readout {1e3 * pp.calc_duration(gx):.3f} ms, "
    f"amplitude {1e3 * gx.amplitude / 42.576e6:.2f} mT/m, "
    f"slew {gx.amplitude / gx.rise_time / 42.576e6:.0f} T/m/s"
)

# %%
# Repetition
# ----------
#
# The bipolar train replaces the single gradient-echo readout. Each echo
# spacing includes both readout ramps and the ADC plateau.


def multi_echo(echoes, bandwidth_hz=BANDWIDTH_HZ, lines=MATRIX):
    """A multi-echo gradient echo with the given train length."""
    gx, adc, gx_pre = readout(bandwidth_hz)
    spoiler = pp.make_crusher(4.0, FOV / MATRIX, channel="z", system=system)[0]
    played = (
        pp.calc_duration(rf, gz)
        + pp.calc_duration(gx_pre, gy_pre, gz_reph)
        + echoes * pp.calc_duration(gx)
        + pp.calc_duration(spoiler)
    )
    seq = pp.Sequence(system=system)
    readouts = (gx, pp.scale_grad(gx, -1.0))
    phase_encodes = [
        pp.scale_grad(gy_pre, step)
        for step in np.linspace(-1.0, 1.0, lines, endpoint=False)
    ]
    delay = pp.make_delay(
        pp.round_to_raster(REPETITION_TIME - played, system.block_duration_raster)
    )
    for phase_encode in phase_encodes:
        seq.add_block(rf, gz)
        seq.add_block(gx_pre, phase_encode, gz_reph)
        for echo in range(echoes):
            seq.add_block(readouts[echo % 2], adc)
        seq.add_block(spoiler)
        seq.add_block(delay)
    return seq


seq = multi_echo(ECHOES)

ok, errors = seq.check_timing()
print(
    f"timing {ok}, {seq.num_blocks} blocks, "
    f"{seq.duration()[0]:.3f} s for {ECHOES} echoes on each of {MATRIX} lines"
)

if not ok:
    raise RuntimeError(f"Timing check failed: {errors}")
kx = seq.calculate_kspace()[0][0].reshape(MATRIX, ECHOES, MATRIX)
np.testing.assert_allclose(kx[:, ::2], kx[:, 1::2, ::-1], atol=1e-6)
seq.paper_plot(tr=1)

# %%
# Echo spacing against receiver bandwidth
# ---------------------------------------
#
# The readout plateau area is fixed by the FOV and matrix size. Increasing
# receiver bandwidth shortens the acquisition duration and increases readout
# gradient amplitude. The higher amplitude requires longer ramps for the same
# slew-rate limit.

# The dwell time is the quantity the ADC raster quantizes, so the sweep is over
# dwell times and the bandwidth is read from them.
DWELLS = np.array([16e-6, 12e-6, 10e-6, 8e-6, 6e-6, 4e-6, 2e-6])
BANDWIDTHS = 1.0 / DWELLS

overhead = (
    pp.calc_duration(rf, gz)
    + pp.calc_duration(gx_pre, gy_pre, gz_reph)
    + pp.calc_duration(
        pp.make_crusher(4.0, FOV / MATRIX, channel="z", system=system)[0]
    )
)

spacing = []
for bandwidth in BANDWIDTHS:
    try:
        gradient = readout(bandwidth)[0]
    except ValueError:
        spacing.append({"bandwidth": bandwidth, "realizable": False})
        continue
    spacing.append(
        {
            "bandwidth": bandwidth,
            "realizable": True,
            "spacing": pp.calc_duration(gradient),
            "ramps": gradient.rise_time + gradient.fall_time,
            "amplitude": gradient.amplitude / 42.576e6,
            "echoes": int((REPETITION_TIME - overhead) // pp.calc_duration(gradient)),
        }
    )

realizable = [row for row in spacing if row["realizable"]]

# sphinx_gallery_start_ignore
print(
    f"\n{'bandwidth':>12}  {'amplitude':>12}  {'spacing':>10}  {'ramps':>7}  "
    f"{'echoes':>7}"
)
for row in spacing:
    if not row["realizable"]:
        print(f"{row['bandwidth'] / 1e3:9.0f} kHz  {'beyond the amplitude limit':>40}")
        continue
    print(
        f"{row['bandwidth'] / 1e3:9.0f} kHz  {1e3 * row['amplitude']:9.2f} mT/m  "
        f"{1e3 * row['spacing']:7.3f} ms  "
        f"{100 * row['ramps'] / row['spacing']:6.0f}%  {row['echoes']:7d}"
    )

figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.4), layout="constrained")
axis.plot(
    [row["bandwidth"] / 1e3 for row in realizable],
    [1e3 * row["spacing"] for row in realizable],
    "o-",
    lw=1.2,
    ms=5,
    label="echo spacing (ms)",
)
axis.plot(
    [row["bandwidth"] / 1e3 for row in realizable],
    [1e3 * row["amplitude"] for row in realizable],
    "s--",
    lw=1.2,
    ms=5,
    label="readout amplitude (mT/m)",
)
axis.axhline(
    1e3 * system.max_grad / 42.576e6,
    color="0.5",
    ls=":",
    lw=1.0,
    label="amplitude limit (mT/m)",
)
axis.set_xlabel("receiver bandwidth (kHz)")
axis.set_xscale("log")
axis.minorticks_off()
axis.set_xticks(BANDWIDTHS / 1e3)
axis.set_xticklabels([f"{b / 1e3:.0f}" for b in BANDWIDTHS])
figure.legend(loc="outside right upper")
# sphinx_gallery_end_ignore

# %%
# The ADC duration is inversely proportional to receiver bandwidth, but the
# echo spacing also includes gradient ramps. The ramp fraction grows as the
# dwell decreases. Beyond the feasible bandwidth range, the requested
# amplitude exceeds the system limit and event construction fails.
#
# For white receiver noise, noise standard deviation scales approximately as
# the square root of receiver bandwidth, all else being equal. Higher
# bandwidth therefore trades signal-to-noise ratio per sample for more echoes
# within TR and a shorter minimum TE.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a 2D multi-echo gradient echo with pypulseqpp: 220 mm FOV,
#    128 matrix, 5 mm slice, 20 degree sinc excitation, TR 40 ms. After
#    the excitation and the readout and phase prewinders, play a train of
#    6 readout gradients of alternating polarity at 250 kHz receiver
#    bandwidth, each with its own ADC event and no rewinder between them,
#    then a z spoiler. Check the timing. Sweep the dwell time from 16 us
#    to 2 us and report the echo spacing, the ramp fraction and the
#    number of echoes that fit in TR, stopping where the readout
#    amplitude exceeds the system limit.
