r"""
============================
2. Echo and repetition time
============================

In lesson 1 the echo time was determined by the order and duration of the
blocks. To prescribe a particular TE and TR, calculate the minimum
timing of the readout, then insert raster-aligned delays. A partial echo
shortens the minimum TE by omitting samples before the readout centre,
as in :class:`~pypulseqpp.sequences.LineReadout2D`.

**Learning objectives**

- Measure TE from the centre of the pulse to the centre of the echo, and TR
  from one excitation to the next.
- Place the rephaser right after the pulse and the prewinder right before the
  readout, with a TE wait between them, on the block-duration raster.
- Find the shortest TE and TR, and refuse a protocol that asks for less.
- Shorten TE with a partial echo.

Previous: :doc:`01_first_gradient_echo`. Next: :doc:`03_spoiling`, where you
deal with the magnetisation one repetition leaves to the next.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import MUTED, SERIES

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Events
# ------
#
# You start from the scanner, protocol and events of lesson 1.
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

FOV = 220e-3
MATRIX = 128
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 12.0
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
n_pre = n_samples // 2  # samples before the echo
gx_pre = pp.make_trapezoid(
    "x", area=-n_pre * delta_kx - 0.5 * gx.rise_time * gx.amplitude, system=system
)
gy_pre = pp.make_phase_encoding("y", FOV / MATRIX, system=system)
phase_steps = (np.arange(MATRIX) - MATRIX // 2) / (MATRIX / 2)

# %%
# Echo time definition
# --------------------
#
# The echo time runs from the centre of the excitation pulse to the centre of
# the echo, where the line crosses :math:`k_x = 0`, ``n_pre`` dwells into the
# ADC. Both centres sit
# inside blocks, so you add up what lies between them:
#
# - in the excitation block, what follows the centre of the pulse: the block's
#   duration minus the pulse's delay and its centre
#   (:func:`~pypulseqpp.calc_rf_center` gives the centre within the shape);
# - every block between the excitation and the readout;
# - in the readout block, what precedes the echo: the ADC delay and
#   ``n_pre`` dwells.
#
# Between the pulse and the readout two gradients must play: the rephaser,
# which belongs right after the pulse, and the prewinder with the phase
# encoding, which belong right before the readout. With nothing to wait, they
# share one block, as in lesson 1, and the echo time is the shortest this
# readout allows. The block lasts as long as the longer of the two, on the
# block raster:
raster = system.block_duration_raster
rf_centre = rf.delay + pp.calc_rf_center(rf)[0]
te_base = (
    pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
    - rf_centre
    + adc.delay
    + n_pre * dwell
)
pre_span = pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)
reph_span = pp.ceil_to_raster(pp.calc_duration(gz_reph), raster)
shortest_te = te_base + max(pre_span, reph_span)
print(f"shortest TE {1e3 * shortest_te:.2f} ms")

# %%
# For a longer TE, place the slice rephaser at the start of the TE delay,
# followed by the right-aligned readout and phase prephasers. If the delay
# is too short for the slice rephaser, place it in the prephaser block
# instead. In both cases the prephasers end immediately before acquisition.
#
# TR is the interval between consecutive excitations. Calculate the
# remaining delay from the actual block durations and quantize both
# timing intervals on the block-duration raster.


def timing(te, tr):
    """TE wait, prewinder block span and TR delay (s), or a ValueError."""
    extra = pp.round_to_raster(te - shortest_te, raster)
    if extra < 0:
        raise ValueError(
            f"TE {1e3 * te:.2f} ms is shorter than the minimum, "
            f"{1e3 * shortest_te:.2f} ms"
        )
    wait = extra + max(pre_span, reph_span) - pre_span
    if wait < reph_span:
        wait, span = 0.0, max(pre_span, reph_span) + extra
    else:
        span = pre_span
    played = (
        pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
        + wait
        + span
        + pp.ceil_to_raster(pp.calc_duration(gx, adc), raster)
    )
    tr_delay = pp.round_to_raster(tr - played, raster)
    if tr_delay < 0:
        raise ValueError(
            f"TR {1e3 * tr:.2f} ms is shorter than the minimum, {1e3 * played:.2f} ms"
        )
    return wait, span, tr_delay


# %%
# A sequence function should raise an informative error for an unattainable
# prescription. Pulserver uses this error when evaluating the protocol. Try
# a TE of 2 ms:
try:
    timing(2e-3, 20e-3)
except ValueError as error:
    print(error)

# %%
# Echo position
# -------------
#
# :func:`~pypulseqpp.align` sets the delays of the events of one block:
# ``right=`` ends them together. You align the prewinder and the phase
# encoding with a delay of the block's span, then drop the delay: the
# gradients now end with the block and hold it open on their own. Like every
# event, the wait, the aligned gradients and the TR delay are made once,
# before the loop.
TE = 8e-3
TR = 20e-3

wait, span, tr_delay = timing(TE, TR)
gx_pre, gy_pre = pp.align(right=[gx_pre, gy_pre, pp.make_delay(span)])[:2]
wait_te = pp.make_delay(wait) if wait else None
wait_tr = pp.make_delay(tr_delay)

seq = pp.Sequence(system)
phase_gradients = [pp.scale_grad(gy_pre, step) for step in phase_steps]
for encode in phase_gradients:
    seq.add_block(rf, gz)
    if wait:
        seq.add_block(wait_te, gz_reph)
        seq.add_block(gx_pre, encode)
    else:
        seq.add_block(gx_pre, encode, gz_reph)
    seq.add_block(gx, adc)
    seq.add_block(wait_tr)
ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.2f} s")

# %%
# The echo time is measured from the sequence itself.
# :meth:`~pypulseqpp.Sequence.calculate_kspace` integrates the gradients and
# returns, among other things, the k-space position of every ADC sample and
# the times of the excitations and of the samples. The echo is where the
# first line crosses :math:`k_x = 0`:
k_adc, _, t_excitation, _, t_adc = seq.calculate_kspace()
t_echo = np.interp(0.0, k_adc[0, :n_samples], t_adc[:n_samples])
np.testing.assert_allclose(t_echo - t_excitation[0], TE, atol=raster / 2 + 1e-9, rtol=0)
print(f"TE {1e3 * (t_echo - t_excitation[0]):.3f} ms")

# %%
# The measured TE agrees with the prescribed value within half a block raster. The diagram shows the rephaser at
# the start of the wait and the encoding right before the readout:
seq.paper_plot(tr=1)

# sphinx_gallery_start_ignore
ax = plt.gca()
ax.annotate(
    "",
    (rf_centre + TE, 1.02),
    (rf_centre, 1.02),
    xycoords=("data", "axes fraction"),
    arrowprops={"arrowstyle": "<->", "color": SERIES[0]},
)
ax.annotate(
    "TE",
    (rf_centre + TE / 2, 1.04),
    xycoords=("data", "axes fraction"),
    ha="center",
    va="bottom",
    color=SERIES[0],
)
for t in (rf_centre, rf_centre + TE):
    for axis in plt.gcf().axes:
        axis.axvline(t, color=SERIES[0], lw=0.8, ls=":")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Partial echo
# ------------
#
# The minimum TE includes the excitation tail, pre-encoding gradients and
# ADC sampling before the echo. Partial-echo readout reduces the pre-echo
# acquisition duration and the required prephaser moment.
#
# Keep the positive part of the readout extent fixed to preserve nominal
# spatial resolution. The omitted negative k-space samples require
# partial-Fourier reconstruction using conjugate symmetry and phase
# information. The specified fraction determines the number of acquired
# samples; the number after the echo remains ``n_samples // 2``.


def partial_echo_readout(fraction):
    """Readout, ADC, prewinder and samples before the echo for ``fraction``."""
    n_post = n_samples // 2
    samples = max(n_post + 1, round(fraction * n_samples))
    before = samples - n_post
    sample_time, flat_time = pp.calc_adc_timing(
        samples,
        1 / READOUT_BANDWIDTH,
        grad_raster_time=system.grad_raster_time,
        adc_raster_time=system.adc_raster_time,
        min_readout_duration=samples * delta_kx / (0.8 * system.max_grad),
    )
    readout = pp.make_trapezoid(
        "x", flat_area=samples * delta_kx, flat_time=flat_time, system=system
    )
    window = pp.make_adc(
        samples, dwell=sample_time, delay=readout.rise_time, system=system
    )
    prewinder = pp.make_trapezoid(
        "x",
        area=-before * delta_kx - 0.5 * readout.rise_time * readout.amplitude,
        system=system,
    )
    return readout, window, prewinder, before


# %%
# For each fraction, the shortest TE is the same sum as before, with the
# partial echo in place of the full one:
FRACTIONS = (1.0, 0.875, 0.75)

shortest = []
for fraction in FRACTIONS:
    readout, window, prewinder, before = partial_echo_readout(fraction)
    span = pp.ceil_to_raster(pp.calc_duration(prewinder, gy_pre), raster)
    shortest.append(
        pp.calc_duration(rf, gz)
        - rf_centre
        + max(span, reph_span)
        + window.delay
        + before * window.dwell
    )

# sphinx_gallery_start_ignore
for fraction, te in zip(FRACTIONS, shortest, strict=True):
    print(f"echo fraction {fraction:5.3f}: shortest TE {1e3 * te:.2f} ms")

figure, (trajectory_axis, te_axis) = plt.subplots(
    1, 2, figsize=(PAGE_WIDTH, 3.0), width_ratios=(1.4, 1.0), layout="constrained"
)
for i, fraction in enumerate(FRACTIONS):
    readout, window, prewinder, before = partial_echo_readout(fraction)
    k = (np.arange(window.num_samples) + 0.5 - before) / (n_samples // 2)
    trajectory_axis.plot(
        1e3 * np.arange(window.num_samples) * window.dwell,
        k,
        lw=1.4,
        color=SERIES[i],
        label=f"{fraction:.3f}",
    )
trajectory_axis.axhline(0.0, color=MUTED, lw=0.8, zorder=0)
trajectory_axis.set_xlabel("time from the first sample (ms)")
trajectory_axis.set_ylabel(r"$k_x / k_\mathrm{max}$")
te_axis.plot(FRACTIONS, 1e3 * np.array(shortest), "o-", color=SERIES[0], lw=1.2)
te_axis.set_xlabel("echo fraction")
te_axis.set_ylabel("shortest TE (ms)")
figure.legend(
    *trajectory_axis.get_legend_handles_labels(),
    title="echo fraction",
    ncols=3,
    loc="outside upper left",
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Every acquisition window has the same positive k-space extent, so all
# three have the same nominal resolution; they differ in how much of the near side they sample, and in how
# soon the echo comes. A shorter TE means less :math:`T_2^*` decay before the
# echo, and less sensitivity to off-resonance. It does not make the scan
# shorter in this example because TR is unchanged. The shipped gradient echo accepts
# fractions from 0.75 to 1, its ``partial_fourier_x``.
#
# Shipped sequence
# ----------------
#
# :class:`~pypulseqpp.sequences.LineReadout2D` places the echo the same way:
# given the excitation and the TE, it holds the TE wait with the rephaser,
# the right-aligned prewinder block and the readout. Its echo time agrees
# with yours, at the full and at a partial echo:
from pypulseqpp import sequences

for fraction, te in ((1.0, TE), (0.75, None)):
    module = sequences.LineReadout2D(
        system,
        rf,
        gz,
        gz_reph,
        fov=FOV,
        matrix=MATRIX,
        te=te,
        partial_echo=fraction,
        oversampling=OVERSAMPLING,
        readout_bandwidth_hz=READOUT_BANDWIDTH,
    )
    yours = TE if te is not None else shortest[FRACTIONS.index(fraction)]
    print(
        f"echo fraction {fraction:4.2f}: shipped TE {1e3 * module.echo_time:.2f} ms, "
        f"yours {1e3 * yours:.2f} ms"
    )

# %%
# The rasters and the echo-time arithmetic are explained in
# :doc:`/explanations/pulseq-file`.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Extend the lesson-1 gradient echo so the echo (k=0, n_pre dwells into
#    the ADC) lands at the requested TE, measured from the RF centre: a TE wait
#    block holding the slice rephaser follows the pulse, and the prewinder
#    and phase encoding are right-aligned in their own block before the
#    readout (rephaser back in that block when the wait cannot hold it).
#    Round the waits to the block raster, make every delay once, and raise
#    a ValueError naming the minimum when TE or TR is too short. Verify the
#    echo time with calculate_kspace. Add a partial echo (fraction of the
#    whole echo, n_samples//2 samples after it) and report the shortest TE
#    for fractions 1, 0.875 and 0.75; compare with LineReadout2D.
