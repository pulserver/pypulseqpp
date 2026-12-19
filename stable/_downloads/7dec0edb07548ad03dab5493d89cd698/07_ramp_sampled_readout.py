r"""
====================
Ramp-sampled readout
====================

Sampling during the rising and falling ramps of a Cartesian readout reduces
the plateau duration needed to cover a given k-space extent. At constant ADC
dwell, however, the sampling locations no longer form a uniform grid. This
Tour implements ramp sampling in a custom Cartesian readout module, compares
gradient lobe durations with flat-top sampling and measures the spacing and
extent of the ADC locations.

**Learning objectives**

- Write a Cartesian readout module that samples through the ramps.
- Compare its duration with the flat-top design.
- Measure the uneven sample spacing from the k-space analysis.

**Prerequisites:** lessons 9 and 10 of the :doc:`course </examples/course>`.

The module interface, and the events a module publishes, are described in
:doc:`/explanations/sequence-modules`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def sampling_figure(k_read, spacing, nyquist):
    """Sample positions along the read axis, and the spacing between them."""
    figure, (position_axis, spacing_axis) = plt.subplots(
        1, 2, figsize=(PAGE_WIDTH, 3.4)
    )
    position_axis.plot(k_read * 1e-3, lw=1.2)
    position_axis.set_xlabel("sample")
    position_axis.set_ylabel("$k_x$ (1/mm)")
    spacing_axis.plot(k_read[:-1] * 1e-3, spacing / nyquist, lw=1.2)
    spacing_axis.axhline(1.0, color="0.55", ls="--", lw=1.0)
    spacing_axis.set_xlabel("$k_x$ (1/mm)")
    spacing_axis.set_ylabel(r"$\Delta k_x$ / (1/FOV)")
    spacing_axis.set_title("Nyquist spacing dashed")
    spacing_axis.set_ylim(0.0, 1.15)
    figure.tight_layout()
    return figure


# sphinx_gallery_end_ignore

# %%
# Ramp sampling
# -------------
#
# A Cartesian readout for an :math:`N`-point matrix over a field of view (m)
# requires a sampled k-space extent of approximately :math:`N/\mathrm{FOV}`
# (1/m). Flat-top acquisition requires the plateau to cover that extent. Ramp
# sampling can include the gradient moments accrued during the ramps,
# reducing the required plateau duration. The ADC locations are nonuniform
# because gradient amplitude varies during the ramps; reconstruction must
# account for the actual sample locations.
#
# Readout module
# --------------
#
# The custom :class:`~pypulseqpp.sequences.SequenceModule` implements
# ``init_module``, constructs ``self.seq`` and sets the echo centre
# ``self.center`` relative to the module start. The public event attributes
# are available to the scan loop. The readout prewinder has minus half the
# total gradient area, so the echo occurs at the middle of the symmetric
# readout lobe. The ADC window is centred and excludes the specified ADC dead
# times.

import math

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences


class RampSampledLineReadout(sequences.SequenceModule):
    """Cartesian line readout acquired across the whole readout lobe.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    rf : RfEvent
        The pulse that opens the repetition.
    gz : GradEvent, optional
        Its selection gradient, played in the same block.
    gz_reph : GradEvent, optional
        Its rephaser, played in the prewinder block.
    fov : float
        Isotropic in-plane field of view (m).
    matrix : int
        Isotropic in-plane matrix size.
    readout_bandwidth_hz : float, optional
        Requested ADC sampling rate (Hz). ``bandwidth_hz`` reports the rate
        the ADC raster admits.
    spoiling_cycles : float, optional
        Dephasing left on the read axis at the end of the repetition, in
        cycles across one voxel.

    Attributes
    ----------
    gx_pre : TrapEvent
        Readout prephaser, half the area of the lobe.
    gy_pre : TrapEvent
        Phase encode at its largest step, for the loop to scale.
    gx : TrapEvent
        Readout lobe, sampled from ramp to ramp.
    adc : AdcEvent
        The acquisition window, centred on the lobe.
    gx_spoil : TrapEvent
        Rewinds the second half of the line and adds the spoiling.
    gy_rew : TrapEvent
        The negated phase encode, scaled by the loop alongside ``gy_pre``.
    echo_time : float
        From the RF isodelay to the echo (s).
    center_sample : int
        Index of the sample at the echo.
    bandwidth_hz : float
        Achieved ADC sampling rate (Hz).
    """

    def init_module(
        self,
        system: pp.Opts,
        rf,
        gz=None,
        gz_reph=None,
        *,
        fov: float,
        matrix: int,
        readout_bandwidth_hz: float = 500e3,
        spoiling_cycles: float = 4.0,
    ) -> None:
        gx = pp.make_trapezoid("x", area=matrix / fov, system=system)
        span = pp.calc_duration(gx)

        dwell = (
            math.floor(1.0 / readout_bandwidth_hz / system.adc_raster_time)
            * system.adc_raster_time
        )
        # The window is centred on the lobe and clears the ADC dead time at
        # both ends, so the echo falls between two samples of it.
        divisor = int(system.adc_samples_divisor)
        usable = span - 2 * system.adc_dead_time
        n_samples = int(usable / dwell + 1e-9) // divisor * divisor
        adc = pp.make_adc(
            num_samples=n_samples,
            dwell=dwell,
            delay=pp.round_to_raster(
                0.5 * (span - n_samples * dwell), system.adc_raster_time
            ),
            system=system,
        )

        gx_pre = pp.make_trapezoid("x", area=-0.5 * gx.area, system=system)
        gy_pre = pp.make_trapezoid("y", area=0.5 * matrix / fov, system=system)
        gy_rew = pp.scale_grad(gy_pre, -1.0)
        gx_spoil = pp.make_trapezoid(
            "x", area=-0.5 * gx.area + spoiling_cycles * matrix / fov, system=system
        )

        self.seq = pp.Sequence(system)
        self.seq.add_block(*filter(None, (rf, gz)))
        self.seq.add_block(*filter(None, (gx_pre, gy_pre, gz_reph)))
        self.seq.add_block(gx, adc)
        self.seq.add_block(gx_spoil, gy_rew)

        rf_center = float(rf.delay) + float(rf.center)
        self.echo_time = (
            pp.calc_duration(*filter(None, (rf, gz)))
            - rf_center
            + pp.calc_duration(*filter(None, (gx_pre, gy_pre, gz_reph)))
            + 0.5 * span
        )
        self.center = rf_center + self.echo_time
        self.center_sample = round((0.5 * span - adc.delay) / dwell)
        self.bandwidth_hz = 1.0 / dwell


# %%
# Readout duration
# ----------------
#
# The ramp-sampled gradient covers the nominal k-space extent in its plateau
# and ramps together, whereas the flat-top gradient must cover the extent
# during its plateau. The ADC dead times mean the actual sampled extent is
# slightly smaller than the full lobe area for the ramp-sampled design.
# Compare both lobes at the same gradient amplitude for a nominal 192-point
# line over a 220 mm FOV.

system = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=20e-6,
    adc_raster_time=2e-6,
    block_duration_raster=20e-6,
    rf_dead_time=100e-6,
    rf_ringdown_time=30e-6,
    adc_dead_time=10e-6,
)

FOV = 220e-3
MATRIX = 192

ramp_sampled = pp.make_trapezoid("x", area=MATRIX / FOV, system=system)
flat_topped = pp.make_trapezoid(
    "x",
    amplitude=ramp_sampled.amplitude,
    flat_time=pp.round_to_raster(
        MATRIX / FOV / ramp_sampled.amplitude, system.grad_raster_time
    ),
    system=system,
)
for name, lobe in (("ramp-sampled", ramp_sampled), ("flat top only", flat_topped)):
    print(
        f"{name:14} lobe {pp.calc_duration(lobe) * 1e6:6.0f} us, "
        f"flat {lobe.flat_time * 1e6:6.0f} us, amplitude "
        f"{lobe.amplitude / system.gamma * 1e3:5.1f} mT/m"
    )

# %%
# Repetition
# ----------
#
# The module uses the excitation RF event, slice-selection gradient and
# slice-rephasing gradient. The output reports the achieved ADC sampling
# rate, sample count and echo time.

excitation = sequences.SpatialSelectiveExcitation(
    system, flip_angle_deg=12.0, thickness_m=5e-3, duration_s=3e-3
)
readout = RampSampledLineReadout(
    system,
    excitation.rf,
    excitation.gz,
    excitation.gz_reph,
    fov=FOV,
    matrix=MATRIX,
)

print("events:", ", ".join(sorted(vars(readout.events))))
print(
    f"{int(readout.adc.num_samples)} samples at {readout.bandwidth_hz * 1e-3:.0f} kHz, "
    f"echo at sample {readout.center_sample}"
)
print(
    f"TE {readout.echo_time * 1e3:.3f} ms over a {readout.duration * 1e3:.3f} ms "
    "repetition"
)

# %%
# Sample spacing along the line
# -----------------------------
#
# The module's k-space analysis gives the actual ADC sampling locations in
# logical readout coordinates. Along the ramps, the reduced gradient
# amplitude produces smaller k-space intervals than on the plateau. The
# maximum interval is compared with the nominal Nyquist interval
# :math:`1/\mathrm{FOV}`; reconstruction requires nonuniform sampling support
# or regridding.

k_adc = readout.calculate_kspace()[0]
k_read = k_adc[0]
spacing = np.diff(k_read)
print(
    f"k spacing from {spacing.min():.2f} to {spacing.max():.2f} 1/m, "
    f"Nyquist {1 / FOV:.2f} 1/m"
)

# sphinx_gallery_start_ignore
sampling_figure(k_read, spacing, 1 / FOV)
# sphinx_gallery_end_ignore

# %%
# Scan loop
# ---------
#
# Each repetition uses a phase-encode prewinder and corresponding rewinder
# with the prescribed ky moment. The readout gradient and ADC are unchanged
# across lines.

seq = pp.Sequence(system=system)
scales = (np.arange(MATRIX) - MATRIX // 2) / (MATRIX / 2)
encodes = [pp.scale_grad(readout.gy_pre, scale) for scale in scales]
rewinds = [pp.scale_grad(readout.gy_rew, scale) for scale in scales]
labels = [pp.make_label("LIN", "SET", line) for line in range(MATRIX)]
for encode, rewind, label in zip(encodes, rewinds, labels, strict=True):
    seq.add_block(excitation.rf, excitation.gz, label)
    seq.add_block(readout.gx_pre, encode, excitation.gz_reph)
    seq.add_block(readout.gx, readout.adc)
    seq.add_block(readout.gx_spoil, rewind)

print(
    f"{seq.num_blocks} blocks, {seq.duration()[0]:.2f} s, timing {seq.check_timing()[0]}"
)

# %%
# One repetition illustrates the positions of the ADC event, readout gradient
# and phase-encoding gradients.

seq.paper_plot(tr=1)

# %%
# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a pypulseqpp SequenceModule RampSampledLineReadout(system, rf,
#    gz, gz_reph, fov, matrix, readout_bandwidth_hz=500e3,
#    spoiling_cycles=4): a Cartesian line readout whose readout lobe has
#    area matrix/fov and whose ADC window is centred on the whole lobe,
#    ramps included, at a dwell on the ADC raster and clear of the ADC
#    dead time. The prephaser has half the lobe's area; publish gx_pre,
#    gy_pre, gx, adc, gx_spoil and gy_rew, and set center to the echo.
#    For 40 mT/m, 150 T/m/s, 220 mm and 192 points, compare the lobe
#    with a flat-top lobe of the same amplitude, read the sample
#    spacing from calculate_kspace against 1/FOV, and play it over 192
#    phase encodes with a LIN label and check the timing.
