r"""
=======================
Twisting radial readout
=======================

Radial sampling is dense near the k-space origin and sparse at large radii.
For :math:`N` uniformly rotated centre-out interleaves, the approximate
tangential spacing at radius :math:`k` (1/m) is :math:`2\pi k/N`. The
transition radius at which this equals the Nyquist spacing for the FOV (m)
is

.. math::

    k_t = \frac{N}{2\pi\,\mathrm{FOV}}.

Beyond this radius, a twisting radial line [JNM92]_ increases its azimuth to
maintain approximately Nyquist perpendicular separation from neighbouring
interleaves. The Tour designs this trajectory and uses it in a custom
non-Cartesian readout module, compares it with a constant-density spiral at
the same FOV and matrix size, and plots the rotated ADC trajectories.

**Learning objectives**

- State an interleaf as a k-space path and turn it into a gradient with the time-optimal solver.
- Keep the spacing between interleaves at the Nyquist limit beyond the transition radius.
- Compare the twisting radial readout with a constant-density spiral.

**Prerequisites:** lessons 5 and 10 of the :doc:`course </examples/course>`.

The module interface, and the events a module publishes, are described in
:doc:`/explanations/sequence-modules`.
"""

# %%
# k-space path
# ------------
#
# A polyline specifies the k-space geometry in logical coordinates (1/m).
# Beyond the transition radius, the azimuth derivative is chosen to maintain
# the spacing perpendicular to the trajectory. The path samples do not
# prescribe any timing.

import math

import numpy as np
from scipy.integrate import cumulative_trapezoid

import pypulseqpp as pp
from pypulseqpp import sequences


def twirl_path(fov: float, matrix: int, interleaves: int, samples: int = 2048):
    """Return the ``(samples, 2)`` k-space path of one interleaf, in 1/m."""
    radius = np.linspace(0.0, matrix / (2 * fov), samples)
    transition = interleaves / (2 * np.pi * fov)
    twisting = radius > transition
    slope = np.zeros_like(radius)
    slope[twisting] = (
        np.sqrt((2 * np.pi * fov * radius[twisting] / interleaves) ** 2 - 1.0)
        / radius[twisting]
    )
    angle = cumulative_trapezoid(slope, radius, initial=0.0)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


# %%
# Interleaf
# ---------
#
# The ADC sampling rate and FOV constrain the gradient vector magnitude to at
# most ``readout_bandwidth_hz / fov`` (Hz/m).
# :func:`~pypulseqpp.traj_to_grad` solves the path using this limit and the
# derated gradient and slew limits. The ADC sample count is determined
# separately from the achieved duration, dwell and ADC dead time, so it does
# not change the FOV or the path geometry. The readout starts and ends at
# zero gradient amplitude; a separate moment-balanced rewinder returns
# k-space to the origin.


def twirl_interleaf(
    system: pp.Opts,
    fov: float,
    matrix: int,
    interleaves: int,
    *,
    readout_bandwidth_hz: float = 250e3,
):
    """Design a twisting radial interleaf with separate ADC and geometry parameters."""
    path = twirl_path(fov, matrix, interleaves)
    limits = pp.apply_system_derates(system)
    dwell = max(
        system.adc_raster_time,
        math.floor(1.0 / readout_bandwidth_hz / system.adc_raster_time + 1e-12)
        * system.adc_raster_time,
    )
    limits.max_grad = min(limits.max_grad, 1.0 / (dwell * fov))
    waveform, _ = pp.traj_to_grad(path.T, system=limits)
    gradients = tuple(
        pp.make_arbitrary_grad(channel, values, first=0.0, last=0.0, system=limits)
        for channel, values in zip(("x", "y"), waveform[:2], strict=True)
    )
    span = pp.calc_duration(*gradients)
    divisor = int(system.adc_samples_divisor)
    samples = math.floor((span - 2 * system.adc_dead_time) / dwell + 1e-9)
    samples = samples // divisor * divisor
    adc = pp.make_adc(
        num_samples=samples, dwell=dwell, delay=system.adc_dead_time, system=system
    )
    # The two rewinders can be played concurrently; design each with a
    # conservative vector margin.
    rewind_limits = pp.apply_system_derates(system)
    rewind_limits.max_grad /= np.sqrt(2.0)
    rewind_limits.max_slew /= np.sqrt(2.0)
    rewinders = tuple(
        pp.make_extended_trapezoid_area(
            channel=g.channel,
            area=-g.area,
            grad_start=0.0,
            grad_end=0.0,
            system=rewind_limits,
        )[0]
        for g in gradients
    )
    return sequences.NonCartesianGradient(
        system=limits,
        gradients=gradients,
        adc=adc,
        trajectory=path,
        rewinders=rewinders,
        design_interleaves=interleaves,
    )


# %%
# Readout module
# --------------
#
# :class:`~pypulseqpp.sequences.NonCartesianReadout` integrates the
# trajectory and its rewinders with the excitation events, solves the minimum
# feasible TE and TR and adds the requested spoiler. A subclass defines the
# trajectory in ``init_module`` and delegates the repetition timing to the
# base class.


class TwirlReadout2D(sequences.NonCartesianReadout):
    """One twisting radial interleaf in a plane.

    Parameters
    ----------
    fov : float
        Isotropic in-plane field of view (m).
    matrix : int
        In-plane matrix size.
    interleaves : int
        Number of interleaves that sets the pitch and the transition
        radius. The loop may acquire any number of rotated copies.
    readout_bandwidth_hz : float, optional
        Requested ADC sampling rate (Hz).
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
        interleaves: int,
        readout_bandwidth_hz: float = 250e3,
        **kwargs,
    ) -> None:
        trajectory = twirl_interleaf(
            system,
            fov,
            matrix,
            interleaves,
            readout_bandwidth_hz=readout_bandwidth_hz,
        )
        super().init_module(system, rf, gz, gz_reph, trajectory=trajectory, **kwargs)


# %%
# Readout duration against a spiral
# ---------------------------------
#
# The comparison uses identical in-plane FOV and matrix size, interleaf
# count, requested receiver bandwidth, and gradient system. A twisting radial
# line starts radially and then departs from the spoke to maintain the target
# interleaf separation. The constant-density spiral starts winding at the
# centre.
#
# The readout durations are comparable for this prescription; the twisting
# radial line does not shorten the ADC interval in this comparison.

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
MATRIX = 128
INTERLEAVES = 16

interleaf = twirl_interleaf(system, FOV, MATRIX, INTERLEAVES)
spiral = sequences.Spiral(
    system,
    FOV,
    MATRIX,
    design_interleaves=INTERLEAVES,
    readout_bandwidth_hz=250e3,
)
for name, shape in (("twisting radial", interleaf), ("spiral", spiral)):
    print(
        f"{name:16} {shape.n_samples:5d} samples, readout "
        f"{shape.read_duration * 1e3:5.2f} ms, interleaf "
        f"{shape.duration * 1e3:5.2f} ms"
    )
print(
    f"transition radius {INTERLEAVES / (2 * np.pi * FOV):.1f} of "
    f"{MATRIX / (2 * FOV):.1f} 1/m"
)

# %%
# Repetition
# ----------

excitation = sequences.SpatialSelectiveExcitation(
    system, flip_angle_deg=15.0, thickness_m=5e-3, duration_s=3e-3
)
readout = TwirlReadout2D(
    system,
    excitation.rf,
    excitation.gz,
    excitation.gz_reph,
    fov=FOV,
    matrix=MATRIX,
    interleaves=INTERLEAVES,
    te=None,
    tr=None,
    spoiling_cycles=4.0,
)
print("events:", ", ".join(sorted(vars(readout.events))))
print(
    f"TE {readout.echo_time * 1e3:.3f} ms over a {readout.duration * 1e3:.3f} ms "
    "repetition"
)

seq = pp.Sequence(system=system)
for block in readout.blocks:
    seq.add_block(*block)
seq.paper_plot(tr=1)

# %%
# Scan loop
# ---------
#
# The scan loop acquires evenly spaced rotation angles. A rotation extension
# is applied only to the non-Cartesian encoding block, which contains the
# in-plane readout and rewinder; the excitation and the separate fixed-axis
# spoiler are not rotated. Encoding waveforms are computed once and reused.

angles = 2 * np.pi * np.arange(INTERLEAVES) / INTERLEAVES
rotations = [pp.make_rotation(float(angle)) for angle in angles]
labels = [pp.make_label("LIN", "SET", shot) for shot in range(INTERLEAVES)]
blocks = readout.blocks
encoding = [
    any(event is readout.gx or event is readout.gy for event in block)
    for block in blocks[1:]
]
if sum(encoding) != 1:
    raise RuntimeError("Expected one non-Cartesian encoding block per repetition")

scan = pp.Sequence(system=system)
for label, rotation in zip(labels, rotations, strict=True):
    scan.add_block(excitation.rf, excitation.gz, label)
    for block, rotate in zip(blocks[1:], encoding, strict=True):
        if rotate:
            scan.add_block(*block, rotation)
        else:
            scan.add_block(*block)

print(
    f"{scan.num_blocks} blocks, {scan.duration()[0] * 1e3:.1f} ms, "
    f"timing {scan.check_timing()[0]}"
)
ok, errors = scan.check_timing()
if not ok:
    raise RuntimeError(f"Timing check failed: {errors}")

# %%
# The ADC sampling locations from the completed scan illustrate the rotated
# interleaves.

k_adc = scan.calculate_kspace()[0].reshape(3, INTERLEAVES, readout.n_samples)
step = np.linalg.norm(np.diff(k_adc[:2], axis=-1), axis=0).max()
print(f"maximum ADC spacing {step:.4f} 1/m; Nyquist {1 / FOV:.4f} 1/m")
if step > (1 / FOV) * 1.001:
    raise RuntimeError("ADC spacing exceeds the prescribed Nyquist spacing")
np.testing.assert_allclose(k_adc[2], 0.0, atol=1e-6)
pp.plot.plot_kspace(scan, plane="xy")

# %%
# References
# ----------
#
# .. [JNM92] Jackson JI, Nishimura DG, Macovski A. Twisting radial lines with
#    application to robust magnetic resonance imaging of irregular flow.
#    *Magnetic Resonance in Medicine*. 1992;28(2):251-263.
#    https://doi.org/10.1002/mrm.1910280209

# %%
# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a pypulseqpp readout module TwirlReadout2D, a subclass of
#    sequences.NonCartesianReadout, for a 220 mm FOV, a 128 matrix and
#    16 interleaves. The interleaf is a twisting radial line: radial up
#    to the transition radius N/(2 pi FOV), then azimuth advancing so
#    that neighbouring interleaves stay approximately 1/FOV apart.
#    Solve the path with traj_to_grad, limiting the vector gradient
#    amplitude for a 250 kHz sampling rate and the prescribed FOV.
#    Choose the ADC sample count independently of matrix size. Compare its readout
#    duration with sequences.Spiral for the same interleaf count on
#    40 mT/m and 150 T/m/s. Play 16 shots after a 15 degree, 5 mm
#    slice excitation, using make_rotation only on the encoding
#    block and leaving the spoiler fixed. Label LIN, check timing and
#    plot the k-space trajectory.
