r"""
===========================
Slice-selective excitation
===========================

Slice-selective excitation combines a frequency-selective RF pulse with a
slice-selection gradient. At a fixed slice thickness, the time-bandwidth
product (TBW) and RF duration determine the required gradient amplitude. The
Tour compares simulated slice profiles and the corresponding gradient and
peak RF amplitudes.

For nominal RF duration :math:`T` (s), slice thickness :math:`\Delta z` (m),
and gyromagnetic ratio :math:`\gamma` (Hz/T), the selection gradient
:math:`G` (T/m) satisfies approximately

.. math::

    G = \frac{\mathrm{TBW}}{\gamma\, T\, \Delta z}.

Shorter pulses require greater gradient amplitude and, for the same
normalised RF envelope and flip angle, greater peak :math:`B_1`.

**Learning objectives**

- Design a slice-selective excitation from flip angle, thickness and time-bandwidth product.
- Simulate its slice profile.
- Measure how duration and time-bandwidth product change the profile, the selection gradient and the peak :math:`B_1`.

**Prerequisites:** lessons 1 and 9 of the :doc:`course </examples/course>`.

The module concept is described in :doc:`/explanations/sequence-modules`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def profile_figure(designs, title, legend):
    """Pulse envelopes beside the slice profiles they produce."""
    figure, (envelope_axis, profile_axis) = plt.subplots(
        1, 2, figsize=(PAGE_WIDTH, 3.4), layout="constrained"
    )
    for label, design_ in designs.items():
        envelope_axis.plot(
            1e3 * design_["time"], design_["envelope"], lw=1.2, label=label
        )
        profile_axis.plot(1e3 * design_["position"], design_["profile"], lw=1.2)
    envelope_axis.set_xlabel("time (ms)")
    envelope_axis.set_ylabel("$|B_1|$ (Hz)")
    figure.legend(
        *envelope_axis.get_legend_handles_labels(),
        title=legend,
        loc="outside right upper",
    )
    profile_axis.axvspan(
        -0.5e3 * THICKNESS, 0.5e3 * THICKNESS, color="0.5", alpha=0.15, lw=0, zorder=0
    )
    profile_axis.set_xlim(-12, 12)
    profile_axis.set_xlabel("position (mm)")
    profile_axis.set_ylabel(r"$|M_{xy}|$, normalised")
    profile_axis.set_title("nominal slice in grey")
    figure.suptitle(title)
    return figure


def feasibility_figure(grid, boundary_tbw, boundary_duration):
    """The designs the gradient system admits, against the amplitude bound."""
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.8), layout="constrained")
    for entry in grid:
        axis.plot(
            entry["tbw"],
            1e3 * entry["duration"],
            "o" if entry["feasible"] else "x",
            ms=7,
            color="C0" if entry["feasible"] else "0.5",
        )
    axis.plot(
        boundary_tbw,
        1e3 * boundary_duration,
        "-",
        color="0.5",
        label=r"$T = \mathrm{TBW} / (\gamma\, \Delta z\, G_\mathrm{max})$",
    )
    axis.plot([], [], "o", color="C0", label="designed")
    axis.plot([], [], "x", color="0.5", label="rejected")
    axis.set_xlabel("time-bandwidth product")
    axis.set_ylabel("pulse duration (ms)")
    figure.legend(loc="outside right upper")
    return figure


def table(rows, first):
    """Print one line per design."""
    print(
        f"{first:>10}  {'gradient':>12}  {'transition':>12}  {'passband':>10}  "
        f"{'stopband':>10}  {'peak B1':>10}"
    )
    for row in rows:
        print(
            f"{row[first]:10.1f}  {1e3 * row['gradient']:9.2f} mT/m  "
            f"{1e3 * row['transition']:9.3f} mm  {row['passband']:10.4f}  "
            f"{row['stopband']:10.4f}  {row['peak_b1']:7.1f} Hz"
        )


# sphinx_gallery_end_ignore
import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

#: Gyromagnetic ratio of the proton (Hz/T).
GAMMA = 42.576e6

THICKNESS = 5e-3
FLIP_ANGLE_DEG = 8.0

system = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=20e-6,
    adc_raster_time=2e-6,
    block_duration_raster=20e-6,
    rf_dead_time=0.0,
    rf_ringdown_time=0.0,
    adc_dead_time=10e-6,
)

# %%
# Excitation simulation
# ---------------------
#
# The excitation module generates the RF event, selection gradient and
# slice-rephasing gradient. ``sim_rf`` computes the Bloch response versus
# frequency offset. For a constant selection gradient ``selection_amplitude``
# (Hz/m), a position ``z`` (m) corresponds to the offset
# ``selection_amplitude * z`` (Hz). This converts the frequency response into
# a slice profile.


def simulate(time_bw_product, duration_s):
    """Design one excitation and simulate the profile its pulse produces."""
    module = sequences.SpatialSelectiveExcitation(
        system,
        flip_angle_deg=FLIP_ANGLE_DEG,
        thickness_m=THICKNESS,
        duration_s=duration_s,
        time_bw_product=time_bw_product,
    )
    magnetisation, frequency = module.sim_rf()[1:3]
    profile = np.abs(magnetisation)
    return {
        "tbw": time_bw_product,
        "duration": duration_s,
        "gradient": module.selection_amplitude / GAMMA,
        "position": frequency / module.selection_amplitude,
        "profile": profile / profile.max(),
        "time": np.arange(module.rf.signal.size) * system.rf_raster_time,
        "envelope": np.abs(module.rf.signal),
        "peak_b1": float(np.abs(module.rf.signal).max()),
    }


# %%
# Transition width, passband ripple and stopband magnitude quantify the slice
# profile.


def describe(simulated):
    """Transition width, passband ripple and stopband level of a profile."""
    position, profile = simulated["position"], simulated["profile"]
    edge = position > 0
    outward, falling = position[edge], profile[edge]

    def crosses(level):
        index = int(np.argmax(falling < level))
        return np.interp(
            level,
            [falling[index], falling[index - 1]],
            [outward[index], outward[index - 1]],
        )

    passband = profile[np.abs(position) < 0.35 * THICKNESS]
    stopband = profile[np.abs(position) > 1.5 * THICKNESS]
    return {
        **simulated,
        "transition": crosses(0.1) - crosses(0.9),
        "passband": float(passband.max() - passband.min()),
        "stopband": float(stopband.max()),
    }


# %%
# The time-bandwidth product at a fixed duration
# ----------------------------------------------
#
# The duration and slice thickness are fixed at 3 ms and 5 mm. Increasing TBW
# increases RF bandwidth and gradient plateau amplitude while maintaining the
# selected slice thickness.

PRODUCTS = (2.0, 4.0, 6.0, 8.0, 12.0)

by_product = [describe(simulate(product, 3e-3)) for product in PRODUCTS]

# sphinx_gallery_start_ignore
table(by_product, "tbw")
profile_figure(
    {f"TBW {row['tbw']:.0f}": row for row in by_product},
    "3 ms pulse, 5 mm slice",
    "time-bandwidth",
)
# sphinx_gallery_end_ignore

# %%
# For these designs, increasing TBW narrows the transition region
# approximately in inverse proportion to TBW and reduces passband ripple.
# Stopband magnitude remains below 1%. Higher TBW also requires greater peak
# :math:`B_1` at fixed duration and flip angle.

# %%
# The duration at a fixed time-bandwidth product
# ----------------------------------------------
#
# Varying duration at fixed time-bandwidth product separates slice-profile
# properties from gradient amplitude and peak :math:`B_1` requirements.

DURATIONS = (1e-3, 2e-3, 3e-3, 5e-3, 8e-3)

by_duration = [describe(simulate(4.0, duration)) for duration in DURATIONS]

# sphinx_gallery_start_ignore
table(
    [{**row, "duration_ms": 1e3 * row["duration"]} for row in by_duration],
    "duration_ms",
)
profile_figure(
    {f"{1e3 * row['duration']:.0f} ms": row for row in by_duration},
    "time-bandwidth product 4, 5 mm slice",
    "duration",
)
# sphinx_gallery_end_ignore

# %%
# The profiles are nearly identical for all five durations; small differences
# in ripple reflect discretisation of the RF envelope on the fixed 2 µs RF
# raster. Both the selection gradient amplitude and peak RF amplitude vary
# approximately inversely with the RF duration.

# %%
# Gradient amplitude limit
# ------------------------
#
# The amplitude constraint is approximately :math:`T \geq
# \mathrm{TBW}/(\gamma\,\Delta z\,G_\mathrm{max})`. Below this curve, the
# requested pulse requires a selection gradient above the limit, and the
# module raises an error rather than increasing the slice thickness.

grid = []
for product in (2.0, 4.0, 6.0, 8.0, 12.0, 16.0):
    for duration in (0.3e-3, 0.5e-3, 1e-3, 2e-3, 3e-3, 5e-3):
        try:
            sequences.SpatialSelectiveExcitation(
                system,
                flip_angle_deg=FLIP_ANGLE_DEG,
                thickness_m=THICKNESS,
                duration_s=duration,
                time_bw_product=product,
            )
        except ValueError:
            feasible = False
        else:
            feasible = True
        grid.append({"tbw": product, "duration": duration, "feasible": feasible})

# sphinx_gallery_start_ignore
boundary_tbw = np.linspace(1.0, 17.0, 64)
feasibility_figure(grid, boundary_tbw, boundary_tbw / (THICKNESS * system.max_grad))
rejected = sum(not entry["feasible"] for entry in grid)
print(f"{len(grid) - rejected} of {len(grid)} designs realizable, {rejected} rejected")
# sphinx_gallery_end_ignore

# %%
# The accepted designs correspond to the region above the amplitude bound for
# this sweep. Within the studied range, slew rate mainly determines gradient
# ramp duration rather than plateau amplitude. Increasing TBW at fixed slice
# thickness sharpens the slice profile; either a longer RF pulse or a
# stronger selection gradient is required.

# %%
# Readout module
# --------------
#
# :class:`~pypulseqpp.sequences.LineReadout2D` computes Cartesian readout and
# phase-encoding gradients and sequence timing from the excitation events,
# FOV, matrix size and requested receiver bandwidth. With ``te=None``, it
# uses the minimum feasible TE. The achieved ADC sampling rate can differ
# from the requested value because of the ADC and gradient rasters.

FOV = 220e-3
MATRIX = 128

excitation = sequences.SpatialSelectiveExcitation(
    system, FLIP_ANGLE_DEG, THICKNESS, duration_s=3e-3, time_bw_product=4.0
)
readout = sequences.LineReadout2D(
    system,
    excitation.rf,
    excitation.gz,
    excitation.gz_reph,
    fov=(FOV, FOV),
    matrix=(MATRIX, MATRIX),
    te=None,
    readout_bandwidth_hz=250e3,
    spoiling_cycles=4.0,
)

print(
    f"echo time {1e3 * readout.echo_time:.3f} ms, "
    f"module {1e3 * readout.duration:.3f} ms\n"
    f"{readout.n_samples} samples at {readout.bandwidth_hz / 1e3:.1f} kHz, "
    f"echo on sample {readout.center_sample}, "
    f"line spacing {readout.delta_kx:.2f} 1/m"
)

# %%
# The ``blocks`` attribute lists tuples of events in sequence order. For this
# demonstration, the phase-encoding gradient is set to the largest
# phase-encoding moment.

seq = pp.Sequence(system=system)
for block in readout.blocks:
    seq.add_block(*block)

ok, errors = seq.check_timing()
print(f"timing {ok}, {seq.num_blocks} blocks, {1e3 * seq.duration()[0]:.3f} ms")
if not ok:
    raise RuntimeError(f"Timing check failed: {errors}")
np.testing.assert_allclose(seq.duration()[0], readout.duration)

readout.paper_plot()

# %%
# The ``partial_echo`` fraction is the acquired fraction of the full readout.
# Omitting samples before the echo reduces the minimum TE. The readout is
# recalculated independently for each fraction.

FRACTIONS = (1.0, 0.875, 0.75, 0.625, 0.5625)


def solved(partial_echo=1.0, bandwidth_hz=250e3, **prescription):
    """One readout module, solved for the shortest echo time."""
    return sequences.LineReadout2D(
        system,
        excitation.rf,
        excitation.gz,
        excitation.gz_reph,
        fov=(FOV, FOV),
        matrix=(MATRIX, MATRIX),
        te=None,
        partial_echo=partial_echo,
        readout_bandwidth_hz=bandwidth_hz,
        spoiling_cycles=4.0,
        **prescription,
    )


partial = [
    {
        "fraction": fraction,
        "module": solved(partial_echo=fraction),
    }
    for fraction in FRACTIONS
]

# sphinx_gallery_start_ignore
print(
    f"\n{'partial echo':>13}  {'samples':>8}  {'echo on':>8}  {'achieved':>12}  "
    f"{'TE':>10}  {'module':>10}"
)
for row in partial:
    module = row["module"]
    print(
        f"{row['fraction']:13.4f}  {module.n_samples:8d}  "
        f"{module.center_sample:8d}  {module.bandwidth_hz / 1e3:9.1f} kHz  "
        f"{1e3 * module.echo_time:7.3f} ms  {1e3 * module.duration:7.3f} ms"
    )

figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.2), layout="constrained")
axis.plot(
    [row["fraction"] for row in partial],
    [1e3 * row["module"].echo_time for row in partial],
    "o-",
    lw=1.2,
    ms=5,
    label="shortest echo time",
)
axis.plot(
    [row["fraction"] for row in partial],
    [1e3 * row["module"].duration for row in partial],
    "s--",
    lw=1.2,
    ms=5,
    label="module duration",
)
axis.set_xlabel("fraction of the echo acquired")
axis.set_ylabel("time (ms)")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The echo sample index and minimum TE decrease as the partial-echo fraction
# decreases. The acquisition duration must fit the gradient raster, and the
# dwell must fit the ADC raster. The combination of sample count and these
# two constraints can prevent the requested 250 kHz sampling rate: the
# 80-sample case admits it, whereas adjacent cases use 100 kHz. The module
# therefore reports the achieved rate.
#
# Monopolar and bipolar echo trains can be configured with ``n_echoes`` and
# ``flyback``; see :doc:`/generated/gallery/02-tours/04_multi_echo` and
# :doc:`/generated/gallery/02-tours/03_epi`.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Using pypulseqpp sequence modules on a scanner with 40 mT/m and
#    150 T/m/s, design 8 degree slice-selective excitations of a 5 mm
#    slice with SpatialSelectiveExcitation. Simulate the slice profile
#    with sim_rf and report the transition width, passband ripple,
#    stopband level, selection gradient and peak B1, for time-bandwidth
#    products 2 to 12 at 3 ms and for durations 1 to 8 ms at a
#    time-bandwidth product of 4. Map which (product, duration) pairs
#    the amplitude limit admits. Then add a LineReadout2D for a 220 mm
#    FOV, 128x128 matrix at 250 kHz with the shortest TE, check the
#    timing, and tabulate the shortest TE for partial-echo fractions
#    1 to 0.5625.
