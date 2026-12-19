r"""
==============
Spiral readout
==============

The amplitude and slew-rate limits of a gradient system constrain the
duration of a spiral interleaf. Receiver bandwidth imposes an additional
amplitude constraint: at dwell time :math:`\Delta t` (s), the maximum
k-space sample spacing for an isotropic FOV (m) is :math:`1/\mathrm{FOV}`
(1/m). With gyromagnetic ratio :math:`\gamma` (Hz/T), the corresponding
gradient amplitude limit (T/m) is

.. math::

    G_\mathrm{bw} = \frac{1}{\gamma\, \Delta t\, \mathrm{FOV}}.

This Tour uses :class:`~pypulseqpp.sequences.SpiralReadout2D` to compare
readout duration across slew-rate limits and requested ADC sampling rates.
It also examines how the number of interleaves changes the readout duration
per shot and the total duration for complete coverage.

**Learning objectives**

- Design spiral arms with the spiral readout module.
- Identify the three limits on the traversal: amplitude, slew rate and sampling.
- Read which limit binds along an arm.

**Prerequisites:** lessons 5 and 9 of the :doc:`course </examples/course>`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column

REGIME_LABEL = {
    "slew": "slew-limited",
    "bandwidth": "at the receiver cap",
    "amplitude": "at the amplitude cap",
}
REGIME_COLOUR = {
    "slew": "C0",
    "bandwidth": "C7",
    "amplitude": "C2",
}


def duration_figure(grid):
    """Readout duration against the slew limit, one line per sampling rate."""
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 4.0), layout="constrained")
    for rate, rows in grid.items():
        slews = [row["slew_limit"] for row in rows]
        axis.plot(
            slews,
            [1e3 * row["readout"] for row in rows],
            "-",
            color="0.55",
            zorder=1,
        )
        for row in rows:
            axis.plot(
                row["slew_limit"],
                1e3 * row["readout"],
                "o",
                ms=7,
                color=REGIME_COLOUR[row["regime"]],
                zorder=2,
            )
        axis.annotate(
            f"{rate / 1e3:.0f} kHz",
            (slews[-1], 1e3 * rows[-1]["readout"]),
            textcoords="offset points",
            xytext=(8, -3),
        )
    for regime, colour in REGIME_COLOUR.items():
        axis.plot([], [], "o", color=colour, label=REGIME_LABEL[regime])
    axis.set_xlabel("slew limit (T/m/s)")
    axis.set_ylabel("readout duration (ms)")
    axis.set_ylim(bottom=0)
    axis.margins(x=0.16)
    figure.legend(loc="outside right upper")
    return figure


def waveform_figure(panels):
    """Amplitude and slew along the arm, against the ceilings that bound them."""
    figure, axes = plt.subplots(
        2, len(panels), figsize=(PAGE_WIDTH, 5.0), sharex="col", squeeze=False
    )
    for column, (name, arm) in enumerate(panels.items()):
        top, bottom = axes[0][column], axes[1][column]
        top.plot(1e3 * arm["time"], 1e3 * arm["magnitude"], color="C0")
        top.axhline(1e3 * arm["ceiling_bw"], color="C7", ls="--", lw=1.0)
        top.axhline(1e3 * arm["ceiling_grad"], color="C2", ls="--", lw=1.0)
        top.set_title(name)
        top.set_ylim(0, 1e3 * 1.15 * arm["ceiling_grad"])
        bottom.plot(1e3 * arm["time"][:-1], arm["slew"], color="C0")
        bottom.axhline(arm["ceiling_slew"], color="0.55", ls="--", lw=1.0)
        bottom.set_ylim(0, 1.15 * arm["ceiling_slew"])
        bottom.set_xlabel("time from the start of the arm (ms)")
    axes[0][0].set_ylabel("|G| (mT/m)")
    axes[1][0].set_ylabel("|dG/dt| (T/m/s)")
    figure.tight_layout()
    return figure


def interleaf_figure(rows):
    """Arm duration and repetition content against the number of interleaves."""
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.6))
    arms = [row["interleaves"] for row in rows]
    axis.plot(arms, [1e3 * row["readout"] for row in rows], "o-", color="C0")
    axis.set_xlabel("interleaves")
    axis.set_ylabel("readout duration (ms)", color="C0")
    axis.set_yscale("log")
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.set_xticks(arms)
    axis.set_xticklabels([str(n) for n in arms])
    second = axis.twinx()
    second.plot(arms, [row["scan"] for row in rows], "s-", color="C7")
    second.set_ylabel("time for a full set of arms (s)", color="C7")
    figure.tight_layout()
    return figure


def grid_table(grid):
    """Print the readout duration and binding ceiling of every design."""
    rates = list(grid)
    print(f"{'slew':>6}" + "".join(f"{rate / 1e3:>12.0f} kHz" for rate in rates))
    for index in range(len(grid[rates[0]])):
        row = f"{grid[rates[0]][index]['slew_limit']:6.0f}"
        for rate in rates:
            entry = grid[rate][index]
            row += f"{1e3 * entry['readout']:9.2f} ms {entry['regime'][:4]:>4}"
        print(row)


# sphinx_gallery_end_ignore

#: Gyromagnetic ratio of the proton (Hz/T).
GAMMA = 42.576e6

FOV = 220e-3
MATRIX = 128
MAX_GRAD_MT_M = 40.0

# %%
# Arm design
# ----------
#
# The readout module designs the waveform for one interleaf.
# ``design_interleaves`` specifies the pitch required for the intended number
# of rotated interleaves; the acquisition loop independently determines the
# number actually acquired. The illustrative system uses 2 µs RF and ADC
# rasters and 20 µs gradient and block rasters.
import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences


def spiral_arm(max_slew, sampling_rate_hz, interleaves=16):
    """One spiral arm designed at the given slew limit and sampling rate."""
    system = pp.Opts(
        max_grad=MAX_GRAD_MT_M,
        grad_unit="mT/m",
        max_slew=max_slew,
        slew_unit="T/m/s",
        rf_raster_time=2e-6,
        grad_raster_time=20e-6,
        adc_raster_time=2e-6,
        block_duration_raster=20e-6,
        rf_dead_time=100e-6,
        rf_ringdown_time=30e-6,
        adc_dead_time=10e-6,
    )
    excitation = sequences.SpatialSelectiveExcitation(
        system, flip_angle_deg=15.0, thickness_m=5e-3, duration_s=3e-3
    )
    # Compare the waveform with the limits used by the design.
    return pp.apply_system_derates(system), sequences.SpiralReadout2D(
        system,
        excitation.rf,
        excitation.gz,
        excitation.gz_reph,
        fov=FOV,
        matrix=MATRIX,
        design_interleaves=interleaves,
        readout_bandwidth_hz=sampling_rate_hz,
    )


# %%
# Gradient amplitude and slew rate are evaluated using the two-dimensional
# vector magnitude of the readout-only waveform, excluding the rewinder and
# other repetition events. Sample times correspond to the gradient raster
# centres. The analysis uses the achieved ADC dwell, which may differ from
# the requested value.


def measure(system, arm):
    """Duration, waveform and the ceilings the design was bounded by."""
    trajectory = arm.trajectory
    x = np.asarray(trajectory.gx.waveform)
    y = np.asarray(trajectory.gy.waveform)
    times = np.asarray(trajectory.gx.tt)
    raster = float(times[1] - times[0])
    return {
        "readout": arm.n_samples / arm.bandwidth_hz,
        "time": times - times[0],
        "magnitude": np.hypot(x, y) / GAMMA,
        "slew": np.hypot(np.diff(x), np.diff(y)) / GAMMA / raster,
        "ceiling_grad": system.max_grad / GAMMA,
        "ceiling_slew": system.max_slew / GAMMA,
        "ceiling_bw": arm.bandwidth_hz / (GAMMA * FOV),
    }


def limiting_ceiling(measured, tolerance=0.02):
    """Which ceiling caps the arm's amplitude, or ``'slew'`` if none of them does.

    Classify from the maximum sampled vector amplitude. Reaching the slew
    limit locally does not exclude reaching an amplitude limit elsewhere.
    """
    cap = min(measured["ceiling_grad"], measured["ceiling_bw"])
    if measured["magnitude"].max() < (1.0 - tolerance) * cap:
        return "slew"
    return (
        "bandwidth"
        if measured["ceiling_bw"] < measured["ceiling_grad"]
        else "amplitude"
    )


# %%
# Design space
# ------------
#
# The slew-rate limit and requested ADC sampling rate vary independently. At
# low rates, the receiver-based gradient amplitude limit can be more
# restrictive than the hardware amplitude limit. The requested 600 kHz rate
# exceeds the 500 kHz maximum on the 2 µs ADC raster.

SLEWS = (40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0, 210.0)
RATES = (100e3, 250e3, 600e3)

grid = {}
for rate in RATES:
    grid[rate] = []
    for slew in SLEWS:
        system, arm = spiral_arm(slew, rate)
        measured = measure(system, arm)
        grid[rate].append(
            {"slew_limit": slew, "regime": limiting_ceiling(measured), **measured}
        )

# sphinx_gallery_start_ignore
grid_table(grid)
duration_figure(grid)
# sphinx_gallery_end_ignore

# %%
# A low ADC sampling rate imposes a low gradient amplitude limit, so
# increased slew rate may reduce only the duration of the initial turns of
# the spiral. At higher sampling rates, the hardware amplitude and slew-rate
# limits have a larger effect. Even at constant gradient magnitude, changing
# gradient direction requires nonzero slew; the higher curvature near the
# origin increases that requirement.

# %%
# Waveform regimes
# ----------------
#
# The example plots gradient amplitude and slew magnitude for three
# representative designs, together with the corresponding limits.

# sphinx_gallery_start_ignore
waveform_figure(
    {
        "slew-limited": measure(*spiral_arm(60.0, 250e3)),
        "receiver cap": measure(*spiral_arm(210.0, 250e3)),
        "amplitude cap": measure(*spiral_arm(210.0, 600e3)),
    }
)
# sphinx_gallery_end_ignore

# %%
# The amplitude reaches its limiting value only in part of the readout for
# some designs. A high slew rate near the centre is required by the curvature
# of the path, even if a gradient amplitude constraint becomes dominant
# later. The figure compares amplitudes and slew rates with the system limits
# after the package's design derates and the receiver-based limit.

# %%
# Interleaf count and readout duration
# ------------------------------------
#
# For complete coverage of the same k-space extent, a higher interleaf count
# permits a wider spiral pitch and shorter readouts. The total duration is
# computed for one repetition per interleaf.

interleaves = []
for count in (4, 8, 16, 32, 48):
    system, arm = spiral_arm(150.0, 250e3, interleaves=count)
    interleaves.append(
        {
            "interleaves": count,
            "readout": arm.n_samples / arm.bandwidth_hz,
            "scan": count * arm.duration,
        }
    )

# sphinx_gallery_start_ignore
print(f"\n{'arms':>6}  {'readout':>11}  {'per arm':>11}  {'full set':>11}")
for row in interleaves:
    count = row["interleaves"]
    print(
        f"{count:6d}  {1e3 * row['readout']:8.2f} ms  "
        f"{1e3 * row['scan'] / count:8.2f} ms  {row['scan']:8.3f} s"
    )
interleaf_figure(interleaves)
# sphinx_gallery_end_ignore

# %%
# Increasing the interleaf count reduces the readout duration, which limits
# the time available for off-resonance phase accrual and :math:`T_2^*` decay
# during acquisition. The total duration for all interleaves increases
# because excitation and other non-acquisition intervals are repeated more
# frequently.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    With pypulseqpp, design a 2D spiral arm for a 220 mm FOV and a 128
#    matrix on a 40 mT/m system: a 15 degree SpatialSelectiveExcitation
#    of 5 mm thickness and 3 ms duration followed by SpiralReadout2D with design_interleaves=16.
#    Measure the vector amplitude and slew rate of the arm's waveform
#    against the derated limits and the receiver cap 1 / (gamma * dwell
#    * FOV). Sweep the slew limit from 40 to 210 T/m/s at 100, 250 and
#    600 kHz sampling and report which limit binds. Then sweep the
#    design interleaves from 4 to 48 at 150 T/m/s and 250 kHz and report
#    the readout duration and the time of a full set of arms.
