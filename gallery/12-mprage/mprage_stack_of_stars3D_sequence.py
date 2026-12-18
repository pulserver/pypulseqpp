"""
==========================
3D stack-of-stars MPRAGE
==========================

An inversion preparation is followed by a train of low-flip-angle spoiled
radial gradient echoes with Cartesian partition encoding. Each spoke crosses
in-plane k-space centre; spoke and partition order determine the recovery time
of the acquired data within and between inversion cycles. Stack-of-stars
MPRAGE provides T1-weighted 3D structural imaging with radial sampling.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Read the timing of one inversion of a stack-of-stars MPRAGE.
- Read the order in which k-space is sampled.
- Read the radial trajectory of the train.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figure_style import SAMPLING

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def _places(seq, start):
    """Each acquisition's place in its train: the acquisitions since the last RF pulse whose use is ``start``."""
    places, place = [], -1
    for n in range(1, len(seq.block_events) + 1):
        block = seq.get_block(n)
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == start:
            place = -1
        if getattr(block, "adc", None) is not None:
            place += 1
            places.append(place)
    return np.asarray(places)


def _views(seq, n_z):
    """Every acquisition as (spoke index, partition, index in the train, cycle)."""
    labels = seq.evaluate_labels(evolution="adc")
    index = _places(seq, "inversion")
    return (
        np.asarray(labels["LIN"]),
        np.asarray(labels["PAR"]) - n_z // 2,
        index,
        np.cumsum(index == 0) - 1,
    )


def order_figure(seq, n_z):
    """Which spoke each partition reads, coloured by position in the train."""
    figure, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.4), sharey=True)
    arm, partition, index, cycle = _views(seq, n_z)
    for axis, value, label in zip(
        axes,
        (index, cycle),
        ("Readout index in train", "Inversion cycle"),
        strict=True,
    ):
        drawn = axis.scatter(arm, partition, c=value, cmap=SAMPLING, s=10, linewidth=0)
        figure.colorbar(drawn, ax=axis, label=label, pad=0.02)
        axis.set_xlabel("spoke index")
        axis.grid(alpha=0.2, lw=0.4)
    axes[0].set_ylabel("$k_z$ (partitions from centre)")
    figure.tight_layout()
    return figure


# sphinx_gallery_end_ignore

# %%
# Timing structure
# ----------------
#
# Each cycle comprises inversion, inversion delay, a spoke train at one
# partition and a recovery interval. ``ti=None`` and ``tr=None`` use the
# shortest timing supported by the modules. Angular undersampling leaves four
# spokes per partition and produces a compact timing diagram.

import pypulseqpp as pp
from pypulseqpp.sequences import mprage_stack_of_stars3D_sequence

system = pp.Opts(
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=200.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
    rf_dead_time=0.0,
    rf_ringdown_time=0.0,
    adc_dead_time=0.0,
)

compact = mprage_stack_of_stars3D_sequence(
    system, n=64, n_z=4, ry=32, ti=None, tr=None, n_dummy=0
)
print(
    f"{compact.num_blocks} blocks, {compact.duration()[0]:.2f} s, "
    f"TI {compact.get_definition('TI')[0] * 1e3:.0f} ms, "
    f"TR {compact.get_definition('TR')[0] * 1e3:.0f} ms"
)

# %%
compact.paper_plot()

# %%
# Sampling order
# --------------
#
# Each inversion cycle acquires the spokes of one partition, so the cycle is
# constant along each row. Readout index specifies spoke order within the train.
# ``partition_angle_shift``, ``'golden'`` by default, rotates the spoke set
# between partitions so that neighbouring partitions do not share spoke
# angles. ``TI`` ends at the first
# excitation-pulse centre; the centre of
# k-space on its spoke is sampled at ``TI + TE``.

protocol = mprage_stack_of_stars3D_sequence(
    system, n=192, n_z=16, ry=4, ti=0.9, tr=2.3, n_dummy=0
)

# sphinx_gallery_start_ignore
order_figure(protocol, 16)
# sphinx_gallery_end_ignore

# %%
# Trajectory
# ----------
#
# The spokes of every partition, over the three k-space axes, coloured by shot.

pp.plot.plot_kspace(protocol, color_by="shot")

# %%
