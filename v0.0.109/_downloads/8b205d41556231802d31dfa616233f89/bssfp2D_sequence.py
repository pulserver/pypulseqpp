"""
==================
2D balanced SSFP
==================

A balanced SSFP acquisition repeats excitation and a balanced Cartesian
readout with alternating RF phase. Zero net gradient moment in every TR preserves
transverse coherence and establishes a steady state governed by T2/T1 and
off-resonance. A flip-angle ramp during the initial dummy repetitions can reduce transient
oscillations. 2D bSSFP
is widely used for cardiac cine and dynamic cardiac imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a fully sampled balanced SSFP with the shipped function.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Acquire it as a cine.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Fully sampled acquisition
# -------------------------
#
# One cardiac phase, with every phase-encode line acquired.

import pypulseqpp as pp
from pypulseqpp.sequences import bssfp2D_sequence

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

diagram = bssfp2D_sequence(
    system,
    n_x=48,
    n_y=12,
    n_slices=1,
    n_phases=1,
    readout_bandwidth_hz=25_000,
    tr=None,
    n_dummy=0,
)
baseline = bssfp2D_sequence(
    system, n_x=192, n_y=192, n_slices=1, n_phases=1, tr=None, n_dummy=0
)
print(f"{baseline.num_blocks} blocks, {baseline.duration()[0]:.2f} s")
print(f"TR {baseline.get_definition('TR')[0] * 1e3:.2f} ms")

# %%
# Sequence diagram
# ----------------

diagram.paper_plot()

# %%
# Sampling order
# --------------
#
# Colour encodes phase-encode line acquisition order; lines are acquired in
# segments of ``views_per_segment``.

pp.plot.plot_kspace(baseline, color_by="order", plane="xy", show_trajectory=False)

# %%
# Cine
# ----
#
# With prospective gating, each segment is acquired once per requested cardiac
# phase after a trigger. With retrospective gating, the segment is acquired
# repeatedly throughout the heartbeat and the acquisition index is stored in
# ``PHS`` for subsequent cardiac binning.
# Segment length sets the temporal footprint of each cardiac phase.

prospective = bssfp2D_sequence(
    system,
    n_x=96,
    n_y=48,
    n_slices=1,
    n_phases=6,
    views_per_segment=8,
    gating="prospective",
    tr=None,
    n_dummy=0,
)
retrospective = bssfp2D_sequence(
    system,
    n_x=96,
    n_y=48,
    n_slices=1,
    n_phases=6,
    views_per_segment=8,
    gating="retrospective",
    tr=None,
    n_dummy=0,
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (
    ("ungated", baseline),
    ("prospective", prospective),
    ("retrospective", retrospective),
):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(prospective, color_by="order", plane="xy", show_trajectory=False)

# %%
