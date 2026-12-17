"""
===================================
3D stack-of-spirals gradient echo
===================================

Each TR consists of slab-selective excitation and one spiral interleaf with
Cartesian partition encoding. Gradient and RF spoiling suppress residual
transverse coherence between repetitions. TR, flip angle, and TE determine
contrast. Stack-of-spirals SPGR supports rapid 3D structural and dynamic
imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a stack of spirals with sixteen interleaves.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Reduce the number of interleaves.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Sixteen interleaves
# -------------------
#
# Sixteen interleaves at every partition.

import pypulseqpp as pp
from pypulseqpp.sequences import gre_stack_of_spirals3D_sequence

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

baseline = gre_stack_of_spirals3D_sequence(
    system, n=96, n_z=8, n_shots=16, tr=None, n_dummy=0
)
print(f"{baseline.num_blocks} blocks, {baseline.duration()[0]:.2f} s")


# %%
# Sequence diagram
# ----------------

baseline.paper_plot()

# %%
# Sampling order
# --------------
#
# The interleaves of every partition, over the three k-space axes.

pp.plot.plot_kspace(baseline, color_by="shot")

# %%
# Fewer interleaves
# -----------------
#
# Reducing ``n_shots`` from sixteen to eight also redesigns the base
# constant-density interleaf with a smaller pitch. Fewer repetitions are
# required, but each readout is longer. Acquiring fewer rotated copies of
# the *same* interleaf instead would require increasing ``ry``.

alternative = gre_stack_of_spirals3D_sequence(
    system, n=96, n_z=8, n_shots=8, tr=None, n_dummy=0
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("16 interleaves", baseline), ("8 interleaves", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="shot")

# %%
