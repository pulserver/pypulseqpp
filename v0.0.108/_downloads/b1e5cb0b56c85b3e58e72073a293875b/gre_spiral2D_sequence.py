"""
=========================
2D spiral gradient echo
=========================

A spoiled low-flip-angle excitation is followed by one spiral interleaf.
Gradient and RF spoiling suppress residual transverse coherence between
repetitions. TR and flip angle primarily determine T1 weighting; off-resonance
and T2* decay affect the spiral readout. Spiral SPGR supports rapid dynamic and
structural imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a constant-density spiral gradient echo.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Switch to a variable-density spiral.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Constant-density spiral
# -----------------------
#
# The baseline designs a constant-density spiral for sixteen interleaves
# and acquires all sixteen rotations.

import pypulseqpp as pp
from pypulseqpp.sequences import gre_spiral2D_sequence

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

baseline = gre_spiral2D_sequence(
    system, n=192, n_shots=16, n_slices=1, te=None, tr=None, n_dummy=0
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
# The encoding gradient events are reused at sixteen orientations using
# rotation extensions. The separate spoiler is not rotated.

pp.plot.plot_kspace(baseline, color_by="shot", plane="xy")

# %%
# Variable density
# ----------------
#
# ``density="dual"`` preserves approximately Nyquist spacing near the origin
# and increases the spacing between adjacent acquired interleaves at larger
# radii. Peripheral undersampling must be modelled in reconstruction.

alternative = gre_spiral2D_sequence(
    system,
    n=192,
    n_shots=16,
    n_slices=1,
    density="dual",
    periphery_undersampling=2.0,
    te=None,
    tr=None,
    n_dummy=0,
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("constant", baseline), ("dual density", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="shot", plane="xy")

# %%
