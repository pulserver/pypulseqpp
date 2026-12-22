"""
=========================
2D radial gradient echo
=========================

A spoiled low-flip-angle excitation is followed by one radial spoke through
k-space centre. Gradient and RF spoiling suppress residual transverse coherence
before the next TR. TR and flip angle primarily determine T1 weighting, with
T2* decay during TE. Radial SPGR is used for motion-robust dynamic and
structural imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a radial gradient echo with Nyquist angular sampling.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Undersample the angles.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Nyquist angular sampling
# ------------------------
#
# A set of ``ceil(pi / 2 * n)`` uniformly spaced full spokes over a half turn
# provides approximately Nyquist angular sampling at the outer radius.

import pypulseqpp as pp
from pypulseqpp.sequences import gre_radial2D_sequence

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

baseline = gre_radial2D_sequence(system, n=192, n_slices=1, te=None, tr=None, n_dummy=0)
print(f"{baseline.num_blocks} blocks, {baseline.duration()[0]:.2f} s")


# %%
# Sequence diagram
# ----------------

baseline.paper_plot()

# %%
# Sampling order
# --------------
#
# Colour encodes spoke acquisition order. Consecutive spokes use a
# distributed angular ordering rather than adjacent angles.

pp.plot.plot_kspace(baseline, color_by="shot", plane="xy")

# %%
# Angular undersampling
# ---------------------
#
# ``ry=3`` retains one third of the spoke angles. Every spoke crosses the
# origin, whereas angular sampling density decreases with k-space radius.

alternative = gre_radial2D_sequence(
    system, n=192, n_slices=1, ry=3, te=None, tr=None, n_dummy=0
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("Nyquist", baseline), ("ry = 3", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="shot", plane="xy")

# %%
