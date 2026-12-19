"""
============================
2D Cartesian gradient echo
============================

A spoiled gradient-echo (SPGR) acquisition uses a low-flip-angle slice-selective
excitation and one Cartesian readout per TR.
Gradient spoiling and quadratic RF/receiver phase cycling suppress coherent
residual transverse magnetisation. TR and flip angle primarily determine T1
weighting, with T2* decay during TE. SPGR is widely used for T1-weighted
structural imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a fully sampled 2D gradient echo with the shipped function.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Accelerate it in-plane with a calibration region (``ry``).
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Fully sampled acquisition
# -------------------------
#
# Every phase-encode line of one slice is acquired.

import pypulseqpp as pp
from pypulseqpp.sequences import gre2D_sequence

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

baseline = gre2D_sequence(
    system, n_x=192, n_y=192, n_slices=1, te=None, tr=None, n_dummy=0
)
print(f"{baseline.num_blocks} blocks, {baseline.duration()[0]:.2f} s")
print(
    f"TE {baseline.get_definition('TE')[0] * 1e3:.2f} ms, "
    f"TR {baseline.get_definition('TR')[0] * 1e3:.2f} ms"
)

# %%
# Sequence diagram
# ----------------

baseline.paper_plot()

# %%
# Sampling order
# --------------
#
# Colour encodes repetition index. In the linear phase-encode order, central
# k-space is acquired near the midpoint of the scan.

pp.plot.plot_kspace(baseline, color_by="order", plane="xy", show_trajectory=False)

# %%
# In-plane acceleration
# ---------------------
#
# ``ry=2`` retains alternate phase-encode lines outside the fully sampled
# central calibration region, which provides data for parallel-imaging
# calibration.

alternative = gre2D_sequence(
    system, n_x=192, n_y=192, n_slices=1, ry=2, n_acs_y=24, te=None, tr=None, n_dummy=0
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("full", baseline), ("ry = 2", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="order", plane="xy", show_trajectory=False)

# %%
