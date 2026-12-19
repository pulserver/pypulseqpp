"""
========================
3D Cartesian spin echo
========================

A slab-selective excitation and 180-degree refocusing pulse form one spin echo,
followed by a Cartesian ``(line, partition)`` readout. Spoilers suppress
unwanted coherence before the next TR. TE and TR determine T2 and longitudinal
recovery weighting. 3D spin echo supports high-resolution structural imaging.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a fully sampled 3D spin echo with the shipped function.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Accelerate it along both encoded axes.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Fully sampled acquisition
# -------------------------
#
# The design acquires every ``(line, partition)`` view within the elliptical
# sampling region of the phase-encode plane.

import pypulseqpp as pp
from pypulseqpp.sequences import se3D_sequence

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

baseline = se3D_sequence(system, n_x=160, n_y=160, n_z=32, te=None, tr=None, n_dummy=0)
print(f"{baseline.num_blocks} blocks, {baseline.duration()[0]:.2f} s")


# %%
# Sequence diagram
# ----------------

baseline.paper_plot()

# %%
# Sampling order
# --------------
#
# Colour encodes acquisition order in the phase-encode plane.

pp.plot.plot_kspace(baseline, color_by="order", plane="yz", show_trajectory=False)

# %%
# Acceleration on both encoded axes
# ---------------------------------
#
# Subsampling lines and partitions by two each reduces the number of
# repetitions approximately fourfold outside the calibration region. Each
# acquired view has the prescribed echo time.

alternative = se3D_sequence(
    system, n_x=160, n_y=160, n_z=32, ry=2, rz=2, te=None, tr=None, n_dummy=0
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("full", baseline), ("2 x 2", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="order", plane="yz", show_trajectory=False)

# %%
