"""
=====================
2D spiral spin echo
=====================

A slice-selective excitation and 180-degree refocusing pulse form one spin echo,
followed by a spiral interleaf. Spoilers suppress unwanted coherence before
the next TR. TE controls T2 weighting; off-resonance affects the spiral
readout. Spiral spin echo supports rapid T2-weighted structural imaging.

**Learning objectives**

- Design a constant-density spiral spin echo.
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
# Sixteen interleaves at a constant pitch.

import pypulseqpp as pp
from pypulseqpp.sequences import se_spiral2D_sequence

baseline = se_spiral2D_sequence(
    n=192, n_shots=16, n_slices=1, te=None, tr=None, n_dummy=0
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
# Each interleaf is the same spiral gradient waveform, rotated to its own
# angle by a rotation extension.

pp.plot.plot_kspace(baseline, color_by="shot", plane="xy")

# %%
# Variable density
# ----------------
#
# A dual-density interleaf retains the Nyquist spacing near the origin and increases
# the pitch at larger radii, reducing the readout duration.

alternative = se_spiral2D_sequence(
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
