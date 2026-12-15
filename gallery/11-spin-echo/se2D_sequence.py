"""
========================
2D Cartesian spin echo
========================

A slice-selective excitation and 180-degree refocusing pulse form one spin echo,
followed by a Cartesian readout. Spoilers suppress unwanted coherence before
the next TR. TE controls T2 weighting and TR controls longitudinal recovery.
Spin echo is used for conventional T1-, T2-, and proton-density-weighted
structural imaging.

**Learning objectives**

- Design a fully sampled 2D spin echo with the shipped function.
- Read one repetition on the sequence diagram.
- Read the order in which k-space is sampled.
- Shorten it with partial Fourier.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")

# sphinx_gallery_end_ignore

# %%
# Fully sampled acquisition
# -------------------------
#
# Every phase-encode line of one slice is acquired, at the minimum echo time
# permitted by the RF pulse and readout durations.

import pypulseqpp as pp
from pypulseqpp.sequences import se2D_sequence

baseline = se2D_sequence(n_x=192, n_y=192, n_slices=1, te=None, tr=None, n_dummy=0)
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
# Colour encodes phase-encode line acquisition order.

pp.plot.plot_kspace(baseline, color_by="order", plane="xy", show_trajectory=False)

# %%
# Partial Fourier
# ---------------
#
# ``partial_fourier_y`` omits high-spatial-frequency lines on one side of
# k-space. Partial-Fourier reconstruction uses conjugate symmetry and requires
# a phase estimate; the reduced acquisition time is accompanied by an SNR penalty.

alternative = se2D_sequence(
    n_x=192, n_y=192, n_slices=1, partial_fourier_y=0.75, te=None, tr=None, n_dummy=0
)

# sphinx_gallery_start_ignore
print(f"{'':16} {'blocks':>8} {'duration (s)':>13} {'acquisitions':>13}")
for name, seq in (("full", baseline), ("6/8 along y", alternative)):
    print(
        f"{name:16} {seq.num_blocks:8d} {seq.duration()[0]:13.2f} "
        f"{seq._native.num_adc():13d}"
    )
# sphinx_gallery_end_ignore

# %%
pp.plot.plot_kspace(alternative, color_by="order", plane="xy", show_trajectory=False)

# %%
