"""
========================
2D echo-planar imaging
========================

A slice-selective excitation is followed by alternating readout gradients and
phase-encode blips that acquire multiple Cartesian lines in one echo train.
Spoilers suppress residual transverse coherence between repetitions.
Off-resonance phase accumulates during the train and produces geometric
distortion along the phase-encode axis. EPI supports rapid structural imaging
and functional MRI.

The examples use an illustrative system with a gradient amplitude limit of
50 mT/m, a slew-rate limit of 200 T/m/s, RF and ADC rasters of 2 µs and
gradient and block-duration rasters of 4 µs. RF and ADC dead times and RF
ringdown time are omitted.

**Learning objectives**

- Design a single-shot 2D EPI with the shipped function.
- Read one repetition on the sequence diagram.
- Segment it and accelerate it in-plane.
- Read the echo traversal and which lines are acquired.
- Build a functional MRI time series.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figure_style import SAMPLING

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def _views(seq, n_y):
    """Imaging views as (shot, echo index within the train, line from centre)."""
    labels = seq.evaluate_labels(evolution="adc")
    lin = np.asarray(labels["LIN"]) - n_y // 2
    nav, seg = np.asarray(labels["NAV"]), np.asarray(labels["SEG"])
    imaging = nav == 0
    starts = np.flatnonzero(imaging & ~np.roll(imaging, 1))
    stops = np.append(starts[1:], len(lin))
    out = []
    for a, b in zip(starts, stops, strict=True):
        keep = imaging[a:b]
        lines = lin[a:b][keep]
        out.append((int(seg[a]), np.arange(len(lines)), lines))
    return out


def traversal_figure(designs, n_y, echoes=8):
    """Line read against echo index over the first ``echoes`` echoes, one panel per design."""
    figure, axes = plt.subplots(1, len(designs), figsize=(PAGE_WIDTH, 3.0), sharey=True)
    for axis, (title, seq) in zip(np.atleast_1d(axes), designs.items(), strict=True):
        trains = _views(seq, n_y)
        colours = SAMPLING(
            np.linspace(0.1, 0.9, max(len({shot for shot, _, _ in trains}), 2))
        )
        # The first train of every shot; slices repeat the same lines.
        firsts = {}
        for shot, echo, line in trains:
            firsts.setdefault(shot, (echo[:echoes], line[:echoes]))
        for shot, (echo, line) in firsts.items():
            axis.plot(echo, line, "-", lw=0.8, color=colours[shot], alpha=0.8)
            axis.plot(echo, line, ".", ms=6, color=colours[shot], label=f"shot {shot}")
        if len(firsts) > 1:
            axis.legend(frameon=False, fontsize="small")
        axis.set_xlabel("echo index in train")
        axis.set_title(title)
        axis.grid(alpha=0.25, lw=0.4)
    np.atleast_1d(axes)[0].set_ylabel("$k_y$ (lines from centre)")
    figure.tight_layout()
    return figure


def coverage_figure(designs, n_y):
    """Which lines each design acquires, as a row per design coloured by shot."""
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 1.1 + 0.4 * len(designs)))
    for row, seq in enumerate(designs.values()):
        trains = _views(seq, n_y)
        shots = sorted({shot for shot, _, _ in trains})
        colours = SAMPLING(np.linspace(0.1, 0.9, max(len(shots), 2)))
        for shot in shots:
            lines = np.concatenate([line for s, _, line in trains if s == shot])
            axis.plot(lines, np.full(lines.size, row), "|", ms=9, color=colours[shot])
    axis.set_yticks(range(len(designs)), list(designs))
    axis.set_xlabel("$k_y$ (lines from centre)")
    axis.set_ylim(-0.6, len(designs) - 0.4)
    axis.grid(axis="x", alpha=0.25, lw=0.4)
    figure.tight_layout()
    return figure


# sphinx_gallery_end_ignore

# %%
# Single-shot acquisition
# -----------------------
#
# Every phase-encode line is acquired after one excitation. Echo-train length
# equals the number of acquired lines and determines the accumulated
# off-resonance phase across k-space.
#
# ``epi2D_sequence`` returns a list of prescans in execution order followed by
# the main sequence. These examples select the last element.

import pypulseqpp as pp
from pypulseqpp.sequences import epi2D_sequence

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

diagram = epi2D_sequence(
    system,
    n_x=64,
    n_y=48,
    n_slices=1,
    n_shots=1,
    n_dummy=0,
    fat_saturation=True,
    tr=None,
)[-1]
single = epi2D_sequence(system, n_x=96, n_y=96, n_slices=1, n_shots=1, n_dummy=0)[-1]
print(
    f"{diagram.num_blocks} blocks, {diagram.duration()[0] * 1e3:.1f} ms, "
    f"TE {diagram.get_definition('TE')[0] * 1e3:.2f} ms"
)

# %%
# Sequence diagram
# ----------------

diagram.paper_plot()

# %%
# Segmentation and in-plane acceleration
# --------------------------------------
#
# Segmentation and in-plane acceleration both reduce echo-train length.
# ``n_shots`` interleaves the lines over several excitations, so every line is
# still acquired. ``ry`` skips lines within one excitation and requires a
# parallel-imaging reconstruction for the omitted lines. Off-resonance
# :math:`\Delta f` adds a phase of :math:`2\pi \Delta f\, \mathrm{esp}`
# per echo spacing :math:`\mathrm{esp}`. This phase is linear in :math:`k_y`
# and displaces the image along the phase-encode axis by
# :math:`\Delta f \cdot \mathrm{esp} \cdot N_\mathrm{etl}` pixels, where
# :math:`N_\mathrm{etl}` is the echo-train length. Both segmentation and
# acceleration reduce :math:`N_\mathrm{etl}` and therefore the displacement.

segmented = epi2D_sequence(system, n_x=96, n_y=96, n_slices=1, n_shots=3, n_dummy=0)[-1]
accelerated = epi2D_sequence(
    system, n_x=96, n_y=96, n_slices=1, ry=3, n_dummy=0, n_acs_y=0
)[-1]

designs = {"1 shot": single, "3 shots": segmented, "ry = 3": accelerated}

# sphinx_gallery_start_ignore
# The final column reports displacement per hertz of off-resonance, calculated
# as echo spacing multiplied by echo-train length.
print(
    f"{'':10} {'echoes':>7} {'trains':>7} {'per train':>10} {'TE (ms)':>9} "
    f"{'scan (ms)':>10} {'px per Hz':>10}"
)
for title, seq in designs.items():
    trains = _views(seq, 96)
    echoes = sum(len(line) for _, _, line in trains)
    per_train = echoes / len(trains)
    esp = seq.get_definition("EchoSpacing")[0]
    print(
        f"{title:10} {echoes:7d} {len(trains):7d} {per_train:10.1f} "
        f"{seq.get_definition('TE')[0] * 1e3:9.2f} {seq.duration()[0] * 1e3:10.1f} "
        f"{esp * per_train:10.3f}"
    )
# sphinx_gallery_end_ignore

# %%
# Echo traversal
# --------------
#
# The ordinate gives the phase-encode line acquired at each of the first eight
# echoes. A single shot traverses the axis one line at a time. A segmented
# acquisition traverses it in steps of ``n_shots``, each shot starting one line
# further on. An accelerated acquisition traverses it once in steps of ``ry``.

# sphinx_gallery_start_ignore
traversal_figure(designs, 96)
# sphinx_gallery_end_ignore

# %%
# Which lines are acquired
# ------------------------
#
# Segmentation and acceleration produce the same train length from different
# sets of lines: the shots of the segmented acquisition interleave to acquire
# every line, the accelerated acquisition one line in three.

# sphinx_gallery_start_ignore
coverage_figure(designs, 96)
# sphinx_gallery_end_ignore

# %%
# Functional MRI time series
# ---------------------------
#
# Repeated frames form an fMRI time series. The acquisition below uses eight
# slices in four multiband groups. ``REP`` identifies the volume and ``SLC``
# identifies the group; acquisition times are the start times of the ADC
# blocks in the sequence.

fmri = epi2D_sequence(
    system,
    n_x=64,
    n_y=64,
    n_slices=8,
    multiband=2,
    n_frames=4,
    n_shots=1,
    n_dummy=0,
    fat_saturation=False,
    tr=1.0,
)[-1]
labels = fmri.evaluate_labels(evolution="adc")
# sphinx_gallery_start_ignore
blocks = np.asarray(fmri._native.block_events())
durations = np.asarray(fmri._native.block_durations())
adc_blocks = np.flatnonzero(blocks[:, 4] != 0)
adc_time = np.concatenate(([0.0], np.cumsum(durations)))[adc_blocks]
nav = np.asarray(labels["NAV"]) == 0
rep = np.asarray(labels["REP"])[nav]
slc = np.asarray(labels["SLC"])[nav]
time = adc_time[nav]
first = np.r_[True, (rep[1:] != rep[:-1]) | (slc[1:] != slc[:-1])]
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.0))
art = axis.scatter(time[first], slc[first], c=rep[first], cmap=SAMPLING, s=35)
figure.colorbar(art, ax=axis, label="Frame (REP)", pad=0.02)
axis.set_xlabel("acquisition time (s)")
axis.set_ylabel("Multiband group (SLC)")
axis.set_yticks(np.unique(slc[first]))
axis.grid(alpha=0.2)
figure.tight_layout()
# sphinx_gallery_end_ignore
