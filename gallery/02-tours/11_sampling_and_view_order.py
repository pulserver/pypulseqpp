r"""
=============================================
Sampling, view order and non-Cartesian paths
=============================================

A 3D Cartesian scan acquires a set of views of the ky-kz plane and visits them
in an order; a non-Cartesian scan acquires interleaves of a trajectory at a
sequence of angles. pypulseqpp designs each of these from a few numbers. This
Tour builds an accelerated ky-kz pattern, deals it into echo trains in three
orders, compares how angle schemes cover the circle as spokes accumulate, and
turns radial, spiral and rosette paths into gradients within the system limits.

**Learning objectives**

- Select the views of an accelerated ky-kz plane, with calibration, CAIPIRINHA shift, partial Fourier and elliptical crop.
- Deal the views into echo trains in linear, centric and radial order.
- Compare uniform, golden and tiny-golden angle schemes.
- Design a gradient waveform for a non-Cartesian path with :func:`pypulseqpp.traj_to_grad`.

**Prerequisites:** lessons 4, 5 and 6 of the :doc:`course </examples/course>`.

The sampling rules are described in :doc:`/explanations/sampling-and-ordering`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import SAMPLING

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def plane_figure(panels, title):
    """One ky-kz image per panel."""
    figure, axes = plt.subplots(
        1, len(panels), figsize=(PAGE_WIDTH, 3.0), layout="constrained"
    )
    for axis, (name, image) in zip(axes, panels.items(), strict=True):
        shown = axis.imshow(image.T, origin="lower", cmap=SAMPLING, aspect="equal")
        axis.set_title(name, fontsize="medium")
        axis.set_xlabel("ky line")
        axis.set_ylabel("kz partition")
    figure.suptitle(title)
    return figure, shown


# sphinx_gallery_end_ignore
import numpy as np

import pypulseqpp as pp

system = pp.cap_system(pp.Opts(), max_grad=80.0, max_slew=200.0)

SHAPE = (128, 64)  # lines, partitions
ACCELERATION = (2, 2)
N_ACS = (24, 24)

# %%
# Accelerated ky-kz plane
# -----------------------
#
# :func:`~pypulseqpp.make_cartesian_plane_sampling` returns the calibration
# views and the imaging views as ``(line, partition)`` pairs. With 2 x 2
# acceleration the imaging views form a rectangular lattice;
# :func:`~pypulseqpp.calc_caipi_shift` gives the shift per line that moves
# the lattice's aliases furthest apart. Partial Fourier and the elliptical
# crop then remove views outside the calibration region.

designs = {
    "2 x 2": {},
    "2 x 2, CAIPI": {"caipi_shift": pp.calc_caipi_shift(*ACCELERATION)},
    "+ PF 6/8, ellipse": {
        "caipi_shift": pp.calc_caipi_shift(*ACCELERATION),
        "partial_fourier": (0.75, 1.0),
        "elliptical": True,
    },
}
masks = {}
for name, options in designs.items():
    calibration, imaging = pp.make_cartesian_plane_sampling(
        SHAPE, ACCELERATION, N_ACS, **options
    )
    mask = np.zeros(SHAPE)
    for y, z in calibration + imaging:
        mask[y, z] = 1.0
    masks[name] = mask
    print(
        f"{name:>18}: {len(calibration)} calibration + {len(imaging)} imaging "
        f"views, net acceleration {mask.size / mask.sum():.2f}"
    )

# sphinx_gallery_start_ignore
plane_figure(masks, "acquired views")
# sphinx_gallery_end_ignore

# %%
# :func:`~pypulseqpp.count_cartesian_plane_sampling` gives the same counts
# without listing the views, which is what a protocol uses to report scan
# time on every edit.

print(pp.count_cartesian_plane_sampling(SHAPE, ACCELERATION, N_ACS))

# %%
# Echo-train order
# ----------------
#
# An FSE or MPRAGE train acquires several views per shot, and the echo at
# which each view is acquired sets its contrast and its point-spread
# function. :func:`~pypulseqpp.make_view_trains` deals the views into trains
# of ``train_length``; on a fully sampled 64 x 32 plane, each image below colours every view by its echo
# number. Linear order cuts the raster into bands along kz, one band per
# echo, so contrast varies along kz only. Centric and radial order both put
# the k-space centre on the first echo and later echoes further out; centric
# ranks the views by radius alone, radial walks each train outwards along its
# own angular sector, which keeps consecutive echoes of a train adjacent in
# k-space.

TRAIN_LENGTH = 32
PLANE = (64, 32)
views = pp.make_cartesian_plane_sampling(PLANE)[1]

echo_maps = {}
for ordering in ("linear", "centric", "radial"):
    if ordering == "linear":
        trains = [
            [views[index] for index in train if index is not None]
            for train in pp.make_linear_order(
                np.array(views) - np.array(PLANE) // 2, TRAIN_LENGTH
            )
        ]
    else:
        trains = pp.make_view_trains(views, PLANE, TRAIN_LENGTH, ordering)
    echo = np.full(PLANE, np.nan)
    for train in trains:
        for number, view in enumerate(train):
            if view is not None:
                echo[view] = number
    echo_maps[ordering] = echo
print(f"{len(trains)} trains of {TRAIN_LENGTH} echoes")

# sphinx_gallery_start_ignore
figure, image = plane_figure(echo_maps, "echo number of each view")
figure.colorbar(image, ax=figure.axes, shrink=0.8, label="echo")
# sphinx_gallery_end_ignore

# %%
# Angle schemes
# -------------
#
# A radial scan rotates one spoke by a sequence of angles over
# :math:`[0, \pi)`. Uniform angles cover the half circle evenly only once the
# last spoke is played. The golden angle, :math:`\pi / \phi`, and the tiny
# golden angles, :math:`\pi / (\phi + N - 1)`, cover it almost evenly after
# any number of spokes, which allows any consecutive window of spokes to be
# reconstructed as a frame. The largest gap between neighbouring angles,
# relative to the even gap :math:`\pi / n`, measures how evenly ``n`` spokes
# cover the half circle.

N_SPOKES = 233


def largest_gap(angles):
    """Largest gap between neighbouring spoke angles, over the even gap."""
    folded = np.sort(np.mod(angles, np.pi))
    gaps = np.diff(np.concatenate([folded, [folded[0] + np.pi]]))
    return gaps.max() * len(angles) / np.pi


schemes = {
    "uniform": pp.calc_uniform_angles(N_SPOKES, span=np.pi),
    "golden": pp.calc_golden_angles(N_SPOKES),
    "tiny golden, N = 7": pp.calc_tiny_golden_angles(N_SPOKES, index=7),
}
counts = np.arange(2, N_SPOKES + 1)
gaps = {
    name: [largest_gap(angles[:count]) for count in counts]
    for name, angles in schemes.items()
}

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.0), layout="constrained")
for name, values in gaps.items():
    axis.semilogy(counts, values, lw=1.2, label=name)
axis.set_xlabel("spokes played")
axis.set_ylabel("largest gap / even gap")
figure.legend(loc="outside right upper")
# sphinx_gallery_end_ignore

# %%
# Uniform angles leave half the circle empty for most of the scan. The golden
# angle keeps the largest gap within about two even gaps at every count, and
# is most even at Fibonacci numbers of spokes, 233 included. The tiny golden angles
# trade a little of that uniformity for a smaller step between consecutive
# spokes, which reduces eddy-current artefacts in bSSFP.

# %%
# Non-Cartesian gradient design
# -----------------------------
#
# :func:`~pypulseqpp.calc_radial_trajectory`,
# :func:`~pypulseqpp.calc_spiral_trajectory` and
# :func:`~pypulseqpp.calc_rosette_trajectory` return one interleaf as a path
# in k-space, ``(n, 2)`` in 1/m, reaching :math:`k_\max = N / (2\,
# \mathrm{FOV})`. :func:`~pypulseqpp.traj_to_grad` takes the path, time last,
# and solves the fastest traversal within the system's gradient amplitude and
# slew rate; the readout duration is the result, not an input.

FOV, MATRIX = 0.22, 128
paths = {
    "radial spoke": pp.calc_radial_trajectory(FOV, MATRIX),
    "spiral, 16 interleaves": pp.calc_spiral_trajectory(FOV, MATRIX, 16),
    "rosette": pp.calc_rosette_trajectory(FOV, MATRIX),
}
waveforms = {}
for name, path in paths.items():
    gradient, slew = pp.traj_to_grad(np.asarray(path).T, system=system)
    waveforms[name] = gradient
    duration = gradient.shape[-1] * system.grad_raster_time
    print(
        f"{name:>22}: {1e3 * duration:5.2f} ms, peak "
        f"{1e3 * np.abs(gradient).max() / system.gamma:5.1f} mT/m, peak slew "
        f"{np.abs(slew).max() / system.gamma:5.1f} T/m/s"
    )

# sphinx_gallery_start_ignore
figure, axes = plt.subplots(2, 3, figsize=(PAGE_WIDTH, 5.0), layout="constrained")
for column, (name, path) in enumerate(paths.items()):
    path = np.asarray(path)
    axes[0, column].plot(path[:, 0], path[:, 1], lw=1.0)
    axes[0, column].set_aspect("equal")
    axes[0, column].set_ylim(-320, 320)
    axes[0, column].set_title(name, fontsize="medium")
    axes[0, column].set_xlabel("kx (1/m)")
    gradient = waveforms[name]
    time = 1e3 * np.arange(gradient.shape[-1]) * system.grad_raster_time
    for channel, label in zip(gradient, ("x", "y"), strict=True):
        axes[1, column].plot(time, 1e3 * channel / system.gamma, lw=1.0, label=label)
    axes[1, column].set_xlabel("time (ms)")
axes[0, 0].set_ylabel("ky (1/m)")
axes[1, 0].set_ylabel("gradient (mT/m)")
axes[1, 0].legend()
# sphinx_gallery_end_ignore

# %%
# The spoke is a single trapezoid at the amplitude limit. The spiral starts
# slew-limited near the centre, where its curvature is highest, and turns
# amplitude-limited further out. The rosette's petals reverse direction at
# every pass through the centre, so it is slew-limited throughout. Each
# waveform becomes an event with :func:`~pypulseqpp.make_arbitrary_grad`, one
# per channel, made once and rotated per interleaf as in lesson 5.
