r"""
=============================================
Sampling, view order and non-Cartesian paths
=============================================

Three-dimensional Cartesian acquisition selects views in the ky-kz plane and
specifies their order, whereas non-Cartesian acquisition selects trajectory
interleaves and rotation angles. This Tour compares accelerated Cartesian
sampling masks, echo-train traversal orders, radial rotation-angle schemes
and the gradient waveforms for different non-Cartesian trajectories. The
illustrative system uses 50 mT/m, 200 T/m/s, 2 µs RF and ADC rasters and 4
µs gradient and block rasters, without RF/ADC dead times or RF ringdown.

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

SHAPE = (128, 64)  # lines, partitions
ACCELERATION = (2, 2)
N_ACS = (24, 24)

# %%
# Accelerated ky-kz plane
# -----------------------
#
# :func:`~pypulseqpp.make_cartesian_plane_sampling` returns calibration and
# imaging views as ``(line, partition)`` pairs. A 2 x 2 acceleration
# specifies a rectangular sampling lattice;
# :func:`~pypulseqpp.calc_caipi_shift` selects the partition displacement
# between successive sampled lines to maximise the separation between
# aliases. Partial Fourier and elliptical cropping reduce the imaging views
# outside the calibration region.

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
# :func:`~pypulseqpp.count_cartesian_plane_sampling` computes the sampling
# counts without constructing the list of views, which permits rapid
# estimation of sequence duration.

print(pp.count_cartesian_plane_sampling(SHAPE, ACCELERATION, N_ACS))

# %%
# Echo-train order
# ----------------
#
# Signal evolution within an FSE or MPRAGE train weights k-space according to
# acquisition order. :func:`~pypulseqpp.make_view_trains` groups the sampled
# views into trains of ``train_length``. The plots use a fully sampled 64 x
# 32 plane and colour-code echo index. The illustrated linear ordering
# generates bands along kz; centric and radial ordering assign central views
# to early echoes and peripheral views to later echoes. Centric ordering
# ranks by radius, whereas radial ordering follows angular sectors.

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
# A full radial spoke is oriented over :math:`[0, \pi)`. Uniform angles
# divide the half circle equally for the prescribed number of spokes.
# Golden-angle increments :math:`\pi/\phi` and tiny-golden-angle increments
# :math:`\pi/(\phi+N-1)` provide nearly uniform coverage for many different
# numbers of consecutive spokes. Here :math:`\phi` is the golden ratio and
# :math:`N` is the tiny-golden-angle index. The ratio of the largest angular
# gap to the ideal gap :math:`\pi/n` for :math:`n` spokes quantifies coverage
# uniformity.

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
# Uniform increments are most uniform at the prescribed final spoke count.
# The golden angle gives comparatively uniform angular coverage across a
# range of counts, especially Fibonacci counts. Tiny golden angles use
# smaller angular increments, which reduce changes in gradient orientation
# between successive repetitions; this can reduce eddy-current effects in
# bSSFP.

# %%
# Non-Cartesian gradient design
# -----------------------------
#
# :func:`~pypulseqpp.calc_radial_trajectory`,
# :func:`~pypulseqpp.calc_spiral_trajectory` and
# :func:`~pypulseqpp.calc_rosette_trajectory` generate paths in logical
# k-space (shape ``(n, 2)``, units 1/m), with nominal radial extent
# :math:`k_\max = N/(2\,\mathrm{FOV})` for matrix size :math:`N` and FOV (m).
# :func:`~pypulseqpp.traj_to_grad` accepts the transposed path (time last)
# and solves the trajectory duration subject to gradient amplitude and
# slew-rate limits.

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
# The radial waveform traverses a straight path, whereas the spiral and
# rosette require changes in gradient direction. The tighter curvature of the
# paths requires greater slew rate at a given gradient magnitude.
# :func:`~pypulseqpp.make_arbitrary_grad` converts each channel waveform into
# a gradient event; a rotation extension can then be applied to the encoding
# block for each interleaf.
