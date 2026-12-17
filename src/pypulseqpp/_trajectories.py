"""K-space interleaf geometry for :func:`pypulseqpp.traj_to_grad`.

Each function returns one base interleaf as an ``(n, 2)`` polyline in 1/m,
describing where the trajectory goes but not when;
:func:`pypulseqpp.traj_to_grad` assigns the timing within the gradient
amplitude and slew limits. The number and angles of rotated copies come from
``calc_golden_angles`` and :func:`pypulseqpp.make_rotation`.
"""

from __future__ import annotations

__all__ = [
    "calc_radial_trajectory",
    "calc_rosette_trajectory",
    "calc_spiral_trajectory",
]

import math

import numpy as np

SPIRAL_DENSITIES = ("constant", "variable", "dual")


def _as_scalar(value, name, cast=float):
    array = np.asarray(value)
    if array.ndim == 0:
        return cast(array)
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty")
    first = cast(array.flat[0])
    if not np.all(array == array.flat[0]):
        raise ValueError(
            f"{name} must be isotropic for a rotationally symmetric trajectory"
        )
    return first


def _validate_common(fov, matrix, oversampling, readout_bandwidth_hz):
    fov_m = _as_scalar(fov, "fov")
    n = _as_scalar(matrix, "matrix", int)
    if fov_m <= 0 or n < 2:
        raise ValueError("fov must be positive and matrix must be >= 2")
    if oversampling < 1:
        raise ValueError("oversampling must be >= 1")
    if readout_bandwidth_hz <= 0:
        raise ValueError("readout_bandwidth_hz must be positive")
    return fov_m, n


def _cumtrapz(values, x):
    out = np.zeros_like(values, dtype=float)
    out[1:] = np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(x))
    return out


def calc_radial_trajectory(fov, matrix, *, num_points=None):
    """Return one full radial spoke through the centre of k-space.

    Parameters
    ----------
    fov : float
        Field of view, in m. Isotropic: a sequence of equal values is
        accepted, unequal ones are not.
    matrix : int
        Matrix size, which with ``fov`` sets the reach ``matrix / (2 fov)``.
    num_points : int, default=None
        Samples along the spoke; ``matrix`` by default.

    Returns
    -------
    numpy.ndarray
        ``(num_points, 2)``, in 1/m, from ``-kmax`` to ``+kmax`` along x.

    Raises
    ------
    ValueError
        If ``fov`` is not isotropic or not positive, if ``matrix`` is below 2,
        or if ``num_points`` is below 2.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> spoke = pp.calc_radial_trajectory(0.256, 128)
    >>> spoke.shape, float(spoke[-1, 0])
    ((128, 2), 250.0)
    """
    fov_m, n = _validate_common(fov, matrix, 1.0, 1.0)
    count = int(num_points or n)
    if count < 2:
        raise ValueError("num_points must be >= 2")
    kmax = n / (2.0 * fov_m)
    return np.column_stack((np.linspace(-kmax, kmax, count), np.zeros(count)))


def calc_spiral_trajectory(
    fov,
    matrix,
    design_interleaves,
    *,
    density="constant",
    inner_design_interleaves=None,
    outer_design_interleaves=None,
    variable_density_power=2.0,
    transition_radius=0.5,
    transition_speed=12.0,
    num_points=1024,
):
    """Return one spiral-out interleaf, from the centre to ``kmax``.

    The pitch between neighbouring turns is set so that
    ``design_interleaves`` rotated copies of this path sample the disc at the
    Nyquist rate for ``fov``. The caller may acquire a different number.

    Parameters
    ----------
    fov : float
        Field of view, in m. Isotropic.
    matrix : int
        Matrix size, which with ``fov`` sets the reach ``matrix / (2 fov)``.
    design_interleaves : int
        Interleaf count the pitch is designed for. One is a single-shot
        spiral of ``matrix / 2`` turns.
    density : {"constant", "variable", "dual"}, default='constant'
        Radial pitch profile: constant, ``radius ** variable_density_power``, or two
        plateaus.
    inner_design_interleaves : float, default=None
        Local interleaf count at the centre; defaults to ``design_interleaves``.
    outer_design_interleaves : float, default=None
        Local interleaf count at the edge; defaults to twice the inner count for
        variable density, and is required for dual density.
    variable_density_power : float, default=2.0
        Exponent of the variable-density ramp.
    transition_radius : float, default=0.5
        Normalised radius, in (0, 1) from the centre to the edge, at which a
        dual-density spiral changes pitch.
    transition_speed : float, default=12.0
        Steepness of that change: the logistic rate per unit normalised
        radius.
    num_points : int, default=1024
        Samples along the polyline. Sets how finely the curve is described,
        not how many ADC samples the readout takes.

    Returns
    -------
    numpy.ndarray
        ``(num_points, 2)``, in 1/m, starting at the origin.

    Raises
    ------
    ValueError
        If ``density`` is not one of the three, a dual-density spiral has no
        outer interleaf count, or any count or shape parameter is out of
        range.

    Notes
    -----
    ``outer_design_interleaves``: a larger count is a coarser pitch, so a
    variable-density spiral undersamples the edge.

    ``density``: ``'dual'`` joins its two plateaus by a logistic transition.


    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> arm = pp.calc_spiral_trajectory(0.256, 128, 8)
    >>> bool(np.allclose(arm[0], 0.0)), round(float(np.hypot(*arm[-1])), 6)
    (True, 250.0)
    """
    fov_m, n = _validate_common(fov, matrix, 1.0, 1.0)
    design_interleaves = int(design_interleaves)
    num_points = int(num_points)
    if design_interleaves < 1 or num_points < 4:
        raise ValueError("design_interleaves must be >= 1 and num_points must be >= 4")
    if density not in SPIRAL_DENSITIES:
        raise ValueError(f"density must be one of {SPIRAL_DENSITIES}, got {density!r}")

    inner = float(
        design_interleaves
        if inner_design_interleaves is None
        else inner_design_interleaves
    )
    if outer_design_interleaves is None:
        if density == "variable":
            outer = 2.0 * inner
        elif density == "dual":
            raise ValueError(
                "outer_design_interleaves is required for dual-density spirals"
            )
        else:
            outer = inner
    else:
        outer = float(outer_design_interleaves)
    if inner <= 0 or outer <= 0:
        raise ValueError(
            "inner_design_interleaves and outer_design_interleaves must be positive"
        )

    radius = np.linspace(0.0, 1.0, num_points)
    if density == "constant":
        local_interleaves = np.full_like(radius, inner)
    elif density == "variable":
        if variable_density_power <= 0:
            raise ValueError("variable_density_power must be positive")
        local_interleaves = inner + (outer - inner) * radius ** float(
            variable_density_power
        )
    else:
        if not 0.0 < transition_radius < 1.0 or transition_speed <= 0:
            raise ValueError(
                "transition_radius must be in (0, 1) and transition_speed must be positive"
            )
        blend = 1.0 / (
            1.0 + np.exp(-float(transition_speed) * (radius - float(transition_radius)))
        )
        blend = (blend - blend[0]) / (blend[-1] - blend[0])
        local_interleaves = inner + (outer - inner) * blend

    # For a square matrix, dphi/dr = pi*N/n_interleaves gives N/2 turns
    # for a single-shot constant-density spiral and the corresponding local
    # pitch for multi-shot / variable-density paths.
    phi = _cumtrapz(np.pi * n / local_interleaves, radius)
    kmax = n / (2.0 * fov_m)
    rho = kmax * radius
    return np.column_stack((rho * np.cos(phi), rho * np.sin(phi)))


def calc_rosette_trajectory(
    fov,
    matrix,
    *,
    petals=5,
    angular_frequency_ratio=3.0 / 5.0,
    num_points=2049,
):
    """Return one rosette interleaf, petals through the centre of k-space.

    The path is ``rho(u) = kmax sin(pi petals u)`` at angle
    ``theta(u) = pi petals angular_frequency_ratio u`` for ``u`` in
    ``[0, 1]``, so it crosses the centre ``petals + 1`` times.

    Parameters
    ----------
    fov : float
        Field of view, in m. Isotropic.
    matrix : int
        Matrix size, which with ``fov`` sets the reach ``matrix / (2 fov)``.
    petals : int, default=5
        Centre-to-centre lobes within this one interleaf. More petals cross
        the centre more often and lengthen the readout.
    angular_frequency_ratio : float, default=3.0 / 5.0
        Angular over radial frequency. Below one the petals are open; one is
        the circular limit; above one they wind more tightly.
    num_points : int, default=2049
        Samples along the polyline. Sets how finely the curve is described,
        not how many ADC samples the readout takes.

    Returns
    -------
    numpy.ndarray
        ``(num_points, 2)``, in 1/m, starting and ending at the origin.

    Raises
    ------
    ValueError
        If ``petals`` or ``angular_frequency_ratio`` is not positive, or
        ``num_points`` is below five.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> path = pp.calc_rosette_trajectory(0.256, 128, petals=4)
    >>> bool(np.allclose(path[[0, -1]], 0.0, atol=1e-9))
    True
    """
    fov_m, n = _validate_common(fov, matrix, 1.0, 1.0)
    petals, num_points = int(petals), int(num_points)
    angular_frequency_ratio = float(angular_frequency_ratio)
    if (
        petals < 1
        or not math.isfinite(angular_frequency_ratio)
        or angular_frequency_ratio <= 0
        or num_points < 5
    ):
        raise ValueError(
            "petals and angular_frequency_ratio must be positive and num_points must be >= 5"
        )
    u = np.linspace(0.0, 1.0, num_points)
    rho = (n / (2.0 * fov_m)) * np.sin(np.pi * petals * u)
    theta = np.pi * petals * angular_frequency_ratio * u
    return np.column_stack((rho * np.cos(theta), rho * np.sin(theta)))
