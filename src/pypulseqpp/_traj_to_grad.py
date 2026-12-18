"""Conversion of a k-space trajectory to the gradient waveform that traces it."""

from __future__ import annotations

__all__ = ["traj_to_grad"]

from typing import NamedTuple

import numpy as np

from ._ext import arbgrad as _cxx
from ._opts import MAX_PNS_DERATE, default_system

#: Fraction of the slew-rate limit the solver is held under. MRArbGrad
#: returns waveforms up to 0.03 % past the limit it is given, on a 4 us
#: raster, which make_arbitrary_grad's check then refuses.
_SOLVER_SLEW_MARGIN = 1e-3


class GradientAndSlew(NamedTuple):
    """Result of :func:`traj_to_grad`: gradient (Hz/m) and slew rate (Hz/m/s)."""

    g: np.ndarray
    slew: np.ndarray


def traj_to_grad(
    k: np.ndarray,
    raster_time: float | None = None,
    *,
    time_optimal: bool = True,
    system=None,
    oversampling: int = 8,
    start_at_zero: bool = True,
    end_at_zero: bool = True,
) -> GradientAndSlew:
    """Convert a k-space trajectory to gradient and slew-rate waveforms.

    By default, the input specifies trajectory geometry. MRArbGrad computes
    a time parameterization under vector gradient amplitude and slew-rate
    constraints, so the input and output lengths may differ. With
    ``time_optimal=False``, the input samples are interpreted as uniformly
    spaced in time on the gradient raster and differentiated without limit
    enforcement.

    Parameters
    ----------
    k : numpy.ndarray
        K-space trajectory, **time last**: shape ``(n,)``, ``(2, n)`` or
        ``(3, n)``, in 1/m.
    raster_time : float, default=None
        Gradient raster (s). Defaults to the system's.
    time_optimal : bool, default=True
        Re-parameterise the path within the limits rather than differentiate it.
    system : pypulseqpp.Opts, default=None
        System limits; supplies ``max_grad``, ``max_slew`` and, when ``raster_time`` is
        omitted, the raster.
    oversampling : int, default=8
        Internal oversampling factor, used only with ``time_optimal=True``.
    start_at_zero, end_at_zero : bool, default=True
        Ramp the waveform up from and back down to zero amplitude; read only
        when ``time_optimal``.

    Returns
    -------
    g : numpy.ndarray
        Gradient waveform (Hz/m), time last like ``k``.
    slew : numpy.ndarray
        Slew rate (Hz/m/s), one value per gradient sample, shaped like ``g``.

    Notes
    -----
    The time-optimal solver also accounts for the specified PNS model and
    mechanical resonance bands. With ``pns_model``, it evaluates the maximum
    modelled PNS response across cyclic channel-axis assignments for
    axis-dependent models, and locally reduces the slew-rate limit over
    three chronaxies (1 ms for SAFE) before any sample
    exceeding the target ``MAX_PNS_DERATE * pns_limit``, with a 1% convergence
    tolerance. With ``forbidden_bands``, the solver checks the waveform spectrum
    on each axis over 20 ms windows. For a failing band, it lowers the gradient
    amplitude limit where the gradient vector's rotation frequency
    ``|g x dg/dt| / (2 pi |g|^2)`` lies within the band, and can iteratively widen
    that interval. A band without a violation does not change the waveform.
    Both procedures use bounded iterations and do not establish that the
    result satisfies all system or scanner safety constraints.

    Examples
    --------
    An analytic spiral becomes a playable gradient:

    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> theta = np.linspace(0, 8 * np.pi, 2000)
    >>> radius = np.linspace(0, 250.0, 2000)
    >>> k = np.stack([radius * np.cos(theta), radius * np.sin(theta)])
    >>> g, slew = pp.traj_to_grad(k, system=system)
    >>> bool(np.abs(np.linalg.norm(g, axis=0)).max() <= system.max_grad * 1.001)
    True

    Then hand it to a factory per axis::

        gx = pp.make_arbitrary_grad("x", g[0], system=system)

    Differentiating instead, for a path already on the raster:

    >>> g, slew = pp.traj_to_grad(k, system=system, time_optimal=False)
    >>> g.shape[1] == k.shape[1] - 1
    True

    See Also
    --------
    make_arbitrary_grad : wrap one axis of the result as an event.
    """
    k = np.asarray(k, dtype=float)
    system = default_system(system)
    if raster_time is None:
        raster_time = system.grad_raster_time

    if not time_optimal:
        return GradientAndSlew(*_differentiate(k, raster_time))

    flat = k[None, :] if k.ndim == 1 else k
    # The solver wants a plane at minimum; a single axis rides in one of a pair.
    solved = flat if flat.shape[0] >= 2 else np.vstack([flat, np.zeros_like(flat)])
    limits = {
        "max_slew": system.max_slew * (1 - _SOLVER_SLEW_MARGIN),
        "max_grad": system.max_grad,
        "dt": raster_time,
        "oversampling": oversampling,
        "start_at_zero": start_at_zero,
        "end_at_zero": end_at_zero,
    }
    gradient = _solve(np.ascontiguousarray(solved.T), system, limits, _shaping(system))
    # The solver always works in three dimensions; give back the ones asked for.
    g = gradient.T[: flat.shape[0]]
    slew = np.diff(g, axis=-1, prepend=g[..., :1]) / raster_time
    if k.ndim == 1:
        return GradientAndSlew(g[0], slew[0])
    return GradientAndSlew(g, slew)


def _shaping(system) -> dict:
    """Arguments holding the solve to ``system``'s nerve model; empty without one."""
    model = getattr(system, "pns_model", None)
    if model is None:
        return {}
    from .safety._pns import _coefficients

    kind, safe, chronaxie = _coefficients(model)
    return {
        "pns_kind": kind,
        "safe": safe,
        "chronaxie": chronaxie,
        "pns_target": MAX_PNS_DERATE * system.pns_limit,
    }


#: Window (s), floor and line amplitude (mT/m) the waveform's spectrum is read
#: with: a scanner's own reading over 20 ms windows, whose wider main lobe is
#: the stricter one, its threshold for a band that states no amplitude, and
#: the line a band with a tolerance must hold before the tolerance applies.
_SPECTRUM_WINDOW = 20e-3
_SPECTRUM_FLOOR = 8.0
_SPECTRUM_LINE = 6.0


def _solve(path: np.ndarray, system, limits: dict, shaping: dict) -> np.ndarray:
    """Gradient ``(samples, 3)`` along ``path`` under the limits, the nerve model and the forbidden bands."""
    from . import _arbgrad

    bands = tuple(getattr(system, "forbidden_bands", ()))
    if not shaping and not bands:
        return _arbgrad.traj2grad(path, **limits)
    to_hz_per_m = 1e-3 * system.gamma
    return _cxx.shaped_trajectory_gradient(
        path,
        limits["max_slew"],
        limits["max_grad"],
        limits["dt"],
        limits["oversampling"],
        limits["start_at_zero"],
        limits["end_at_zero"],
        gamma=system.gamma,
        bands=[
            (float(b.f_min), float(b.f_max), float(b.tolerance) * to_hz_per_m)
            for b in bands
        ],
        spectrum_window=_SPECTRUM_WINDOW,
        spectrum_floor=_SPECTRUM_FLOOR * to_hz_per_m,
        spectrum_line=_SPECTRUM_LINE * to_hz_per_m,
        **shaping,
    )


def _differentiate(k: np.ndarray, raster_time: float) -> tuple[np.ndarray, np.ndarray]:
    """Finite difference of an already-rastered trajectory.

    The gradient falls between k-space points and the slew between gradient
    points, so the slew is averaged back onto the gradient samples.
    """
    g = (k[..., 1:] - k[..., :-1]) / raster_time
    between = (g[..., 1:] - g[..., :-1]) / raster_time

    slew = np.zeros((*between.shape[:-1], between.shape[-1] + 1))
    slew[..., 0] = between[..., 0]
    slew[..., 1:-1] = 0.5 * (between[..., :-1] + between[..., 1:])
    slew[..., -1] = between[..., -1]
    return g, slew
