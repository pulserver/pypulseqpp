"""Gradient amplitude, slew-rate, continuity, mechanical-resonance, PNS, acoustic and SAR checks.

The gradient checks evaluate the waveforms after each block's rotation.
These checks do not establish scanner or patient safety.
"""

from __future__ import annotations

from types import SimpleNamespace

from .. import _ext as _cxx
from ._acoustic import (
    AcousticResponse,
    a_weighting,
    check_spl,
    read_acoustic_response,
)
from ._pns import ChronaxieModel, check_pns, read_safe_model
from ._resonance import (
    ForbiddenBand,
    check_mech_resonance,
    mech_resonance_spectrum,
    read_forbidden_bands,
)
from ._sar import VopModel, check_sar, example_vops, read_vops
from ._shaping import allowed_frequency, pns_limited_slew

__all__ = [
    "AcousticResponse",
    "ChronaxieModel",
    "ForbiddenBand",
    "VopModel",
    "a_weighting",
    "allowed_frequency",
    "check_grad_continuity",
    "check_max_grad",
    "check_max_slew",
    "check_mech_resonance",
    "check_pns",
    "check_sar",
    "check_spl",
    "example_vops",
    "mech_resonance_spectrum",
    "pns_limited_slew",
    "read_acoustic_response",
    "read_forbidden_bands",
    "read_safe_model",
    "read_vops",
]


def _limits(seq, system):
    chosen = system if system is not None else seq.system
    if chosen is None:
        raise ValueError(
            "no system limits available: build the Sequence with a system= "
            "argument, or pass one here"
        )
    return chosen


def _of(system, name, fallback=0.0):
    value = getattr(system, name, None)
    return fallback if value is None else float(value)


def check_max_grad(seq, system=None) -> tuple[bool, SimpleNamespace]:
    """Check the peak gradient amplitude against ``max_grad``.

    Parameters
    ----------
    seq : Sequence
        Sequence to check.
    system : pypulseqpp.Opts, default=None
        Source of ``max_grad`` (Hz/m); ``seq.system`` when ``None``.

    Returns
    -------
    is_ok : bool
        True when the largest per-axis amplitude does not exceed ``max_grad``.
        Always True when ``max_grad`` is not positive.
    report : SimpleNamespace
        ``limit``, largest individual-axis peak (``per_axis``), simultaneous vector peak
        (``vector``) and individual x, y and z peaks (``axes``).

    Raises
    ------
    ValueError
        If neither ``system`` nor ``seq.system`` is available.

    Notes
    -----
    Each block's rotation is applied before per-axis peaks are evaluated. Only
    the largest per-axis peak is compared with the limit; a nonpositive limit
    disables the check. The vector peak is the largest simultaneous Euclidean
    magnitude over the three axes; it is reported but not compared
    with a limit, and it is not the norm of independently attained axis peaks.

    ``report``: each peak has a ``value`` in Hz/m, a 1-based ``block`` index and an ``axis`` (``'x'``, ``'y'`` or ``'z'``).


    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_trapezoid("x", area=500, duration=1e-3, system=system))
    >>> ok, report = pp.safety.check_max_grad(seq)
    >>> bool(ok)
    True
    """
    limits = _limits(seq, system)
    limit = _of(limits, "max_grad")
    found = _cxx.max_gradient(seq._native)

    report = SimpleNamespace(
        limit=limit,
        per_axis=_peak(found["per_axis"]),
        vector=_peak(found["vector"]),
        axes=[_peak(peak) for peak in found["axes"]],
    )
    return (limit <= 0.0 or report.per_axis.value <= limit), report


def check_max_slew(seq, system=None) -> tuple[bool, SimpleNamespace]:
    """Check the within-block slew rate against ``max_slew``.

    Parameters
    ----------
    seq : Sequence
        Sequence to check.
    system : pypulseqpp.Opts, default=None
        Source of ``max_slew`` (Hz/m/s) and ``grad_raster_time`` (s);
        ``seq.system`` when ``None``.

    Returns
    -------
    is_ok : bool
        True when the largest per-axis slew rate does not exceed ``max_slew``.
        Always True when ``max_slew`` is not positive.
    report : SimpleNamespace
        ``limit``, maximum per-axis and vector peaks (``per_axis``, ``vector``),
        and separate x, y and z peaks (``axes``), all in Hz/m/s.

    Raises
    ------
    ValueError
        If neither ``system`` nor ``seq.system`` is available.

    Notes
    -----
    Slew rates are evaluated within each block after its rotation;
    boundaries between blocks are not covered. Only the largest per-axis peak
    is compared with the limit; a nonpositive limit disables the check. The
    vector slew rate is the largest simultaneous Euclidean magnitude, reported
    but not compared with a limit. Use :func:`check_grad_continuity` for
    transitions between blocks.

    ``report``: peaks carry the same fields as in :func:`check_max_grad`.


    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_trapezoid("x", area=500, duration=1e-3, system=system))
    >>> ok, report = pp.safety.check_max_slew(seq)
    >>> bool(ok)
    True
    """
    limits = _limits(seq, system)
    limit = _of(limits, "max_slew")
    raster = _of(limits, "grad_raster_time", 10e-6)
    found = _cxx.max_slew(seq._native, max_slew=limit, grad_raster_time=raster)

    report = SimpleNamespace(
        limit=limit,
        per_axis=_peak(found["per_axis"]),
        vector=_peak(found["vector"]),
        axes=[_peak(peak) for peak in found["axes"]],
    )
    return (limit <= 0.0 or report.per_axis.value <= limit), report


def check_grad_continuity(seq, system=None) -> tuple[bool, SimpleNamespace]:
    """Check gradient amplitude continuity across block boundaries.

    Parameters
    ----------
    seq : Sequence
        The sequence to check.
    system : pypulseqpp.Opts, default=None
        Source of the slew-rate limit ``max_slew`` (Hz/m/s) and gradient raster
        ``grad_raster_time`` (s); ``seq.system`` when ``None``.

    Returns
    -------
    is_ok : bool
        True when no block-boundary discontinuity is detected and the final
        gradient amplitude is zero on every axis.
    report : SimpleNamespace
        ``limit``, ``discontinuities`` and ``ends_at_zero``.

    Raises
    ------
    ValueError
        If neither ``system`` nor ``seq.system`` is available.

    Notes
    -----
    Endpoints are compared after each block's rotation.
    An absent gradient contributes zero amplitude. A discontinuity is
    evaluated over one gradient raster period, and the final amplitude on
    every axis must be zero. Block indices are 1-based, axes are zero-based
    integers, amplitudes are in Hz/m and slew rates in Hz/m/s.

    ``report``: each discontinuity names the ``block``, the ``axis``, the amplitudes
    ``before`` and ``after`` the boundary and the ``slew`` rate the step implies.


    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_trapezoid("x", area=500, duration=1e-3, system=system))
    >>> ok, report = pp.safety.check_grad_continuity(seq)
    >>> bool(ok)
    True
    """
    limits = _limits(seq, system)
    limit = _of(limits, "max_slew")
    raster = _of(limits, "grad_raster_time", 10e-6)
    found = _cxx.grad_continuity(seq._native, max_slew=limit, grad_raster_time=raster)

    report = SimpleNamespace(
        limit=limit,
        discontinuities=[SimpleNamespace(**jump) for jump in found["discontinuities"]],
        ends_at_zero=found["ends_at_zero"],
    )
    return (not report.discontinuities and report.ends_at_zero), report


def _peak(found: dict) -> SimpleNamespace:
    axis = found["axis"]
    return SimpleNamespace(
        value=found["value"],
        block=found["block"],
        axis="xyz"[axis] if 0 <= axis < 3 else None,
    )
