"""Peripheral nerve stimulation check under the SAFE or the chronaxie nerve model."""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from .. import _ext as _cxx
from ._physical import _gamma, _prescription


class ChronaxieModel(NamedTuple):
    """Rheobase-chronaxie nerve model.

    The response is normalised by ``rheobase / alpha``: a constant slew rate S over a
    duration tau gives ``S alpha tau / (rheobase (chronaxie + tau))``. The response
    kernel has a common time constant, ``chronaxie``, for all axes. The scaling factors
    ``rheobase`` and ``alpha`` may be specified globally or independently for each
    physical axis.

    Attributes
    ----------
    chronaxie : float
        Chronaxie (s).
    rheobase : float or tuple of float
        Rheobase (T/m/s), one value or one per physical axis.
    alpha : float or tuple of float
        Dimensionless response scale, one value or one per physical axis.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> model = pp.safety.ChronaxieModel(chronaxie=360e-6, rheobase=20.0)
    >>> model.alpha
    1.0
    """

    chronaxie: float
    rheobase: float | tuple[float, float, float]
    alpha: float | tuple[float, float, float] = 1.0


_SAFE_FIELDS = ("a1", "a2", "a3", "tau1", "tau2", "tau3", "stim_limit", "g_scale")


def read_safe_model(path: str | os.PathLike) -> SimpleNamespace:
    r"""Read a SAFE nerve model from a Siemens ``.asc`` hardware description.

    The file is parsed using upstream PyPulseq's ``readasc`` and ``asc_to_hw``. The returned structure matches ``pypulseq.utils.safe_pns_prediction.safe_example_hw()``:
    ``x``, ``y`` and ``z``, each with ``a1``-``a3``, ``tau1``-``tau3`` (ms),
    ``stim_limit`` (T/m/s) and ``g_scale``.

    Parameters
    ----------
    path : str or os.PathLike
        Siemens ``.asc`` hardware description.

    Returns
    -------
    types.SimpleNamespace
        The SAFE model, accepted as ``model`` by
        :func:`~pypulseqpp.safety.check_pns`.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import pypulseqpp as pp
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "gradient.asc"
    >>> lines = []
    >>> for axis in "XYZ":
    ...     for i in range(3):
    ...         lines += [f"flGSWDTau{axis}[{i}] = {0.2 + i}", f"flGSWDA{axis}[{i}] = {0.3}"]
    ...     lines += [f"flGSWDStimulationLimit{axis} = 30.0", f"flGSWDStimulationThreshold{axis} = 20.0",
    ...               f"asGPAParameters[0].sGCParameters.flGScaleFactor{axis} = 1.0"]
    >>> _ = path.write_text("\n".join(lines) + "\n")
    >>> hardware = pp.safety.read_safe_model(path)
    >>> hardware.x.stim_limit
    30.0
    """
    from pypulseq.utils.siemens.asc_to_hw import asc_to_hw
    from pypulseq.utils.siemens.readasc import readasc

    asc, _ = readasc(str(path))
    return asc_to_hw(asc)


#: What the chronaxie coefficients are when a SAFE model is the one in force:
#: a chronaxie, then a rheobase and an alpha per physical axis.
_NO_CHRONAXIE = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)


def _per_axis(value, name):
    """Return ``value`` as one float per physical axis.

    Raises
    ------
    ValueError
        If it is neither one value nor one per axis.
    """
    if isinstance(value, (int, float)):
        return (float(value),) * 3
    values = tuple(float(v) for v in value)
    if len(values) != 3:
        raise ValueError(f"{name} is one value or one per physical axis: {value!r}")
    return values


def _coefficients(model):
    """Return (kind, per-axis SAFE tuples, chronaxie tuple) for the binding."""
    if isinstance(model, (str, os.PathLike)):
        model = read_safe_model(model)
    if isinstance(model, Mapping):
        model = ChronaxieModel(**model)
    if isinstance(model, ChronaxieModel):
        coefficients = (
            float(model.chronaxie),
            *_per_axis(model.rheobase, "rheobase"),
            *_per_axis(model.alpha, "alpha"),
        )
        if min(coefficients) <= 0.0:
            raise ValueError("chronaxie, rheobase and alpha must be positive")
        return "chronaxie", [], coefficients

    axes = [getattr(model, axis, None) for axis in "xyz"]
    if any(axis is None for axis in axes):
        raise TypeError(
            "a PNS model is a ChronaxieModel, a SAFE description shaped like "
            "safe_example_hw(), or the path of a .asc file"
        )
    safe = []
    for name, axis in zip("xyz", axes, strict=True):
        missing = [
            field for field in _SAFE_FIELDS if getattr(axis, field, None) is None
        ]
        if missing:
            raise ValueError(f"SAFE axis {name} is missing {', '.join(missing)}")
        values = tuple(float(getattr(axis, field)) for field in _SAFE_FIELDS)
        if abs(sum(values[:3]) - 1.0) > 1e-3:
            raise ValueError(f"SAFE axis {name}: a1 + a2 + a3 must be 1")
        if values[6] <= 0.0:
            raise ValueError(f"SAFE axis {name}: stim_limit must be positive")
        safe.append(values)
    return "safe", safe, _NO_CHRONAXIE


def _pns(seq, model, rotation, system, keep_trace):
    kind, safe, chronaxie = _coefficients(model)
    found = _cxx.pns(
        seq._native,
        kind=kind,
        safe=safe,
        chronaxie=chronaxie,
        rotation=_prescription(rotation).tolist(),
        gamma=_gamma(seq, system),
        keep_trace=keep_trace,
    )
    return kind, found


def check_pns(
    seq, model, *, rotation=None, system=None, trace=False
) -> tuple[bool, SimpleNamespace]:
    """Check peripheral nerve stimulation against a SAFE or chronaxie model.

    Parameters
    ----------
    seq : Sequence
        Sequence to check.
    model : ChronaxieModel, mapping, SAFE description, or path
        A :class:`ChronaxieModel` or mapping of its fields, a SAFE description, or a
        ``.asc`` file.
    rotation : array_like, default=None
        3x3 prescription rotation from logical to physical axes, composed
        after each block's own rotation; identity (axial) when ``None``.
    system : pypulseqpp.Opts, default=None
        Source of the gyromagnetic ratio (Hz/T); ``seq.system`` when
        ``None``, then the default :class:`~pypulseqpp.Opts`.
    trace : bool, default=False
        Include the time-resolved response for diagnostic plotting.

    Returns
    -------
    is_ok : bool
        True when the axis-combined response, as a fraction of the model's
        threshold, stays below 1 at every sample.
    report : SimpleNamespace
        ``model``, ``raster``, ``samples``, ``peak`` and per-axis ``axes`` peaks; with
        ``trace``, the response.

    Raises
    ------
    TypeError
        If ``model`` is none of the accepted forms.
    ValueError
        If a chronaxie coefficient or a SAFE ``stim_limit`` is not positive, a
        SAFE axis lacks a field or its ``a1 + a2 + a3`` is not 1, or ``rotation`` is not a 3x3
        orthonormal matrix.

    Notes
    -----
    Gradient waveforms are sampled on the sequence's gradient raster, assuming zero
    initial amplitude. Slew rates are finite differences between successive samples
    divided by the raster interval. For the chronaxie model, gradient samples are taken
    at interval endpoints, giving the slew rate within each interval and the exact
    convolution at its endpoint, where the response to a ramp peaks. SAFE samples
    interval centres, consistent with upstream PyPulseq's ``calc_pns``. The response is
    evaluated over the full sequence in a single pass, retaining each model's state in
    bounded memory.

    ``trace``: the trace has one value per gradient raster interval over the whole
    sequence: at its end under a chronaxie model, at its centre under SAFE.

    ``model``: a SAFE description is shaped like upstream's ``safe_example_hw()``; a
    file is read by :func:`read_safe_model`.

    ``report``: ``model`` is ``"safe"`` or ``"chronaxie"``; ``raster`` is in s; ``peak``
    is the largest root-sum-square response and ``axes`` the largest of each of x, y and
    z. Each peak contains ``value`` (fraction of threshold), ``time`` (s) and the
    1-based index ``block`` of the corresponding block. With ``trace=True``,
    the report includes sample times (s), the combined root-sum-square response
    and individual axis responses, each of length ``samples``.



    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_trapezoid("x", area=500, duration=1e-3, system=system))
    >>> model = pp.safety.ChronaxieModel(chronaxie=360e-6, rheobase=60.0)
    >>> ok, report = pp.safety.check_pns(seq, model)
    >>> bool(ok), report.model
    (True, 'chronaxie')
    """
    kind, found = _pns(seq, model, rotation, system, keep_trace=trace)
    report = SimpleNamespace(
        model=kind,
        raster=found["raster"],
        samples=found["samples"],
        peak=SimpleNamespace(**found["norm"]),
        axes=[
            SimpleNamespace(axis=name, **peak)
            for name, peak in zip("xyz", found["axes"], strict=True)
        ],
    )
    if trace:
        report.response = np.asarray(found["trace_norm"])
        report.time = (np.arange(report.response.size) + found["phase"]) * report.raster
        for axis, response in zip(report.axes, found["trace_axes"], strict=True):
            axis.response = np.asarray(response)
    return report.peak.value < 1.0, report
