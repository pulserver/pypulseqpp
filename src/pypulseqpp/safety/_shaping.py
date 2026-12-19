"""Period and slew choices for a module's periodic gradient train, from the scanner's bands and nerve model."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Sequence

import numpy as np

from ._pns import check_pns
from ._resonance import ForbiddenBand

#: Half-width (Hz) added to either side of a band: the main lobe of a 40 ms
#: Hann window, over which a line outside the band still reads inside it.
BAND_MARGIN_HZ = 50.0

# Logical x onto physical x, y and z in turn, so a train is judged on every axis
# the prescription could turn it onto.
_ONTO_EACH_AXIS = (
    np.eye(3),
    np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
)


def _guarding(
    bands: Iterable[ForbiddenBand], harmonics: Sequence[int], amplitude: float
) -> list[tuple[int, float, float]]:
    """Return ``(harmonic, f_min, f_max)`` for each band a harmonic's amplitude exceeds."""
    found = []
    for band in bands:
        for harmonic in harmonics:
            if amplitude / harmonic > float(band.tolerance):
                found.append((int(harmonic), float(band.f_min), float(band.f_max)))
    return found


def allowed_frequency(
    frequency: float,
    bands: Iterable[ForbiddenBand],
    *,
    harmonics: Sequence[int] = (1,),
    amplitude: float = math.inf,
    margin: float = BAND_MARGIN_HZ,
) -> float:
    """Return the highest fundamental frequency, at most ``frequency``, whose harmonics clear every band.

    A band guards every axis, whatever axis it names: a module does not know
    the prescription rotation that turns its logical axes onto physical ones.
    Harmonic ``h`` is taken at ``amplitude / h``, the bound of a square wave's,
    and a band whose tolerance it does not exceed is not avoided.

    Parameters
    ----------
    frequency : float
        Fundamental frequency of the train as designed (Hz).
    bands : iterable of ForbiddenBand
        The scanner's forbidden bands.
    harmonics : sequence of int, default=(1,)
        Harmonics of the fundamental to keep out of the bands.
    amplitude : float, default=math.inf
        Amplitude of the fundamental (mT/m); infinite avoids every band.
    margin : float, default=BAND_MARGIN_HZ
        Distance (Hz) a harmonic keeps from a band's edges.

    Returns
    -------
    float
        ``frequency`` if it clears every band, else the next lower frequency that does.

    Raises
    ------
    ValueError
        If ``frequency`` is not positive, or no positive frequency below it
        clears the bands.

    Notes
    -----
    Return value: the lowest offending harmonic is put ``margin`` below the band it
    falls in, and the frequency lowered again until no harmonic falls in any band.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> band = pp.safety.ForbiddenBand(axis=None, f_min=900.0, f_max=1100.0, tolerance=0.0)
    >>> pp.safety.allowed_frequency(1000.0, [band]) < 900.0
    True
    """
    if not frequency > 0.0:
        raise ValueError("frequency must be positive")
    guarded = _guarding(bands, harmonics, amplitude)
    chosen = float(frequency)
    # Each pass only lowers the frequency, below at least one more band edge.
    for _ in range(len(guarded) + 1):
        lowered = chosen
        for harmonic, f_min, f_max in guarded:
            if f_min - margin < harmonic * lowered < f_max + margin:
                lowered = (f_min - margin) / harmonic
        if lowered == chosen:
            return chosen
        if not lowered > 0.0:
            break
        chosen = lowered
    raise ValueError(
        f"no fundamental frequency at or below {frequency:.1f} Hz clears the "
        "forbidden bands"
    )


# Slew rates found by remembered_slew, most recent last.
_SLEWS: OrderedDict[Hashable, float | ValueError] = OrderedDict()
_SLEWS_KEPT = 512
_SLEWS_LOCK = threading.Lock()


def remembered_slew(key: Hashable, system, find: Callable[[], float]) -> float:
    """Return ``find()``, remembered by ``key`` and the limits of ``system``.

    ``key`` must hold everything ``find`` designs its train from besides
    ``system``, as values compared by equality (see :func:`hashable`). A
    ``ValueError`` from ``find``, a train the limits cannot design, is
    remembered and raised again. The most recent results are kept for the
    life of the process.
    """
    full = (key, hashable(vars(system)))
    with _SLEWS_LOCK:
        found = _SLEWS.get(full)
        if found is not None:
            _SLEWS.move_to_end(full)
    if found is None:
        try:
            found = find()
        except ValueError as error:
            found = error
        with _SLEWS_LOCK:
            _SLEWS[full] = found
            while len(_SLEWS) > _SLEWS_KEPT:
                _SLEWS.popitem(last=False)
    if isinstance(found, ValueError):
        raise found
    return found


def hashable(value) -> Hashable:
    """Return ``value`` as a key equal for equal values: arrays by shape, type and bytes, mappings by sorted items."""
    if isinstance(value, np.ndarray):
        return ("array", value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, dict):
        return tuple(sorted((str(k), hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(hashable(v) for v in value)
    if isinstance(value, (bool, int, float, str, type(None), np.generic)):
        return value
    return repr(value)


def pns_limited_slew(
    build: Callable[[float], Sequence[Sequence]],
    system,
    *,
    slew_min: float | None = None,
    steps: int = 8,
) -> float:
    """Estimate the maximum slew rate satisfying the periodic train's PNS target.

    The target is :data:`~pypulseqpp.MAX_PNS_DERATE` of ``system.pns_limit``,
    reserving margin for the other blocks in the repetition. The train is
    evaluated on each physical axis; the maximum predicted response is used.
    Assuming the response increases with slew rate, each iteration fits
    ``A S / (S + x)`` to the previous two evaluations and selects the slew
    rate for the target response, constrained to the current bracket.

    Parameters
    ----------
    build : callable
        Takes a slew rate (Hz/m/s) and returns the train's blocks, each a
        sequence of events, designed under that slew rate.
    system : pypulseqpp.Opts
        System limits, carrying ``max_slew``, ``pns_model`` and ``pns_limit``.
    slew_min : float, default=None
        Lowest slew rate returned (Hz/m/s); a quarter of ``max_slew`` when
        ``None``.
    steps : int, default=8
        Maximum number of slew-rate evaluations after ``max_slew``.

    Returns
    -------
    float
        Highest slew rate keeping the train under target, at least ``slew_min``.

    Notes
    -----
    Return value: ``system.max_slew`` is returned when the train designed under it
    stays under target or the system carries no nerve model; otherwise the search stops
    within 2 % of the target or 3 % of ``max_slew`` where the steps allow. If the train exceeds the target at ``slew_min``, the function returns that
    lower bound. The whole-sequence check remains necessary.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> model = pp.safety.ChronaxieModel(chronaxie=360e-6, rheobase=20.0)
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s", pns_model=model)
    >>> def build(slew):
    ...     lobe = pp.make_trapezoid("x", amplitude=0.5 * system.max_grad, rise_time=0.5 * system.max_grad / slew,
    ...                              flat_time=1e-3, system=system)
    ...     return [[lobe]] * 20
    >>> pp.safety.pns_limited_slew(build, system) <= system.max_slew
    True
    """
    from .. import _opts
    from .._sequence import Sequence as _Sequence

    model = getattr(system, "pns_model", None)
    slew_max = float(system.max_slew)
    if model is None:
        return slew_max
    target = _opts.MAX_PNS_DERATE * float(system.pns_limit)

    def response(slew: float) -> float:
        train = _Sequence(system)
        for block in build(slew):
            train.add_block(*block)
        return max(
            check_pns(train, model, rotation=onto, system=system)[1].peak.value
            for onto in _ONTO_EACH_AXIS
        )

    first = response(slew_max)
    if first <= target:
        return slew_max
    floor = 0.25 * slew_max if slew_min is None else float(slew_min)
    # A train's response follows A S / (S + x) in its slew rate S closely; the
    # fit through the last two readings proposes the next slew rate, held to
    # the bracket a bisection would keep and never below the floor, under
    # which a train is not designed: two slew rates the raster rounds to one
    # train read alike, and the fit through them reaches the target near zero.
    low, high = 0.0, slew_max
    readings = [(slew_max, first)]
    slew = max(slew_max * target / first, floor)
    for _ in range(int(steps)):
        reading = response(slew)
        readings.append((slew, reading))
        if reading <= target:
            low = slew
            if reading >= 0.98 * target:
                return slew
        else:
            high = slew
        if low and high - low < 0.03 * slew_max:
            return low
        bottom = max(low, floor)
        if high <= bottom:
            break
        proposed = _proposed_slew(readings[-2], readings[-1], target)
        slew = proposed if bottom < proposed < high else 0.5 * (bottom + high)
    return max(low, floor)


def _proposed_slew(earlier, later, target):
    """Slew rate where ``A S / (S + x)`` through two ``(slew, response)`` readings reaches ``target``; NaN where the fit does not."""
    (s1, r1), (s2, r2) = earlier, later
    if r1 == r2 or s1 == s2:
        return math.nan
    bend = r1 / s1 - r2 / s2
    if abs(bend) <= 1e-12 * abs(r1 / s1):
        # A response proportional to the slew rate: x is unbounded.
        return 0.995 * target * s2 / r2
    x = (r2 - r1) / bend
    amplitude = r1 * (s1 + x) / s1
    if x > 0.0 and amplitude > target:
        return 0.995 * target * x / (amplitude - target)
    return math.nan
