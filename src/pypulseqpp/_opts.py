"""System limits and shared raster defaults."""

from __future__ import annotations

__all__ = [
    "MAX_B1_DERATE",
    "MAX_GRAD_DERATE",
    "MAX_PNS_DERATE",
    "MAX_SLEW_DERATE",
    "Opts",
    "apply_system_derates",
    "cap_system",
    "default_system",
    "module_system",
    "with_module_caps",
]

import copy as _copy
from collections.abc import Mapping as _Mapping

import pypulseq as _pp
from pypulseq.convert import convert as _convert

_B1_PER_UNIT_T = {"T": 1.0, "mT": 1e-3, "uT": 1e-6, "G": 1e-4}


def _b1_to_hz(value: float, unit: str, gamma: float) -> float:
    """Return a positive B1 amplitude ``value`` in ``unit`` as gamma B1 in Hz."""
    if unit != "Hz" and unit not in _B1_PER_UNIT_T:
        raise ValueError(
            f"b1_unit must be Hz or one of {sorted(_B1_PER_UNIT_T)}, got {unit!r}"
        )
    if not float(value) > 0.0:
        raise ValueError(f"max_b1 must be positive, got {value}")
    if unit == "Hz":
        return float(value)
    return float(value) * _B1_PER_UNIT_T[unit] * float(gamma)


class Opts(_pp.Opts):
    """PyPulseq system limits with shared raster defaults.

    The constructor accepts PyPulseq's parameters. Raster defaults are 20 us
    for the gradient and block duration rasters, 2 us for the RF and ADC
    rasters, and zero for the RF and ADC dead times and the RF ringdown time.
    Set the actual hardware timings before checking a sequence.

    Gradient amplitude and slew-rate limits are converted from ``grad_unit``
    and ``slew_unit`` to Hz/m and Hz/m/s. The gyromagnetic ratio ``gamma``
    is in Hz/T and ``B0`` in T. The peak RF amplitude limit ``max_b1`` is
    stored in Hz (gamma B1), after conversion from ``b1_unit`` (``Hz``,
    ``T``, ``mT``, ``uT`` by default, or ``G``). None indicates no RF limit.
    Excitation and refocusing modules adapt pulse duration to a design limit
    of :data:`MAX_B1_DERATE` times the base ``max_b1``.

    Segment timing parameters describe the constraints of a segmented scanner
    interpreter. In the pge2 terminology, ``segment_dead_time`` is dead time
    at the start of a stored segment and ``segment_ringdown_time`` is ringdown
    at its end. The ``rf_ssp_clearance`` and ``adc_ssp_clearance`` parameters
    specify minimum temporal separation between an RF pulse or ADC sample
    and an SSP-bearing sequencer event (a segment boundary, variable delay,
    or trigger output). Unlike per-block RF and ADC dead/ringdown times,
    these constraints apply only adjacent to such events.

    Modules enforce a quiet interval at the end of each repetition and each
    ZTE readout shell, with no gradients over the final
    ``segment_dead_time + segment_ringdown_time``, no RF for an additional
    ``rf_ssp_clearance`` and no ADC samples for an additional
    ``adc_ssp_clearance``. The minimum TR includes these intervals to allow
    consecutive segments to execute without interruption. With these constraints,
    a 3D fast-spin-echo train is also marked as a single packed section
    (:meth:`Sequence.pack_sections`). All four segment timing parameters
    default to zero, imposing no additional timing constraints.

    ``pns_model`` specifies the PNS model (:class:`~pypulseqpp.safety.ChronaxieModel`
    or a SAFE description accepted by :func:`~pypulseqpp.safety.check_pns`),
    ``pns_limit`` its response threshold fraction, and ``forbidden_bands``
    the scanner's mechanical resonance constraints
    (:class:`~pypulseqpp.safety.ForbiddenBand`). Modules designing periodic
    gradient trains use these constraints to select their period and ramp
    slew rate. Without either, the gradient design uses amplitude and
    slew-rate limits alone.

    Importing pypulseqpp installs these defaults for PyPulseq factories.
    Constructing an instance alone does not change the shared default.
    Use ``set_as_default()`` on the instance to install it as the process-wide
    PyPulseq default, or :meth:`Opts.reset_default` to restore pypulseqpp defaults.

    Parameters
    ----------
    adc_dead_time, rf_dead_time, rf_ringdown_time : float, default=0.0
        RF and ADC dead times and RF ringdown time (s), per block.
    adc_raster_time, rf_raster_time : float, default=2e-6
        ADC and RF rasters (s).
    block_duration_raster, grad_raster_time : float, default=2e-5
        Block-duration and gradient rasters (s).
    max_grad, max_slew : float, default=None
        Gradient amplitude and slew-rate limits, in ``grad_unit`` and
        ``slew_unit``.
    grad_unit : str, default='Hz/m'
        Unit of ``max_grad``.
    slew_unit : str, default='Hz/m/s'
        Unit of ``max_slew``.
    rise_time : float, default=None
        Gradient rise time (s), in place of ``max_slew``.
    gamma : float, default=None
        Gyromagnetic ratio (Hz/T).
    B0 : float, default=None
        Main field (T).
    max_b1 : float, default=None
        Peak B1 the transmit chain allows, in ``b1_unit``.
    b1_unit : str, default='uT'
        Unit of ``max_b1``.
    adc_samples_limit, adc_samples_divisor : int, default=None
        Maximum ADC sample count per event and required divisor of the count.
    segment_dead_time, segment_ringdown_time : float, default=0.0
        Dead time at the start and ringdown at the end of a stored segment (s).
    rf_ssp_clearance, adc_ssp_clearance : float, default=0.0
        Minimum temporal separation (s) of RF pulses and ADC samples from an
        SSP-bearing event.
    pns_model : ChronaxieModel or SAFE description, default=None
        Nerve model of the scanner.
    pns_limit : float, default=1.0
        Largest nerve response, as a fraction of threshold.
    forbidden_bands : iterable of ForbiddenBand, default=()
        Mechanical resonances of the gradient coil.

    Raises
    ------
    ValueError
        If ``max_b1`` is not positive or ``b1_unit`` is not one listed, or a
        segment time or SSP clearance is negative, or ``pns_limit`` is not positive.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> system.max_grad
    1703040.0
    >>> system.grad_raster_time, system.rf_raster_time
    (2e-05, 2e-06)
    >>> round(pp.Opts(max_b1=11.2).max_b1, 1), pp.Opts().max_b1
    (476.9, None)
    """

    def __init__(
        self,
        adc_dead_time: float | None = 0.0,
        adc_raster_time: float | None = 2e-6,
        block_duration_raster: float | None = 20e-6,
        gamma: float | None = None,
        grad_raster_time: float | None = 20e-6,
        grad_unit: str = "Hz/m",
        max_grad: float | None = None,
        max_slew: float | None = None,
        rf_dead_time: float | None = 0.0,
        rf_raster_time: float | None = 2e-6,
        rf_ringdown_time: float | None = 0.0,
        adc_samples_limit: int | None = None,
        adc_samples_divisor: int | None = None,
        rise_time: float | None = None,
        slew_unit: str = "Hz/m/s",
        B0: float | None = None,
        max_b1: float | None = None,
        b1_unit: str = "uT",
        segment_dead_time: float = 0.0,
        segment_ringdown_time: float = 0.0,
        rf_ssp_clearance: float = 0.0,
        adc_ssp_clearance: float = 0.0,
        pns_model=None,
        pns_limit: float = 1.0,
        forbidden_bands=(),
    ) -> None:
        # Every raster is passed on explicitly rather than left None, which
        # upstream would fill from the shared default -- and the shared
        # default is what this class is being constructed to become.
        super().__init__(
            adc_dead_time=adc_dead_time,
            adc_raster_time=adc_raster_time,
            block_duration_raster=block_duration_raster,
            gamma=gamma,
            grad_raster_time=grad_raster_time,
            grad_unit=grad_unit,
            max_grad=max_grad,
            max_slew=max_slew,
            rf_dead_time=rf_dead_time,
            rf_raster_time=rf_raster_time,
            rf_ringdown_time=rf_ringdown_time,
            adc_samples_limit=adc_samples_limit,
            adc_samples_divisor=adc_samples_divisor,
            rise_time=rise_time,
            slew_unit=slew_unit,
            B0=B0,
        )
        self.max_b1 = None if max_b1 is None else _b1_to_hz(max_b1, b1_unit, self.gamma)
        if (
            min(
                segment_dead_time,
                segment_ringdown_time,
                rf_ssp_clearance,
                adc_ssp_clearance,
            )
            < 0.0
        ):
            raise ValueError(
                "the segment times and SSP clearances must not be negative"
            )
        self.segment_dead_time = float(segment_dead_time)
        self.segment_ringdown_time = float(segment_ringdown_time)
        self.rf_ssp_clearance = float(rf_ssp_clearance)
        self.adc_ssp_clearance = float(adc_ssp_clearance)
        if not float(pns_limit) > 0.0:
            raise ValueError("pns_limit must be positive")
        self.pns_model = pns_model
        self.pns_limit = float(pns_limit)
        self.forbidden_bands = tuple(forbidden_bands)

    @classmethod
    def reset_default(cls) -> None:
        """Install a fresh vendor-neutral system as the shared default."""
        cls().set_as_default()


Opts.reset_default()


def default_system(system: _pp.Opts | None) -> _pp.Opts:
    """Return ``system``, or the shared default system when it is ``None``.

    Parameters
    ----------
    system : Opts or None
        The system limits a caller prescribed, if any.

    Returns
    -------
    Opts
        ``system`` itself, or `Opts.default`.
    """
    return _pp.Opts.default if system is None else system


#: Fraction of the gradient amplitude limit a designed waveform may reach.
MAX_GRAD_DERATE = 0.9
#: Fraction of the slew-rate limit a designed waveform may reach.
MAX_SLEW_DERATE = 0.9
#: Fraction of the PNS limit a module's own periodic train may reach, leaving
#: room for the response the blocks around it add.
MAX_PNS_DERATE = 0.9
#: Fraction of the peak-B1 limit a designed pulse may reach.
MAX_B1_DERATE = 0.9


def apply_system_derates(
    opts: _pp.Opts,
    *,
    grad_derate: float = MAX_GRAD_DERATE,
    slew_derate: float = MAX_SLEW_DERATE,
    b1_derate: float = MAX_B1_DERATE,
) -> _pp.Opts:
    """Return a copy with gradient, slew and peak-B1 limits scaled from their base values.

    The copy retains the original limits, so applying derating repeatedly
    does not compound the scaling. Absolute ceilings applied by
    :func:`cap_system` are preserved when derating is repeated.

    Parameters
    ----------
    opts : Opts
        System limits. Not modified.
    grad_derate : float, default=MAX_GRAD_DERATE
        Fraction of the base ``max_grad`` to allow.
    slew_derate : float, default=MAX_SLEW_DERATE
        Fraction of the base ``max_slew`` to allow.
    b1_derate : float, default=MAX_B1_DERATE
        Fraction of the base ``max_b1`` to allow; an absent limit remains absent.

    Returns
    -------
    Opts
        The derated copy.

    See Also
    --------
    cap_system : the same copy-not-mutate contract, for an absolute ceiling.

    Notes
    -----
    The default fractions, :data:`MAX_GRAD_DERATE` and
    :data:`MAX_SLEW_DERATE`, leave a margin below the amplitude and slew-rate
    limits for waveforms designed on one axis at a time and played while
    other axes are active. :data:`MAX_B1_DERATE` keeps a designed pulse's
    peak below the transmit chain's limit; the excitation and refocusing
    modules fit their pulses to it whether or not the system was derated.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> opts = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> derated = pp.apply_system_derates(opts)
    >>> derated.max_grad == 0.9 * opts.max_grad
    True
    >>> derated is opts
    False

    The caller's own limits are untouched, and repeating does not compound:

    >>> pp.apply_system_derates(derated).max_grad == derated.max_grad
    True
    >>> b1 = pp.apply_system_derates(pp.Opts(max_b1=11.2))
    >>> round(b1.max_b1 / b1.gamma * 1e6, 2), pp.apply_system_derates(b1).max_b1 == b1.max_b1
    (10.08, True)

    A ceiling below the derated limit survives a second derate:

    >>> capped = pp.cap_system(derated, max_grad=30)
    >>> pp.apply_system_derates(capped).max_grad == capped.max_grad
    True
    """
    derated = _copy.copy(opts)
    fractions = {"max_grad": grad_derate, "max_slew": slew_derate}
    if getattr(opts, "max_b1", None) is not None:
        fractions["max_b1"] = b1_derate
    for name, fraction in fractions.items():
        base = f"_base_{name}"
        if not hasattr(derated, base):
            setattr(derated, base, float(getattr(opts, name)))
        value = getattr(derated, base) * float(fraction)
        setattr(derated, name, min(value, getattr(derated, f"_ceiling_{name}", value)))
    return derated


def b1_design_limit(opts: _pp.Opts) -> float | None:
    """Return the peak RF design limit (Hz), with B1 derating applied once.

    If :func:`apply_system_derates` has already been applied, return the
    current ``max_b1``. Otherwise return :data:`MAX_B1_DERATE` times
    ``max_b1``. Return None if the system has no RF limit (including a
    plain ``pypulseq.Opts``).

    Parameters
    ----------
    opts : Opts
        System limits.

    Returns
    -------
    float or None
        The peak a designed pulse may reach (Hz), or ``None`` for no limit.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_b1=11.2)
    >>> from pypulseqpp._opts import b1_design_limit
    >>> b1_design_limit(system) == b1_design_limit(pp.apply_system_derates(system))
    True
    >>> round(b1_design_limit(system) / system.gamma * 1e6, 2)
    10.08
    """
    limit = getattr(opts, "max_b1", None)
    if limit is None:
        return None
    if hasattr(opts, "_base_max_b1"):
        return float(limit)
    return MAX_B1_DERATE * float(limit)


def cap_system(
    opts: _pp.Opts,
    *,
    max_grad: float | None = None,
    max_slew: float | None = None,
    grad_unit: str = "mT/m",
    slew_unit: str = "T/m/s",
    max_b1: float | None = None,
    b1_unit: str = "uT",
) -> _pp.Opts:
    """Return a copy with gradient, slew and RF limits lowered to the specified ceilings.

    Parameters
    ----------
    opts : Opts
        System limits. Not modified.
    max_grad : float, default=None
        Gradient amplitude ceiling, in ``grad_unit``; the limit is unchanged
        when None or already lower.
    max_slew : float, default=None
        Slew-rate ceiling, in ``slew_unit``; as ``max_grad``.
    grad_unit : str, default='mT/m'
        Unit of ``max_grad``.
    slew_unit : str, default='T/m/s'
        Unit of ``max_slew``.
    max_b1 : float, default=None
        Peak RF amplitude ceiling in ``b1_unit``; also sets a limit if the
        original system has no RF limit.
    b1_unit : str, default='uT'
        Unit of ``max_b1``: ``Hz`` (gamma B1), ``T``, ``mT``, ``uT`` or ``G``.

    Returns
    -------
    Opts
        The capped copy.

    Notes
    -----
    For a system previously derated by :func:`apply_system_derates`, each limit
    is the minimum of the derated base limit and the absolute ceiling. Further
    derating scales the base limit rather than the ceiling.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pypulseq.convert import convert
    >>> system = pp.Opts(max_grad=80, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s")
    >>> capped = pp.cap_system(system, max_grad=40, max_slew=150)
    >>> capped is system
    False
    >>> round(convert(from_value=capped.max_grad, from_unit="Hz/m", to_unit="mT/m", gamma=capped.gamma))
    40
    """
    capped = _copy.copy(opts)
    ceilings = {}
    if max_grad is not None:
        ceilings["max_grad"] = _convert(
            from_value=float(max_grad),
            from_unit=grad_unit,
            to_unit="Hz/m",
            gamma=opts.gamma,
        )
    if max_slew is not None:
        ceilings["max_slew"] = _convert(
            from_value=float(max_slew),
            from_unit=slew_unit,
            to_unit="Hz/m/s",
            gamma=opts.gamma,
        )
    if max_b1 is not None:
        ceilings["max_b1"] = _b1_to_hz(max_b1, b1_unit, opts.gamma)
    for name, ceiling in ceilings.items():
        held = getattr(opts, name, None)
        setattr(capped, name, ceiling if held is None else min(float(held), ceiling))
        # A derated limit keeps its base; the ceiling is kept beside it, so
        # derating again leaves the cap in place.
        if hasattr(capped, f"_base_{name}"):
            kept = getattr(capped, f"_ceiling_{name}", ceiling)
            setattr(capped, f"_ceiling_{name}", min(kept, ceiling))
    return capped


#: Keywords of :func:`cap_system` a module ceiling may hold.
_MODULE_CAP_KEYS = frozenset(
    ("max_grad", "max_slew", "grad_unit", "slew_unit", "max_b1", "b1_unit")
)


def with_module_caps(
    opts: _pp.Opts, caps: _Mapping[str, _Mapping[str, float | str]]
) -> _pp.Opts:
    """Copy system limits with role-specific sequence module ceilings.

    A module role is its class name or explicit ``role`` argument
    (:class:`~pypulseqpp.sequences.SequenceModule`). :func:`module_system`
    applies the ceilings for that role, if present, to the copied system.
    Modules without role-specific ceilings use the copied limits unchanged.

    Parameters
    ----------
    opts : Opts
        System limits. Not modified.
    caps : mapping of str to mapping
        Per role, keyword arguments of :func:`cap_system`: ``max_grad``, ``max_slew``,
        ``max_b1`` and their units.

    Returns
    -------
    Opts
        The copy.

    Raises
    ------
    ValueError
        If a ceiling names a keyword :func:`cap_system` does not take.

    Notes
    -----
    The entries in ``caps`` replace any existing ceilings of the corresponding
    roles. Other roles retain their existing ceilings.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=80, grad_unit="mT/m")
    >>> capped = pp.with_module_caps(system, {"LineReadout2D": {"max_grad": 40}})
    >>> pp.module_system(capped, "LineReadout2D").max_grad < capped.max_grad
    True
    >>> pp.module_system(capped, "SpatialSelectiveExcitation") is capped
    True
    """
    held = dict(getattr(opts, "module_caps", None) or {})
    for role, ceiling in caps.items():
        unknown = set(ceiling) - _MODULE_CAP_KEYS
        if unknown:
            raise ValueError(
                f"the ceilings of role {role!r} name {sorted(unknown)}, "
                f"which cap_system does not take"
            )
        held[str(role)] = dict(ceiling)
    capped = _copy.copy(opts)
    capped.module_caps = held
    return capped


def module_system(opts: _pp.Opts, role: str) -> _pp.Opts:
    """Return the system limits for sequence modules of the specified role.

    Parameters
    ----------
    opts : Opts
        System limits, possibly including :func:`with_module_caps` ceilings.
    role : str
        The module's role: its class name, or the ``role`` it was constructed
        with.

    Returns
    -------
    Opts
        ``opts`` if no ceiling is defined for ``role``; otherwise a copy capped
        by :func:`cap_system`, retaining ceilings for every role.
    """
    ceiling = (getattr(opts, "module_caps", None) or {}).get(role)
    return opts if ceiling is None else cap_system(opts, **ceiling)
