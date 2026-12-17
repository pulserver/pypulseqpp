"""Gradient factories in imaging terms, concatenation and wave-encoding waveforms.

Gradient areas are in 1/m and amplitudes in Hz/m unless a docstring says
otherwise.
"""

from __future__ import annotations

__all__ = [
    "concatenate_gradients",
    "make_crusher",
    "make_phase_blip",
    "make_phase_encoding",
    "make_wave_gradients",
]

from typing import Any, NamedTuple

import numpy as np

from . import _events
from ._opts import default_system


class Crusher(NamedTuple):
    """Result of :func:`make_crusher`: the event and its corner times (s) and amplitudes (Hz/m)."""

    grad: Any
    times: np.ndarray
    amplitudes: np.ndarray


def concatenate_gradients(*grads: Any, system=None):
    """Concatenate gradients on one channel without modifying the inputs.

    The first gradient keeps its delay; subsequent gradients
    start when the preceding gradient ends.

    Parameters
    ----------
    *grads : GradEvent or TrapEvent or None
        Gradients on the **same** channel, in play order. ``None`` is skipped.
    system : pypulseqpp.Opts, default=None
        System limits.

    Returns
    -------
    GradEvent
        The gradients concatenated into a single event, or the sole gradient
        unchanged when only one is given.

    Raises
    ------
    ValueError
        If no gradient is given, or they are not all on one channel.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> select = pp.make_trapezoid("z", area=200.0, duration=2e-3, system=system)
    >>> rephase = pp.make_trapezoid("z", area=-100.0, duration=1e-3, system=system)
    >>> merged = pp.concatenate_gradients(select, rephase, system=system)
    >>> round(pp.calc_duration(merged), 6) == round(
    ...     pp.calc_duration(select) + pp.calc_duration(rephase), 6
    ... )
    True

    The inputs keep their own delays:

    >>> float(rephase.delay)
    0.0
    """
    from . import add_gradients, calc_duration, scale_grad

    events = [grad for grad in grads if grad is not None]
    if not events:
        raise ValueError("concatenate_gradients needs at least one gradient")
    channels = {grad.channel for grad in events}
    if len(channels) != 1:
        raise ValueError(
            f"all gradients must be on one channel, got {sorted(channels)}"
        )
    if len(events) == 1:
        return events[0]

    system = default_system(system)
    placed = [events[0]]
    offset = calc_duration(events[0])
    for grad in events[1:]:
        # scale_grad(1.0) is a copy; the input keeps its own delay.
        shifted = scale_grad(grad, 1.0, system=system)
        shifted.delay = float(shifted.delay) + offset
        placed.append(shifted)
        offset += calc_duration(grad)
    return add_gradients(placed, system=system)


def make_phase_encoding(
    channel: str, resolution: float, system=None, duration: float | None = None
):
    """Create a positive phase-encode template of area ``1 / (2 * resolution)``.

    This positive template has the magnitude of the maximum phase-encoding
    area required for the specified resolution. Scale the amplitude for each view.

    Parameters
    ----------
    channel : str
        Gradient channel (``"x"``, ``"y"`` or ``"z"``).
    resolution : float
        Target resolution along ``channel`` (m) -- ``fov / matrix`` for an
        in-plane encode, the partition spacing for a 3D slab encode.
    system : pypulseqpp.Opts, default=None
        System limits.
    duration : float, default=None
        Force a duration (s); the default is the shortest feasible.

    Returns
    -------
    TrapEvent
        Trapezoid of area ``1 / (2 * resolution)`` (1/m).

    Raises
    ------
    ValueError
        If ``resolution`` is not positive.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> gy = pp.make_phase_encoding("y", 0.22 / 64, system=pp.Opts())
    >>> round(gy.area, 3)
    145.455

    The same call encodes a 3D slab's partitions, the resolution along ``z``
    being the partition spacing:

    >>> round(pp.make_phase_encoding("z", 1e-3, system=pp.Opts()).area, 1)
    500.0

    See Also
    --------
    make_phase_blip : the small step played between echoes of a train.
    """
    resolution = float(resolution)
    if not resolution > 0.0:
        raise ValueError(f"resolution must be > 0, got {resolution}")
    return _trapezoid(channel, 1.0 / (2.0 * resolution), system, duration)


def make_phase_blip(
    channel: str,
    fov: float,
    steps: float = 1.0,
    system=None,
    duration: float | None = None,
):
    """Create a phase-encode blip of area ``steps / fov`` for an echo train.

    The k-space line spacing is ``1 / fov``. For acceleration factor ``R``,
    ``steps=R`` specifies an advance of ``R`` lines. Negative values reverse
    the direction of the phase-encoding blip.

    Parameters
    ----------
    channel : str
        Gradient channel (``"x"``, ``"y"`` or ``"z"``).
    fov : float
        Field of view along ``channel`` (m).
    steps : float, default=1.0
        Displacement in units of the k-space line spacing ``1 / fov``.
        Must be nonzero; negative for a reverse blip.
    system : pypulseqpp.Opts, default=None
        System limits.
    duration : float, default=None
        Force a duration (s); the default is the shortest feasible.

    Returns
    -------
    TrapEvent
        Trapezoid of area ``steps / fov``.

    Raises
    ------
    ValueError
        If ``fov`` is not positive or ``steps`` is zero.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> round(pp.make_phase_blip("y", 0.24, steps=2, system=pp.Opts()).area, 3)
    8.333

    See Also
    --------
    make_phase_encoding : the full-area encode played once per shot.
    """
    fov = float(fov)
    if not fov > 0.0:
        raise ValueError(f"fov must be > 0, got {fov}")
    if steps == 0:
        raise ValueError("steps must be non-zero")
    return _trapezoid(channel, float(steps) / fov, system, duration)


def make_crusher(
    dephasing_cycles: float,
    voxel_size: float,
    channel: str,
    grad_start: float = 0.0,
    grad_end: float = 0.0,
    convert_to_arbitrary: bool = False,
    system=None,
):
    """Construct a crusher gradient with the specified dephasing across a voxel.

    The crusher has area ``dephasing_cycles / voxel_size`` (1/m). Its
    construction and return values follow
    :func:`~pypulseq.make_extended_trapezoid_area`. Nonzero ``grad_start``
    or ``grad_end`` permit continuity with an adjacent gradient event,
    for example a slice-selection gradient during a refocusing pulse.

    Parameters
    ----------
    dephasing_cycles : float
        Phase dispersion across ``voxel_size``, in cycles.
    voxel_size : float
        Voxel dimension along the gradient channel (m).
    channel : str
        Gradient channel (``"x"``, ``"y"`` or ``"z"``).
    grad_start, grad_end : float, default=0.0
        Amplitudes to begin and end at (Hz/m).
    convert_to_arbitrary : bool, default=False
        Return the gradient as an arbitrary waveform.
    system : pypulseqpp.Opts, default=None
        System limits.

    Returns
    -------
    grad : GradEvent
        The crusher; an arbitrary gradient when ``convert_to_arbitrary``.
    times : numpy.ndarray
        Vertex times (s).
    amplitudes : numpy.ndarray
        Vertex amplitudes (Hz/m).

    Raises
    ------
    ValueError
        If ``voxel_size`` or ``dephasing_cycles`` is not positive.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> crusher, times, amplitudes = pp.make_crusher(4.0, 5e-3, "z", system=system)
    >>> round(float(amplitudes[0])), round(float(amplitudes[-1]))
    (0, 0)

    Four cycles across a 5 mm voxel is an area of 800 per metre:

    >>> import numpy as np
    >>> round(float(np.trapezoid(amplitudes, times)), 6)
    800.0

    See Also
    --------
    make_hexagon_gradient_area : the same area without holding a plateau.
    """
    dephasing_cycles = float(dephasing_cycles)
    voxel_size = float(voxel_size)
    if not voxel_size > 0.0:
        raise ValueError(f"voxel_size must be > 0, got {voxel_size}")
    if not dephasing_cycles > 0.0:
        raise ValueError(f"dephasing_cycles must be > 0, got {dephasing_cycles}")

    from pypulseq.make_extended_trapezoid import make_extended_trapezoid
    from pypulseq.make_extended_trapezoid_area import make_extended_trapezoid_area

    system = default_system(system)
    area = dephasing_cycles / voxel_size
    key = (
        area,
        float(grad_start),
        float(grad_end),
        float(system.max_grad),
        float(system.max_slew),
        float(system.grad_raster_time),
    )
    solved = _CRUSHERS.get(key)
    if solved is None:
        grad, times, amplitudes = make_extended_trapezoid_area(
            area=area,
            channel=channel,
            grad_start=grad_start,
            grad_end=grad_end,
            convert_to_arbitrary=convert_to_arbitrary,
            system=system,
        )
        _CRUSHERS[key] = (np.copy(times), np.copy(amplitudes))
        if len(_CRUSHERS) > _CRUSHERS_KEPT:
            _CRUSHERS.pop(next(iter(_CRUSHERS)))
    else:
        # The corners solved for the area, on any channel: the gradient
        # make_extended_trapezoid_area builds from them.
        times, amplitudes = (np.copy(array) for array in solved)
        grad = make_extended_trapezoid(
            channel=channel,
            amplitudes=amplitudes,
            convert_to_arbitrary=convert_to_arbitrary,
            system=system,
            times=times,
        )
        times, amplitudes = grad.tt, grad.waveform
    return Crusher(_events.convert(grad), times, amplitudes)


#: The corner times and amplitudes of the crushers last solved for, by area,
#: end amplitudes and gradient limits: every channel of a spoiler, and every
#: module built under the same limits, asks for the same search.
_CRUSHERS: dict = {}
_CRUSHERS_KEPT = 256


def make_wave_gradients(
    flat_time: float,
    cycles: int,
    amplitude: float,
    *,
    sine_channel: str | None = "y",
    cosine_channel: str | None = "z",
    delay: float = 0.0,
    return_amplitude: bool = False,
    system=None,
):
    """Create self-balanced wave-encoding gradient events for one readout flat top.

    Sinusoidal gradients in quadrature on ``sine_channel`` and
    ``cosine_channel`` complete ``cycles`` periods over the readout flat top.
    In combination with the readout gradient, they produce the corkscrew
    k-space trajectory of wave-CAIPI [1]_.

    Each sinusoid is tapered at both ends with a raised-cosine envelope over
    one quarter period (rounded down to the gradient raster). An offset
    inside the envelope enforces zero net gradient area while preserving
    zero endpoint amplitudes. Amplitude scaling, including to zero, therefore
    does not change the required rewinder areas.

    Parameters
    ----------
    flat_time : float
        Readout flat-top duration (s), rounded to the nearest gradient raster
        interval (ties to even). The waveforms span this duration.
    cycles : int
        Sinusoid periods across the flat top.
    amplitude : float
        Upper bound on the nominal sinusoid amplitude, in **T/m** (not Hz/m).
    sine_channel : {"x", "y", "z"} or None, default='y'
        Channel of the sine; ``None`` omits it.
    cosine_channel : {"x", "y", "z"} or None, default='z'
        Channel of the cosine; ``None`` omits it.
    delay : float, default=0.0
        Start of the flat top within the block (s), normally the readout
        lobe's rise time.
    return_amplitude : bool, default=False
        Also return the nominal sinusoid amplitude after limit adjustment.
    system : Opts, default=None
        System limits.

    Returns
    -------
    sine, cosine : GradEvent or None
        Arbitrary gradients, ``None`` for an omitted channel.
    amplitude : float
        Adjusted nominal sinusoid amplitude (T/m), only with ``return_amplitude``.

    Raises
    ------
    ValueError
        If neither channel is given or both name the same one, if ``cycles``
        or ``amplitude`` is not positive, or if the flat top contains fewer than
        ``4 * cycles`` gradient raster periods.

    Notes
    -----
    The nominal sinusoid amplitude is reduced when necessary to satisfy
    ``system.max_slew`` and ``system.max_grad`` on the individual channels.
    The balancing offset can increase an actual waveform peak slightly above
    the nominal sinusoid amplitude.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> gy, gz = pp.make_wave_gradients(3e-3, 4, 10e-3)
    >>> played = [np.asarray(g.waveform) for g in (gy, gz)]
    >>> [abs(round(float(w.sum() - (w[0] + w[-1]) / 4), 6)) for w in played]
    [0.0, 0.0]

    References
    ----------
    .. [1] B Bilgic, B A Gagoski, S F Cauley et al., "Wave-CAIPI for highly
       accelerated 3D imaging", Magn Reson Med 2015;73:2152-2162.
       DOI 10.1002/mrm.25347.
    """
    channels = [c for c in (sine_channel, cosine_channel) if c is not None]
    if not channels:
        raise ValueError("a wave needs a sine channel, a cosine channel or both")
    if len(set(channels)) != len(channels):
        raise ValueError("the sine and the cosine need channels of their own")
    cycles = int(cycles)
    if cycles < 1:
        raise ValueError("wave cycles must be at least one")
    if amplitude <= 0:
        raise ValueError("wave amplitude must be positive")
    system = default_system(system)

    raster = system.grad_raster_time
    n_flat = round(flat_time / raster)
    # A quarter period is what each end is brought in over, so the sinusoid
    # needs whole periods and enough raster to shape their edges.
    n_edge = n_flat // (4 * cycles)
    if n_edge < 1:
        raise ValueError(
            f"{cycles} wave cycles need at least {4 * cycles} gradient raster periods "
            f"across the readout's flat top, which holds {n_flat}"
        )

    centres = (np.arange(n_flat) + 0.5) * raster
    envelope = np.ones(n_flat)
    edge = 0.5 * (1.0 - np.cos(np.pi * (np.arange(n_edge) + 0.5) / n_edge))
    envelope[:n_edge], envelope[-n_edge:] = edge, edge[::-1]

    rate = 2 * np.pi * cycles / (n_flat * raster)
    shapes = {
        channel: _balanced(wave(rate * centres), envelope)
        for channel, wave in ((sine_channel, np.sin), (cosine_channel, np.cos))
        if channel is not None
    }

    # The waveform is linear in its amplitude, so the slew per unit amplitude
    # is measured on the shape, through the corners an interpreter restores
    # from it and that the slew check reads.
    steepest = max(_steepest(shape) for shape in shapes.values()) / raster
    # The balancing offset lifts a shape's tallest sample a few percent above
    # one, so max_grad bounds the played peak rather than the amplitude.
    tallest = max(float(np.abs(shape).max()) for shape in shapes.values())
    peak = min(
        float(amplitude) * system.gamma,
        # Short of the limit by the rounding of the stored float32 samples.
        system.max_slew * (1.0 - 1e-5) / steepest,
        system.max_grad / tallest,
    )

    events = tuple(
        None
        if channel is None
        else _events.make_arbitrary_grad(
            channel=channel,
            waveform=peak * shapes[channel],
            first=0.0,
            last=0.0,
            delay=delay,
            system=system,
        )
        for channel in (sine_channel, cosine_channel)
    )
    if return_amplitude:
        return (*events, peak / system.gamma)
    return events


def _area(waveform: np.ndarray) -> float:
    """Area of a raster-centred waveform entered and left at zero, in raster units.

    Integrated along the line the scanner plays: zero at the edges and
    straight between the samples at the raster centres.
    """
    return float(waveform.sum() - 0.25 * (waveform[0] + waveform[-1]))


def _steepest(shape: np.ndarray) -> float:
    """Steepest slope of a raster-centred shape entered and left at zero, per raster.

    Along the line the scanner plays: zero at the edges, half a raster from
    the first and last samples, and straight between the samples.
    """
    steps = np.concatenate([[2.0 * shape[0]], np.diff(shape), [-2.0 * shape[-1]]])
    return float(np.abs(steps).max())


def _balanced(shape: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    """``shape * envelope``, offset under the envelope to zero net area.

    Applying the offset through the envelope keeps both ends at zero.
    """
    at_zero = _area(shape * envelope)
    per_unit = _area(envelope)
    return (shape - at_zero / per_unit) * envelope


def _trapezoid(channel: str, area: float, system, duration: float | None):
    """Trapezoid of ``area`` (1/m) lasting ``duration`` (s), or the shortest one.

    PyPulseq compares a requested duration with the shortest the area admits,
    a sum of raster multiples, without a tolerance, so that duration itself can
    fail by a rounding error. A duration within 1 ns of it is the shortest
    trapezoid.
    """
    system = default_system(system)
    shortest = _events.make_trapezoid(channel=channel, area=area, system=system)
    span = (
        float(shortest.rise_time)
        + float(shortest.flat_time)
        + float(shortest.fall_time)
    )
    if duration is None or abs(duration - span) < 1e-9:
        return shortest
    return _events.make_trapezoid(
        channel=channel, area=area, duration=duration, system=system
    )
