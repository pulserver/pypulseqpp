"""RF and gradient load of a sequence, split by the module role each event came from."""

from __future__ import annotations

__all__ = ["ModuleCost", "module_costs"]

from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

from ._calc_rf_power import calc_rf_power

_AXES = ("gx", "gy", "gz")

#: Points of a normalised waveform compared when matching an event to a module.
_PROBES = 9


class ModuleCost(NamedTuple):
    """The load the events of one module role put on the RF and gradient chains.

    Attributes
    ----------
    rf_energy : float
        Integral of ``|B1|^2`` over every RF event the role plays, in Hz^2 s.
    rf_peak : float
        Largest RF amplitude the role plays, in Hz.
    rf_time : float
        Summed shape duration of those RF events, in s.
    grad_energy : tuple of float
        Integral of ``G^2`` per channel axis (x, y, z), in (Hz/m)^2 s.
    grad_peak : float
        Largest amplitude on any channel axis, in Hz/m.
    grad_time : float
        Summed duration of those gradient events, in s, each event counted
        once whatever axis it plays on.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> cost = pp.ModuleCost(rf_energy=2.0, rf_time=1e-3)
    >>> cost.rf_energy, cost.grad_energy
    (2.0, (0.0, 0.0, 0.0))
    """

    rf_energy: float = 0.0
    rf_peak: float = 0.0
    rf_time: float = 0.0
    grad_energy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    grad_peak: float = 0.0
    grad_time: float = 0.0


def _shape(values: np.ndarray) -> tuple:
    magnitude = np.abs(np.asarray(values))
    scale = magnitude.max(initial=0.0)
    if scale == 0:
        return (len(magnitude),)
    probes = np.linspace(0, len(magnitude) - 1, _PROBES).round().astype(int)
    return (len(magnitude), *np.round(magnitude[probes] / scale, 3))


def _signature(event: Any) -> tuple | None:
    """Return the timing and normalised shape of an event, which scaling its amplitude keeps."""
    kind = getattr(event, "type", None)
    if kind == "rf":
        return ("rf", round(event.shape_dur * 1e7), _shape(event.signal))
    if kind == "trap":
        return (
            "trap",
            event.channel,
            round(event.rise_time * 1e8),
            round(event.flat_time * 1e8),
            round(event.fall_time * 1e8),
        )
    if kind == "grad":
        return (
            "grad",
            event.channel,
            round(event.shape_dur * 1e7),
            _shape(event.waveform),
        )
    return None


def _grad_load(event: Any) -> tuple[float, float, float]:
    """Return a gradient event's integral of ``G^2`` ((Hz/m)^2 s), peak (Hz/m) and duration (s).

    A trapezoid is integrated in closed form; an arbitrary or extended
    trapezoid gradient as the piecewise-linear waveform through its samples,
    held to ``first`` and ``last`` at its edges.
    """
    if event.type == "trap":
        g = event.amplitude
        duration = event.rise_time + event.flat_time + event.fall_time
        energy = g * g * (event.rise_time / 3 + event.flat_time + event.fall_time / 3)
        return energy, abs(g), duration
    t, g = np.asarray(event.tt, float), np.asarray(event.waveform, float)
    if t[0] > 0:
        t, g = np.r_[0.0, t], np.r_[event.first, g]
    if t[-1] < event.shape_dur:
        t, g = np.r_[t, event.shape_dur], np.r_[g, event.last]
    a, b = g[:-1], g[1:]
    energy = float(np.sum(np.diff(t) * (a * a + a * b + b * b)) / 3)
    return energy, float(np.abs(g).max(initial=0.0)), float(event.shape_dur)


def _owners(modules: Iterable[Any]) -> dict[tuple, tuple[str, ...]]:
    """Map each event signature to the roles whose modules play an event of it.

    An event object several modules hold belongs to the first of them, which
    for :func:`pypulseqpp.sequences.record_modules` is the innermost. A module
    does not own the events it was constructed with, nor copies of them.
    """
    claimed: set[int] = set()
    owners: dict[tuple, list[str]] = {}
    for module in modules:
        borrowed = {_signature(event) for event in getattr(module, "_borrowed", ())}
        held = list(module._played.values())
        for value in vars(module.events).values():
            held.extend(value if isinstance(value, list | tuple) else (value,))
        for event in held:
            signature = _signature(event)
            if signature is None or signature in borrowed or id(event) in claimed:
                continue
            claimed.add(id(event))
            roles = owners.setdefault(signature, [])
            if module.role not in roles:
                roles.append(module.role)
    return {signature: tuple(roles) for signature, roles in owners.items()}


def module_costs(
    sequence, modules: Iterable[Any], block_range: tuple[int, int] | None = None
) -> dict[str | None, ModuleCost]:
    """Return the RF and gradient load of ``sequence``, split by module role.

    Each RF and gradient event of every block is attributed to the role of
    the module that made an event of the same timing and normalised shape,
    so events the sequence rescaled, such as phase-encoding steps or a flip
    angle, keep their role. A module constructed with another module's events,
    such as a readout given its excitation, does not take them over. Where
    modules of several roles made such an event
    its load is shared equally between them; an event no module made is
    entered under ``None``.

    Parameters
    ----------
    sequence : Sequence
        What is costed, typically one repetition.
    modules : iterable of SequenceModule
        The modules ``sequence`` was built from, as
        :func:`pypulseqpp.sequences.record_modules` collects them.
    block_range : tuple of int, default=None
        First and last block, 1-based and inclusive; all by default.

    Returns
    -------
    dict
        One :class:`ModuleCost` per role that plays at least one event.

    Notes
    -----
    Gradients are integrated on the channel axes as stored, before any block
    rotation. RF energy is :func:`pypulseqpp.calc_rf_power`'s.
    """
    owners = _owners(modules)
    totals: dict[str | None, list] = {}

    def add(roles, rf=None, grad=None, axis=None):
        share = 1.0 / len(roles)
        for role in roles:
            entry = totals.setdefault(role, [0.0, 0.0, 0.0, [0.0, 0.0, 0.0], 0.0, 0.0])
            if rf is not None:
                entry[0] += share * rf[0]
                entry[1] = max(entry[1], rf[1])
                entry[2] += share * rf[2]
            if grad is not None:
                entry[3][axis] += share * grad[0]
                entry[4] = max(entry[4], grad[1])
                entry[5] += share * grad[2]

    first, last = (1, sequence.num_blocks) if block_range is None else block_range
    for index in range(first, last + 1):
        block = sequence.get_block(index)
        if block.rf is not None:
            energy, peak_power, _ = calc_rf_power(block.rf)
            roles = owners.get(_signature(block.rf), (None,))
            add(roles, rf=(energy, float(np.sqrt(peak_power)), block.rf.shape_dur))
        for axis, name in enumerate(_AXES):
            event = getattr(block, name)
            if event is None:
                continue
            roles = owners.get(_signature(event), (None,))
            add(roles, grad=_grad_load(event), axis=axis)
    return {
        role: ModuleCost(e[0], e[1], e[2], tuple(e[3]), e[4], e[5])
        for role, e in totals.items()
    }
