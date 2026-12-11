"""Shared readout timing, rephasing and wave-encoding utilities."""

from __future__ import annotations

__all__ = [
    "AXES",
    "WAVE_MODES",
    "as_tuple",
    "gradient_end",
    "left_align_rephaser",
    "make_wave",
    "present",
    "quiet_delay",
    "segment_silence",
    "solve_delay",
    "solve_rephasing",
    "wave_channels",
]

import copy
from typing import Any

import numpy as np

import pypulseqpp as pp

AXES = ("x", "y", "z")


def present(event: Any) -> tuple:
    """Return ``(event,)`` when the event exists, else ``()``, for unpacking into a block.

    Parameters
    ----------
    event : object or None
        An event, or None where a module plays none.

    Returns
    -------
    tuple
        The event on its own, or nothing.
    """
    return () if event is None else (event,)


def as_tuple(value: Any, length: int, name: str, cast=float) -> tuple:
    """Broadcast a scalar to ``length``, or verify a sequence is already that long.

    Parameters
    ----------
    value : object
        A scalar or a sequence of ``length`` values.
    length : int
        How many values are wanted.
    name : str
        What to call the argument in the error.
    cast : callable, default=float
        What each value is converted with.

    Returns
    -------
    tuple
        ``length`` values.

    Raises
    ------
    ValueError
        If ``value`` is a sequence of some other length.
    """
    if isinstance(value, int | float):
        return (cast(value),) * length
    values = tuple(cast(item) for item in value)
    if len(values) != length:
        raise ValueError(
            f"{name} must be a scalar or {length} values, got {len(values)}"
        )
    return values


def solve_delay(
    requested: float | None, minimum: float, name: str, system: pp.Opts
) -> float:
    """Return the delay (s) that extends ``minimum`` to ``requested``, rounded to the raster.

    Parameters
    ----------
    requested : float or None
        Target time (s). ``None`` means "as short as possible", which is no
        wait at all.
    minimum : float
        What the module achieves with no wait (s).
    name : str
        What to call the time in the error, e.g. ``"TE"``.
    system : pypulseqpp.Opts
        System limits, read for the block duration raster.

    Returns
    -------
    float
        Delay to insert (s); zero when ``requested`` is ``None``.

    Raises
    ------
    ValueError
        If ``requested`` is shorter than ``minimum``.
    """
    if requested is None:
        return 0.0
    delay = float(requested) - float(minimum)
    if delay < -1e-12:
        raise ValueError(
            f"the requested {name} of {float(requested) * 1e3:.3f} ms is shorter than the "
            f"{minimum * 1e3:.3f} ms this readout can achieve"
        )
    return pp.round_to_raster(max(delay, 0.0), system.block_duration_raster)


def gradient_end(grad: Any) -> float:
    """Return the time (s) from its block's start at which a gradient event returns to zero for the last time.

    A trapezoid ends with its fall. A shaped gradient ends at the corner or
    sample after the last one that is not zero, or at its end where it ends
    away from zero. A gradient that is zero throughout ends at 0.

    Parameters
    ----------
    grad : GradEvent
        A trapezoid, extended trapezoid or arbitrary gradient.

    Returns
    -------
    float
        The time, delay included (s).
    """
    if grad.type == "trap":
        return pp.calc_duration(grad) if float(grad.amplitude) != 0.0 else 0.0
    waveform = np.asarray(grad.waveform, dtype=float)
    active = np.flatnonzero(waveform != 0.0)
    if active.size == 0:
        return 0.0
    last = int(active[-1])
    if last + 1 < waveform.size:
        return float(grad.delay) + float(np.asarray(grad.tt)[last + 1])
    return pp.calc_duration(grad)


def segment_silence(system) -> float:
    """Silence (s) a repetition ends on: ``segment_dead_time`` plus ``segment_ringdown_time``, zero where unset."""
    return float(getattr(system, "segment_dead_time", 0.0)) + float(
        getattr(system, "segment_ringdown_time", 0.0)
    )


def quiet_delay(seq: pp.Sequence, system: pp.Opts) -> float:
    """Return the delay (s) after the blocks of ``seq`` that ends them on :func:`segment_silence` of silence.

    The silence counts from where the last gradient returns to zero for the
    last time (:func:`gradient_end`), the last RF pulse ends plus
    ``system.rf_ssp_clearance``, and the last readout's last sample ends plus
    ``system.adc_ssp_clearance``.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The blocks the delay follows.
    system : pypulseqpp.Opts
        System limits, read for the segment times, the SSP clearances and the block
        duration raster; a system without them asks for none.

    Returns
    -------
    float
        Delay on the block duration raster (s); zero when the blocks already
        end on the silence.
    """
    quiet = segment_silence(system)
    if quiet <= 0.0:
        return 0.0
    rf_clearance = float(getattr(system, "rf_ssp_clearance", 0.0))
    adc_clearance = float(getattr(system, "adc_ssp_clearance", 0.0))
    durations = seq.block_durations
    end = start = float(seq.duration()[0])
    last = 0.0
    for index in range(len(durations), 0, -1):
        start -= durations[index]
        if start + durations[index] <= last:
            break
        block = seq.get_block(index)
        ends = [
            gradient_end(g) for g in (block.gx, block.gy, block.gz) if g is not None
        ]
        if block.rf is not None:
            ends.append(
                float(block.rf.delay) + float(block.rf.shape_dur) + rf_clearance
            )
        if block.adc is not None:
            adc = block.adc
            ends.append(
                float(adc.delay)
                + int(adc.num_samples) * float(adc.dwell)
                + adc_clearance
            )
        last = max([last, *(start + e for e in ends)])
    missing = quiet - (end - last)
    if missing <= 1e-12:
        return 0.0
    return pp.ceil_to_raster(missing, system.block_duration_raster)


def left_align_rephaser(gz_reph: Any, occupied: tuple[str, ...], owner: str):
    """Return a copy of the rephaser with zero delay, rejecting occupied gradient channels.

    Parameters
    ----------
    gz_reph : GradEvent or None
        The rephaser to place.
    occupied : tuple of str
        Channels the block it would join already plays a gradient on.
    owner : str
        Class name, for the error.

    Returns
    -------
    GradEvent or None
        A new event with zero delay; the caller's is left untouched.

    Raises
    ------
    ValueError
        If the block already plays a gradient on the rephaser's channel.
    """
    if gz_reph is None:
        return None
    if gz_reph.channel in occupied:
        raise ValueError(
            f"{owner} already plays a gradient on {gz_reph.channel} in the block the slice "
            f"rephaser would go in; excite with is_slab=True so the rephaser is carried by "
            f"the selection gradient itself"
        )
    return pp.align(left=[gz_reph])[0]


def solve_rephasing(
    te: float | None,
    te_base: float,
    pre_span: float,
    reph_span: float,
    system: pp.Opts,
) -> tuple[float, float, float]:
    """Return the durations of the two blocks between the pulse and the acquisition.

    The rephaser goes in the first block after the pulse -- the TE wait when
    there is one, the prewinder block otherwise -- so that nothing separates it
    from the selection lobe.

    Parameters
    ----------
    te : float or None
        Requested echo time (s). ``None`` is as short as possible.
    te_base : float
        The part of the echo time neither block accounts for (s): the tail of
        the pulse block plus the acquisition's own lead-in.
    pre_span : float
        Prewinder block duration with no rephaser in it (s).
    reph_span : float
        Rephaser duration (s), zero when there is none.
    system : pypulseqpp.Opts
        System limits, read for the block duration raster.

    Returns
    -------
    wait : float
        TE wait block duration (s); zero when there is no wait block, which is
        also what says the rephaser belongs in the prewinder block.
    pre : float
        Prewinder block duration (s).
    echo_time : float
        Achieved echo time (s).

    Raises
    ------
    ValueError
        If ``te`` is shorter than the layout can achieve.
    """
    raster = system.block_duration_raster
    pre_span = pp.ceil_to_raster(pre_span, raster)
    reph_span = pp.ceil_to_raster(reph_span, raster)

    merged = max(pre_span, reph_span)
    te_min = te_base + merged
    delay = solve_delay(te, te_min, "TE", system)

    wait = delay + merged - pre_span
    if delay and wait >= reph_span:
        return wait, pre_span, te_min + delay

    # The wait is too short to hold the rephaser, so moving it there would push
    # the echo past the TE that was asked for. It stays where it already fits,
    # and the prewinder block absorbs the wait by starting later.
    return 0.0, merged + delay, te_min + delay


#: Which channel each wave mode plays the sine on, and which the cosine.
WAVE_MODES = {
    "phase": ("y", None),
    "partition": (None, "z"),
    "both": ("y", "z"),
}


def make_wave(system, flat_time, cycles, amplitude, *, sine, cosine, delay):
    """Wave-encoding gradients of :func:`pypulseqpp.make_wave_gradients`, held under the nerve target.

    Under ``system.pns_model`` the wave is designed at the slew rate
    :func:`pypulseqpp.safety.pns_limited_slew` finds for it, which lowers its
    amplitude, ``amplitude`` being an upper bound; ``cycles`` is kept, and a
    wave whose frequency lies in a forbidden band is left to the sequence's
    resonance check.

    Returns
    -------
    tuple
        ``(sine event, cosine event, peak amplitude in T/m)``, an event
        ``None`` where its channel is.
    """
    from pypulseqpp import safety

    def designed(limits):
        return pp.make_wave_gradients(
            flat_time,
            cycles,
            amplitude,
            sine_channel=sine,
            cosine_channel=cosine,
            delay=delay,
            return_amplitude=True,
            system=limits,
        )

    if getattr(system, "pns_model", None) is not None:

        def played(slew):
            limits = copy.copy(system)
            limits.max_slew = slew
            return [tuple(event for event in designed(limits)[:2] if event is not None)]

        slew = safety.pns_limited_slew(played, system)
        if slew < system.max_slew:
            system = copy.copy(system)
            system.max_slew = slew
    return designed(system)


def wave_channels(mode: str) -> tuple:
    """``(sine_channel, cosine_channel)`` a wave mode drives, for :func:`pypulseqpp.make_wave_gradients`.

    Parameters
    ----------
    mode : str
        One of `WAVE_MODES`.

    Returns
    -------
    tuple
        The axis the sine plays on and the axis the cosine plays on, either
        of which is None where that mode drives one channel.

    Raises
    ------
    ValueError
        If ``mode`` is not one of `WAVE_MODES`.
    """
    if mode not in WAVE_MODES:
        raise ValueError(f"wave mode must be one of {tuple(WAVE_MODES)}, got {mode!r}")
    return WAVE_MODES[mode]
