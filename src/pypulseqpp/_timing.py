"""ADC dwell and readout duration compatible with the ADC and gradient rasters.

An ADC event's dwell time must be a multiple of the ADC raster, while the
readout gradient it is played under changes only on the gradient raster. These
helpers choose a dwell that satisfies both.

Receiver bandwidth here is the full sampling bandwidth, ``1 / dwell`` in Hz.
Bandwidth per pixel is ``1 / (num_samples * dwell)``.
"""

from __future__ import annotations

__all__ = [
    "calc_adc_timing",
    "ceil_to_raster",
    "round_to_raster",
]

import math
from typing import NamedTuple

import numpy as np

#: How far the dwell may be widened past the requested one while looking for a
#: readout duration that lands on the gradient raster. Large enough that no
#: realistic (samples, raster) pair runs out of room before finding one.
MAX_RASTER_SEARCH_STEPS = 50_000


class AdcTiming(NamedTuple):
    """Result of :func:`calc_adc_timing`: ADC dwell and readout duration (s)."""

    dwell: float
    duration: float


def calc_adc_timing(
    num_samples: int,
    target_dwell: float | None = None,
    *,
    bandwidth: float | None = None,
    grad_raster_time: float,
    adc_raster_time: float,
    min_readout_duration: float = 0.0,
) -> AdcTiming:
    """Select an ADC-raster dwell time to align the acquisition duration with the gradient raster.

    The search starts at the requested dwell rounded to the nearest ADC
    raster (ties to even), increased if necessary to meet the minimum
    duration. Increasing the dwell by one ADC raster per step, it selects
    the first for which the acquisition duration is an integer multiple
    of the gradient raster. The resulting receiver bandwidth is ``1 / dwell``.

    If no common-raster solution is found within the bounded search, the
    initial dwell is returned instead. Its acquisition duration may not
    be an integer multiple of the gradient raster.

    Parameters
    ----------
    num_samples : int
        Number of ADC samples (>= 1).
    target_dwell : float, default=None
        Requested dwell time (s). Give this or ``bandwidth``.
    bandwidth : float, default=None
        Requested receiver bandwidth ``1 / dwell`` (Hz), the full sampling bandwidth
        rather than the bandwidth per pixel.
    grad_raster_time : float
        Gradient raster (s), e.g. ``system.grad_raster_time``.
    adc_raster_time : float
        ADC raster (s), e.g. ``system.adc_raster_time``.
    min_readout_duration : float, default=0.0
        Lower bound on the returned duration (s), e.g. to fit a flat top.

    Returns
    -------
    dwell : float
        Selected dwell time (s), a multiple of ``adc_raster_time``.
    duration : float
        ``num_samples * dwell`` (s).

    Raises
    ------
    ValueError
        If the sample count, dwell, bandwidth or rasters are not positive,
        if both or neither of ``target_dwell`` and ``bandwidth`` are given,
        or if the duration floor is negative.

    See Also
    --------
    make_adc : build the ADC event from the returned dwell.
    calc_adc_segments : split a long ADC into equal segments.

    Notes
    -----
    ``bandwidth``: give this or ``target_dwell``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> dwell, duration = pp.calc_adc_timing(
    ...     96, 3.7e-6, grad_raster_time=10e-6, adc_raster_time=100e-9
    ... )
    >>> round(dwell * 1e6, 4), round(duration * 1e6, 4)
    (5.0, 480.0)
    >>> round(duration / 10e-6, 6)
    48.0
    >>> dwell, duration = pp.calc_adc_timing(
    ...     96, bandwidth=270e3, grad_raster_time=10e-6, adc_raster_time=100e-9
    ... )
    >>> round(dwell * 1e6, 4)
    5.0
    """
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    if (target_dwell is None) == (bandwidth is None):
        raise ValueError("give exactly one of target_dwell and bandwidth")
    if target_dwell is None:
        target_dwell = 1.0 / bandwidth if bandwidth > 0 else -1.0
    if target_dwell <= 0 or grad_raster_time <= 0 or adc_raster_time <= 0:
        raise ValueError("target_dwell, bandwidth and raster times must be > 0")
    if min_readout_duration < 0:
        raise ValueError("min_readout_duration must be >= 0")
    first = max(
        max(1, round(target_dwell / adc_raster_time)),
        int(np.ceil(min_readout_duration / (num_samples * adc_raster_time))),
    )
    # Every step moves the dwell away from the requested one, so the first
    # duration on the gradient raster is the closest one there is.
    for multiple in range(first, first + MAX_RASTER_SEARCH_STEPS):
        ratio = num_samples * multiple * adc_raster_time / grad_raster_time
        if abs(ratio - round(ratio)) <= 1e-9:
            break
    else:
        multiple = first
    dwell = multiple * adc_raster_time
    return AdcTiming(dwell, num_samples * dwell)


def round_to_raster(value_s: float, raster_s: float) -> float:
    """Round seconds to the nearest multiple of ``raster_s``, with ties to even.

    ``raster_s`` is a raster period in seconds, such as
    ``Opts.grad_raster_time`` or
    ``Opts.block_duration_raster``.

    Parameters
    ----------
    value_s : float
        The time to round (s).
    raster_s : float
        The raster period to round it onto (s).

    Returns
    -------
    float
        The nearest multiple of ``raster_s``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> pp.round_to_raster(23e-6, 10e-6)
    2e-05

    A value halfway between two multiples rounds to the even one, so 1.5 and
    2.5 raster periods both round to 2:

    >>> pp.round_to_raster(15e-6, 10e-6), pp.round_to_raster(25e-6, 10e-6)
    (2e-05, 2e-05)
    """
    return round(value_s / raster_s) * raster_s


def ceil_to_raster(value_s: float, raster_s: float) -> float:
    """Round seconds up to the next raster multiple, within a 1e-10 relative tolerance.

    ``raster_s`` is a raster period in seconds. A value already within the
    tolerance of a raster multiple is not pushed to the next one.

    Parameters
    ----------
    value_s : float
        The time to round (s).
    raster_s : float
        The raster period to round it onto (s).

    Returns
    -------
    float
        The smallest multiple of ``raster_s`` that is not below ``value_s``.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> round(pp.ceil_to_raster(21e-6, 10e-6), 9)
    3e-05
    >>> pp.ceil_to_raster(20e-6, 10e-6)
    2e-05
    """
    return math.ceil(value_s / raster_s - 1e-10) * raster_s
