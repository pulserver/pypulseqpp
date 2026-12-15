"""Proton-density refocusing trains from a prescribed echo-signal target."""

from __future__ import annotations

from operator import index

import numpy as np

from ._busse import _trains

#: Target-signal parameters of the central and the peripheral train, in the
#: order ``first_flip_angle`` (deg), ``plateau_signal``, ``plateau_slope``,
#: ``plateau_fraction``, ``tail_signal``, ``tail_exponent``,
#: ``initial_signal``, ``initial_decay``. They are fitted so that inverse EPG
#: at 3.416 ms spacing, 4.162 ms to the first echo, reproduces the trains read
#: off Fig. 1 of Buonincontri et al. (Proc. ISMRM 2025, abstract 566-05-007).
PD_CENTRE = (91.012, 0.371, 0.354, 0.662, 0.666, 0.842, 0.663, 0.861)
PD_PERIPHERY = (97.163, 0.508, 0.091, 0.666, 0.69, 0.907, 0.78, 0.425)

#: Default upper bound on every refocusing angle of a target-signal train
#: (degrees).
PD_MAXIMUM_ANGLE_DEG = 150.0


def _pd_target(length, controls):
    """Target in-phase signal of one train, shape ``(1, length)``.

    Echo ``x`` of ``length`` pulses, at ``u = x / (length - 1)`` along it, has
    the plateau ``plateau_signal * (1 + plateau_slope * u)``, lowered past
    ``u = plateau_fraction`` by ``(1 - tail_signal) * v ** tail_exponent`` of
    itself, ``v`` the fraction of the tail gone, plus an initial excess
    ``initial_signal - plateau_signal`` decaying with ``initial_decay`` echoes
    from the second echo.
    """
    _, level, slope, onset, tail, power, start, decay = controls
    x = np.arange(length)
    u = x / (length - 1)
    v = np.clip((u - onset) / (1 - onset), 0.0, 1.0)
    shape = 1 - (1 - tail) * v**power
    initial = np.exp(-(x - 1) / decay)
    return (level * (1 + slope * u) * shape + (start - level) * initial)[None, :]


def _check_pd_target(length, controls, maximum, times):
    """Refuse a count, target parameters, bound or timing out of range."""
    if length < 2:
        raise ValueError("PD trains need at least two pulses")
    first, level, _, onset, tail, power, start, decay = controls[0]
    if (
        not np.all(np.isfinite(controls))
        or not 0 < maximum < 180
        or not 0 < first <= maximum
        or not (0 < level <= 1 and 0 < start <= 1)
        or not 0 < onset < 1
        or tail < 0
        or power <= 0
        or decay <= 0
    ):
        raise ValueError(
            "PD controls require 0 < first angle <= maximum < 180 degrees, plateau "
            "and initial signals in (0, 1], a tail onset in (0, 1), and a "
            "nonnegative tail signal with positive exponent and decay"
        )
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise ValueError("PD timing and reference T1/T2 must be positive and finite")


def make_pd_target_schedule(
    length: int,
    echo_spacing: float,
    *,
    first_echo_time: float | None = None,
    first_flip_angle: float = np.deg2rad(PD_CENTRE[0]),
    maximum_flip_angle: float = np.deg2rad(PD_MAXIMUM_ANGLE_DEG),
    plateau_signal: float = PD_CENTRE[1],
    plateau_slope: float = PD_CENTRE[2],
    plateau_fraction: float = PD_CENTRE[3],
    tail_signal: float = PD_CENTRE[4],
    tail_exponent: float = PD_CENTRE[5],
    initial_signal: float = PD_CENTRE[6],
    initial_decay: float = PD_CENTRE[7],
    reference_t1: float = 1.0,
    reference_t2: float = 0.1,
) -> np.ndarray:
    """Design a PD refocusing train by relaxation-aware inverse EPG of a target signal.

    Parameters
    ----------
    length : int
        RF count, startup pulses included; at least 2.
    echo_spacing : float
        Echo spacing (s), positive.
    first_echo_time : float | None, default=None
        Excitation-to-first-echo time (s). ``None`` uses ``echo_spacing``.
    first_flip_angle : float, default=np.deg2rad(PD_CENTRE[0])
        First refocusing angle (rad), at most ``maximum_flip_angle``.
    maximum_flip_angle : float, default=np.deg2rad(PD_MAXIMUM_ANGLE_DEG)
        Upper bound on every angle (rad), below pi. A pulse the target would
        push past it plays it, and its echo falls below the target.
    plateau_signal : float, default=PD_CENTRE[1]
        Plateau of the target signal, over the equilibrium magnetization, in
        (0, 1].
    plateau_slope : float, default=PD_CENTRE[2]
        Relative change of the plateau from the first pulse to the last.
    plateau_fraction : float, default=PD_CENTRE[3]
        Fraction of the train, from its first pulse, before the signal tail
        begins, in (0, 1).
    tail_signal : float, default=PD_CENTRE[4]
        Signal at the last pulse over the plateau there, nonnegative.
    tail_exponent : float, default=PD_CENTRE[5]
        Power of the tail's decline in its own fraction of the train,
        positive: 2 starts it with zero slope.
    initial_signal : float, default=PD_CENTRE[6]
        Target at the second echo, in (0, 1], from which the signal decays to
        the plateau.
    initial_decay : float, default=PD_CENTRE[7]
        Time constant of that decay (echoes), positive.
    reference_t1 : float, default=1.0
        Reference T1 for inverse EPG (s), positive and finite.
    reference_t2 : float, default=0.1
        Reference T2 for inverse EPG (s), positive and finite.

    Returns
    -------
    numpy.ndarray
        Refocusing angles (rad), shape ``(length,)``.

    Raises
    ------
    ValueError
        If the count, the timing or a parameter is out of range.
    ImportError
        If blochsim, which inverts the phase graph, is not installed.

    Notes
    -----
    The target signal decreases from the second echo to a plateau and
    declines over a late tail, after the prescribed-signal design of
    Mugler et al. [1]_. Each angle is the one in ``[0, maximum_flip_angle]``
    whose echo comes nearest the target, given the train so far
    (:func:`blochsim.trains.prescribed_flips`). The default parameters are
    fitted to the central train of Fig. 1 of Buonincontri et al. [2]_, read
    off the published figure; ``PD_PERIPHERY`` holds those of its peripheral
    train. They are the only reference the defaults were fitted to, and this
    is not a numerical reconstruction of the trains of that figure.

    EPG assumes a fully relaxed ideal 90-degree excitation and instantaneous
    CPMG pulses with longitudinal recovery. Finite RF profiles, actual B1 and
    inter-shot steady state require separate forward evaluation.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> angles = np.rad2deg(
    ...     pp.make_pd_target_schedule(40, 0.003416, first_echo_time=0.004162)
    ... )
    >>> bool(angles.max() <= 150.0), bool(angles[4] < angles[-1])
    (True, True)

    References
    ----------
    .. [1] Mugler JP III et al. Three-dimensional spin-echo-train
       proton-density-weighted imaging using shaped signal evolutions.
       Proceedings ISMRM. 1999; abstract 1631.
       https://cds.ismrm.org/ismrm-1999/PDF6/1631.pdf
    .. [2] Buonincontri G et al. Doubling the repetition time without paying
       the price: 3D Turbo Spin Echo with individually parameterized echo
       trains. Proceedings ISMRM. 2025; abstract 566-05-007.
    """
    try:
        if isinstance(length, (bool, np.bool_)):
            raise TypeError
        length = index(length)
    except TypeError as error:
        raise ValueError("PD length must be an integer") from error
    first_echo = echo_spacing if first_echo_time is None else first_echo_time
    controls = np.array(
        [
            [
                np.rad2deg(first_flip_angle),
                plateau_signal,
                plateau_slope,
                plateau_fraction,
                tail_signal,
                tail_exponent,
                initial_signal,
                initial_decay,
            ]
        ]
    )
    maximum = np.rad2deg(maximum_flip_angle)
    times = np.asarray([echo_spacing, first_echo, reference_t1, reference_t2], float)
    _check_pd_target(length, controls, maximum, times)
    angles, _ = _trains().prescribed_flips(
        _pd_target(length, controls[0]),
        first_flip=controls[:, 0],
        maximum_flip=np.array([maximum]),
        ESP=1e3 * echo_spacing,
        first_ESP=1e3 * first_echo,
        T1=1e3 * reference_t1,
        T2=1e3 * reference_t2,
        lengths=np.array([length]),
    )
    return np.deg2rad(angles[0, :length])
