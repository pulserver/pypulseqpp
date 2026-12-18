"""Dummy-repetition counts for spoiled and balanced steady-state acquisitions."""

from __future__ import annotations

__all__ = [
    "STEADY_STATE_B1",
    "STEADY_STATE_BALANCED_T1_S",
    "STEADY_STATE_T1_S",
    "STEADY_STATE_T2_S",
    "steady_state_dummies",
]

import math

#: T1 a spoiled steady state's dummies are counted for (s): CSF at 7 T
#: (Rooney et al., Magn Reson Med 57:308, 2007), the longest of the head's
#: tissues at the highest field the sequences target.
STEADY_STATE_T1_S = 4.4

#: Fraction of the nominal flip a spoiled steady state's dummies are counted
#: at: the transmit field of a CP-mode head coil at 7 T in the temporal lobes
#: and cerebellum, where a lower flip approaches the steady state more slowly.
STEADY_STATE_B1 = 0.5

#: T1 a balanced steady state's dummies are counted for (s): grey matter at
#: 3 T.
STEADY_STATE_BALANCED_T1_S = 1.5

#: T2 a balanced steady state's dummies are counted for (s): grey matter at
#: 3 T. The approach is slower the longer the T2.
STEADY_STATE_T2_S = 0.1


def steady_state_dummies(
    repetition_s: float,
    flip_angle_deg: float,
    *,
    t1_s: float | None = None,
    t2_s: float | None = None,
    tolerance: float = 0.01,
    b1: float | None = None,
) -> int:
    """Estimate the number of dummy repetitions required to approach the spoiled or balanced steady state.

    Dummy repetitions precede the first acquisition. Starting at equilibrium, the
    difference between the longitudinal magnetisation and its spoiled steady-state value
    decreases by the factor ``E1 cos(b1 flip)`` each repetition, with ``E1 =
    exp(-repetition_s / t1_s)``. The target error is ``tolerance`` times the
    steady-state magnetisation ``(1 - E1) / (1 - E1 cos(b1 flip))``, and hence the
    signal under this model. Effective flip angles of at least 90 degrees return a count
    of one. The parameter ``b1`` accounts for reduced transmit field strength. Residual
    transverse coherences after RF spoiling, particularly in tissue with long T2, are
    not modelled. With ``t2_s`` specified, the calculation instead models convergence to
    a balanced SSFP steady state following an alpha/2 catalyst. The convergence factor
    is ``E1 cos^2(flip / 2) + E2 sin^2(flip / 2)``, where ``E2 = exp(-repetition_s /
    t2_s)`` (Scheffler, Magn Reson Med 2003). The error tolerance is relative to the
    initial error after the catalyst. At least one dummy repetition is returned.

    Parameters
    ----------
    repetition_s : float
        Time between two excitations of the same magnetisation (s).
    flip_angle_deg : float
        Excitation flip angle (degrees).
    t1_s : float | None, default=None
        T1 the steady state is reached for (s); ``STEADY_STATE_T1_S`` for a spoiled one
        and ``STEADY_STATE_BALANCED_T1_S`` for a balanced one without one.
    t2_s : float | None, default=None
        T2 a balanced steady state is reached for (s), as
        ``STEADY_STATE_T2_S``; ``None`` counts for a spoiled one.
    tolerance : float, default=0.01
        Relative magnetisation error: relative to the spoiled steady-state magnetisation
        or to the initial error after the balanced SSFP catalyst.
    b1 : float | None, default=None
        Transmit field, as a fraction of the nominal flip, a spoiled steady state is
        counted at; ``STEADY_STATE_B1`` without one.

    Returns
    -------
    int
        Number of dummy repetitions.

    Raises
    ------
    ValueError
        If a time, ``b1`` or the tolerance is not positive, or the tolerance
        is not below one.

    Notes
    -----
    ``b1``: not used for a balanced one.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> sequences.steady_state_dummies(5e-3, 12.0)
    932
    >>> sequences.steady_state_dummies(0.5, 90.0, b1=1.0)
    1
    >>> sequences.steady_state_dummies(3.5e-3, 60.0, t2_s=0.1)
    443
    """
    if t1_s is None:
        t1_s = STEADY_STATE_T1_S if t2_s is None else STEADY_STATE_BALANCED_T1_S
    if b1 is None:
        b1 = STEADY_STATE_B1
    if (
        b1 <= 0
        or repetition_s <= 0
        or t1_s <= 0
        or (t2_s is not None and t2_s <= 0)
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "repetition_s, t1_s, t2_s and b1 must be positive and tolerance in (0, 1)"
        )
    e1 = math.exp(-repetition_s / t1_s)
    half = math.radians(flip_angle_deg) / 2
    if t2_s is None:
        factor = e1 * math.cos(2 * b1 * half)
        steady = (1 - e1) / (1 - factor)
        left = tolerance * steady / (1 - steady)
    else:
        e2 = math.exp(-repetition_s / t2_s)
        factor = e1 * math.cos(half) ** 2 + e2 * math.sin(half) ** 2
        left = tolerance
    if factor <= left:
        return 1
    return max(1, math.ceil(math.log(left) / math.log(factor)))
