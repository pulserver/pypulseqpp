import numpy as np
import pytest

from pypulseqpp import sequences
from pypulseqpp.sequences import _steady

blochsim = pytest.importorskip("blochsim")


def balanced_transient(flip_deg, tr, t1, t2, repetitions):
    """|Mxy| after each on-resonance bSSFP excitation following an alpha/2 catalyst (blochsim)."""
    train = blochsim.simulators.TrueFISPSimulator(
        flip=flip_deg,
        TR=tr * 1e3,
        nshots=repetitions,
        TE=0.0,
        pulse_duration=0.0,
        preparation=tr * 1e3 / 2,
    )
    return np.abs(np.asarray(train.simulate(T1=t1 * 1e3, T2=t2 * 1e3))).ravel()


@pytest.mark.parametrize("flip_deg", [30.0, 60.0, 90.0])
def test_balanced_dummies_bring_the_bssfp_transient_within_the_tolerance(flip_deg):
    tr, t1, t2 = 3.5e-3, 1.5, 0.1
    n = sequences.steady_state_dummies(tr, flip_deg, t1_s=t1, t2_s=t2)
    signal = balanced_transient(flip_deg, tr, t1, t2, 20 * n)
    distance = np.abs(signal - signal[-1]) / np.abs(signal[0] - signal[-1])

    assert distance[n] <= 0.011
    assert distance[n // 2] > 0.011


def spoiled_transient(flip_deg, tr, t1, repetitions):
    """Longitudinal magnetisation before each ideally spoiled excitation, from equilibrium (blochsim)."""
    train = blochsim.simulators.FLASHSimulator(
        flip=flip_deg, TR=tr * 1e3, TE=0.0, nshots=repetitions, pulse_duration=0.0
    )
    signal = np.abs(np.asarray(train.simulate(T1=t1 * 1e3, T2=1e12))).ravel()
    return signal / np.sin(np.radians(flip_deg))


@pytest.mark.parametrize(
    ("tr", "flip_deg"), [(5e-3, 12.0), (0.0373, 40.0), (0.5, 60.0)]
)
def test_spoiled_dummies_bring_the_signal_within_the_tolerance_of_its_steady_state(
    tr, flip_deg
):
    n = sequences.steady_state_dummies(tr, flip_deg)
    flip = _steady.STEADY_STATE_B1 * flip_deg
    mz = spoiled_transient(flip, tr, _steady.STEADY_STATE_T1_S, 20 * n + 20)
    distance = np.abs(mz - mz[-1]) / mz[-1]

    assert distance[n] <= 0.01 + 1e-9
    assert n == 1 or distance[n - 1] > 0.01


def test_the_default_spoiled_count_is_for_csf_at_7t_and_the_balanced_one_unchanged():
    assert pytest.approx(4.4) == _steady.STEADY_STATE_T1_S
    assert sequences.steady_state_dummies(
        3.5e-3, 60.0, t2_s=0.1
    ) == sequences.steady_state_dummies(
        3.5e-3, 60.0, t1_s=_steady.STEADY_STATE_BALANCED_T1_S, t2_s=0.1
    )


def test_a_lower_transmit_field_takes_more_dummies_to_the_spoiled_steady_state():
    nominal = sequences.steady_state_dummies(0.0373, 40.0, b1=1.0)
    weak = sequences.steady_state_dummies(0.0373, 40.0, b1=0.5)

    assert weak > 2 * nominal


def test_a_balanced_steady_state_takes_more_dummies_than_a_spoiled_one():
    spoiled = sequences.steady_state_dummies(3.5e-3, 60.0, b1=1.0)
    balanced = sequences.steady_state_dummies(3.5e-3, 60.0, t2_s=0.1)

    assert balanced > 10 * spoiled
