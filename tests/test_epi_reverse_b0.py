"""Matched reverse-b0 volumes use the actual diffusion echo train."""

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences


def design(**overrides):
    options = {
        "n_x": 48,
        "n_y": 48,
        "n_slices": 2,
        "spin_echo": True,
        "diffusion_directions": 3,
        "diffusion_b0": 2,
        "b_value": 1000e6,
        "ry": 3,
        "partial_fourier_y": 0.75,
        "tr": 1.0,
        "n_dummy": 1,
        "phase_reference": True,
        "field_pair": False,
        "diffusion_reverse_b0": True,
        "fleet_reversed": True,
    }
    return sequences.epi2D_sequence(**(options | overrides))


def test_matched_reverse_b0_keeps_te_tr_and_reverses_the_physical_ky():
    *_, seq = design()
    *_, baseline = design(diffusion_reverse_b0=False)
    assert seq.check_timing()[0]
    assert seq.duration()[0] - baseline.duration()[0] == pytest.approx(
        seq.definitions["TR"][0]
    )
    assert seq.definitions["TE"] == baseline.definitions["TE"]
    b, g = pp.io.get_diffusion_table(seq)
    np.testing.assert_array_equal(b, [0, 0, 1000, 1000, 1000, 0])
    np.testing.assert_array_equal(g[-1], 0)
    assert seq.definitions["ReverseB0Repetitions"] == [5]
    flags = {k: np.asarray(v) for k, v in seq.evaluate_labels(evolution="adc").items()}
    assert set(flags["SET"][flags["PHASECORR"] == 1]) == {0}
    assert set(flags["REP"][flags["SET"] == 1]) == {5}
    forward = (flags["REP"] == 0) & (flags["SLC"] == 0) & (flags["PHASECORR"] == 0)
    reverse = (flags["REP"] == 5) & (flags["SLC"] == 0)
    np.testing.assert_array_equal(flags["LIN"][forward] + flags["LIN"][reverse], 48)
    np.testing.assert_array_equal(flags["USER0"][forward], flags["USER0"][reverse])
    np.testing.assert_array_equal(flags["REV"][forward], flags["REV"][reverse])
    k, _, t_exc, _, t_adc = seq.calculate_kspace()
    samples = k.shape[-1] // len(flags["LIN"])
    k = k.reshape(3, -1, samples)
    time = np.asarray(t_adc).reshape(-1, samples)
    # Interpolate at kx=0; with even sampling the two closest ADC samples
    # are equally distant and the discrete argmin is roundoff-dependent.
    order = np.argsort(k[0], axis=-1)
    t = np.array([np.interp(0, k[0, r, o], time[r, o]) for r, o in enumerate(order)])
    ky = np.array([np.interp(0, k[0, r, o], k[1, r, o]) for r, o in enumerate(order)])
    t_exc = np.asarray(t_exc)
    te = t - t_exc[np.searchsorted(t_exc, t, side="right") - 1]
    np.testing.assert_allclose(ky[forward], -ky[reverse], atol=1e-5)
    np.testing.assert_allclose(te[forward], te[reverse], atol=1e-8)
    np.testing.assert_allclose(
        ky[forward], (flags["LIN"][forward] - 24) / seq.definitions["FOV"][1], atol=1e-5
    )


def test_repeated_diffusion_frames_reset_set_after_reverse():
    *_, seq = design(n_frames=2)
    flags = {k: np.asarray(v) for k, v in seq.evaluate_labels(evolution="adc").items()}
    assert seq.definitions["ReverseB0Repetitions"] == [5, 11]
    assert set(flags["REP"][flags["SET"] == 1]) == {5, 11}
    assert set(flags["SET"][flags["REP"] == 6]) == {0}


def test_reverse_b0_requires_a_forward_b0_and_diffusion_series():
    with pytest.raises(ValueError, match="reverse b=0"):
        design(diffusion_b0=0)
    with pytest.raises(ValueError, match="reverse b=0"):
        design(diffusion_directions=0)
