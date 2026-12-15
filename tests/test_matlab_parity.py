"""The routines MATLAB Pulseq defines and upstream PyPulseq has not ported.

Ported from the reference toolbox's `test_sim_rf` and
`test_make_hexagon_gradient_area`.
"""

import math

import numpy as np
import pytest

import pypulseqpp as pp


@pytest.fixture
def system():
    return pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def on_resonance(f):
    return int(np.argmin(abs(f)))


def test_a_hard_ninety_takes_z_into_the_transverse_plane():
    rf = pp.make_block_pulse(math.pi / 2, duration=0.5e-3)

    mz_z, mz_xy, f = pp.sim_rf(rf)[:3]

    assert mz_z[on_resonance(f)] == pytest.approx(0, abs=0.15)
    assert abs(mz_xy[on_resonance(f)]) == pytest.approx(1, abs=0.15)


def test_a_hard_one_eighty_inverts_it():
    rf = pp.make_block_pulse(math.pi, duration=0.7e-3)

    mz_z, _, f = pp.sim_rf(rf)[:3]

    assert mz_z[on_resonance(f)] == pytest.approx(-1, abs=0.15)


def test_every_answer_is_one_value_per_frequency():
    rf = pp.make_block_pulse(math.pi / 2, duration=0.5e-3)

    mz_z, mz_xy, f, ref_eff, mx_xy, my_xy = pp.sim_rf(rf)

    assert {len(part) for part in (mz_z, mz_xy, ref_eff, mx_xy, my_xy)} == {len(f)}


def test_a_slice_selective_sinc_excites_the_slice_it_selects():
    rf = pp.make_sinc_pulse(math.pi / 2, duration=4e-3, time_bw_product=4)

    mz_z, mz_xy, f = pp.sim_rf(rf, 0)[:3]
    bandwidth = pp.calc_rf_bandwidth(rf)

    assert mz_z[on_resonance(f)] < 0.3
    # And leaves the magnetisation alone well outside the band.
    far = int(np.argmin(abs(f - 3 * bandwidth)))
    assert mz_z[far] > 0.9
    assert abs(mz_xy[far]) < 0.1


def test_a_refocusing_pulse_is_not_rephased_after_itself():
    """What rephase_factor defaults to is read off what the pulse is for."""
    rf = pp.make_sinc_pulse(math.pi, duration=4e-3, time_bw_product=4, use="refocusing")

    ref_eff, f = pp.sim_rf(rf)[3], pp.sim_rf(rf)[2]

    assert abs(ref_eff[on_resonance(f)]) > 0.9


# -- make_hexagon_gradient_area ---------------------------------------------


HEXAGON_CASES = [
    ("x", 0.0, 0.0, 5000, True),
    ("y", 0.0, 0.0, -5000, True),
    ("z", 0.0, 0.0, 100, True),
    ("x", 0.0, 0.0, 50000, True),
    ("x", 0.5, 0.0, 3000, True),
    ("y", 0.0, 0.3, 4000, True),
    ("z", 0.2, 0.4, 8000, True),
    ("x", -0.3, -0.1, -6000, True),
    ("y", 0.2, -0.2, 2000, True),
    ("z", -0.3, 0.1, -3000, True),
    ("x", 0.25, 0.25, 7000, True),
    ("y", 0.8, 0.8, 500, False),
    ("x", 0.3, 0.3, 0, True),
    ("y", 0.3, -0.3, 0, True),
    ("z", 0.3, 0.0, 0, True),
    ("x", -0.3, -0.075, 0, True),
    ("y", 0.8, 0.8, 0, True),
]


def carries(gradient, area, first, last, system):
    """That a waveform encloses the area asked for, inside the limits."""
    assert gradient.area == pytest.approx(area, abs=1)
    assert gradient.waveform[0] == pytest.approx(first, abs=1e-3)
    assert gradient.waveform[-1] == pytest.approx(last, abs=1e-3)
    slew = np.diff(gradient.waveform) / np.diff(gradient.tt)
    assert np.max(abs(slew)) <= system.max_slew * 1.01
    assert np.max(abs(gradient.waveform)) <= system.max_grad * 1.01


@pytest.mark.parametrize(
    ("channel", "start", "end", "area", "shorter"),
    HEXAGON_CASES,
    ids=[f"{c}:{s}->{e}:{a}" for c, s, e, a, _ in HEXAGON_CASES],
)
def test_a_hexagon_carries_the_area_between_two_amplitudes(
    system, channel, start, end, area, shorter
):
    first = start * system.max_grad
    last = end * system.max_grad

    hexagon, _, _ = pp.make_hexagon_gradient_area(
        channel, first, last, area, system=system
    )

    carries(hexagon, area, first, last, system)


@pytest.mark.parametrize(
    ("channel", "start", "end", "area"),
    [case[:4] for case in HEXAGON_CASES if case[4]],
    ids=[f"{c}:{s}->{e}:{a}" for c, s, e, a, keep in HEXAGON_CASES if keep],
)
def test_a_hexagon_is_never_longer_than_the_trapezoid_it_stands_in_for(
    system, channel, start, end, area
):
    first = start * system.max_grad
    last = end * system.max_grad

    # The hexagon designs within 99 % of the gradient limits, as MATLAB
    # Pulseq's does; the trapezoid is held to the same limits.
    trapezoid, _, _ = pp.make_extended_trapezoid_area(
        area,
        channel,
        first,
        last,
        system=system,
        max_grad=0.99 * system.max_grad,
        max_slew=0.99 * system.max_slew,
    )
    hexagon, _, _ = pp.make_hexagon_gradient_area(
        channel, first, last, area, system=system
    )

    carries(trapezoid, area, first, last, system)
    assert hexagon.shape_dur <= trapezoid.shape_dur + 1e-9


def test_an_end_amplitude_over_the_limit_is_refused(system):
    with pytest.raises(ValueError, match="grad_start"):
        pp.make_hexagon_gradient_area(
            "x", 2 * system.max_grad, 0.0, 1000, system=system
        )
