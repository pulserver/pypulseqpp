"""An RF pulse's own dead time: ``rf_min_unblank_time`` and the receiver set-up."""

from __future__ import annotations

import warnings

import numpy as np
import pypulseq
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences as design

DEAD = 120e-6
UNBLANK = 100e-6
SETUP = 24e-6
WINDOW = 84e-6


def _system(**kwargs) -> pp.Opts:
    times = {
        "rf_dead_time": DEAD,
        "rf_min_unblank_time": UNBLANK,
        "adc_setup_time": SETUP,
        "adc_setup_window": WINDOW,
        "rf_ringdown_time": 4e-6,
        **kwargs,
    }
    return pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        grad_raster_time=4e-6,
        block_duration_raster=4e-6,
        **times,
    )


def test_the_unblank_and_set_up_times_are_kept_and_may_not_be_negative():
    system = _system()
    assert (
        system.rf_min_unblank_time,
        system.adc_setup_time,
        system.adc_setup_window,
    ) == (UNBLANK, SETUP, WINDOW)
    assert pp.Opts().rf_min_unblank_time == 0.0
    for name in ("rf_min_unblank_time", "adc_setup_time", "adc_setup_window"):
        with pytest.raises(ValueError, match="must not be negative"):
            pp.Opts(**{name: -1e-6})


@pytest.mark.parametrize(
    ("duration", "gap", "dead"),
    [
        (1e-3, None, DEAD),
        (UNBLANK, None, DEAD),
        (10e-6, None, DEAD + UNBLANK - 10e-6),
        (10e-6, 8e-6, DEAD + UNBLANK - 10e-6 + SETUP),
        (1e-3, 8e-6, DEAD + SETUP),
        (1e-3, WINDOW, DEAD),
    ],
)
def test_a_pulse_s_dead_time_grows_as_it_shortens_and_with_a_readout_close_after_it(
    duration, gap, dead
):
    assert pp.calc_rf_dead_time(_system(), duration, adc_gap=gap) == pytest.approx(dead)


def test_a_system_without_the_unblank_time_keeps_its_dead_time():
    plain = pypulseq.Opts(rf_dead_time=DEAD)
    assert pp.calc_rf_dead_time(plain, 10e-6, adc_gap=0.0) == pytest.approx(DEAD)


@pytest.mark.parametrize("duration", [10e-6, 40e-6, 100e-6, 1e-3])
def test_a_hard_pulse_starts_at_its_own_dead_time_without_a_warning(duration):
    system = _system()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Specified RF delay")
        rf = pp.make_block_pulse(
            flip_angle=0.1, duration=duration, delay=system.rf_dead_time, system=system
        )
    assert float(rf.delay) == pytest.approx(pp.calc_rf_dead_time(system, duration))
    assert float(rf.dead_time) == pytest.approx(float(rf.delay))


def test_a_slice_selection_gradient_is_delayed_with_its_short_pulse():
    system = _system()
    rf, gz, _ = pp.make_sinc_pulse(
        0.1,
        duration=60e-6,
        slice_thickness=0.05,
        time_bw_product=2,
        delay=system.rf_dead_time,
        return_gz=True,
        system=system,
    )
    assert float(rf.delay) >= pp.calc_rf_dead_time(system, 60e-6) - 1e-12
    assert float(rf.delay) == pytest.approx(float(gz.delay) + float(gz.rise_time))


def test_the_timing_check_holds_a_short_pulse_to_its_own_dead_time():
    system = _system()
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_block_pulse(
            flip_angle=0.1, duration=10e-6, delay=DEAD, system=pp.Opts()
        )
    )
    ok, report = pp.check_timing(seq)
    assert not ok
    [found] = [f for f in report if f.error_type == "RF_DEAD_TIME"]
    assert found.dead_time == pytest.approx(DEAD + UNBLANK - 10e-6)

    laid_out = pp.Sequence(system)
    laid_out.add_block(
        pp.make_block_pulse(flip_angle=0.1, duration=10e-6, delay=DEAD, system=system)
    )
    assert pp.check_timing(laid_out)[0]


def test_a_non_selective_excitation_of_a_short_pulse_passes_the_timing_check():
    system = _system()
    excitation = design.NonSelectiveExcitation(system, 4.0, duration_s=20e-6)
    assert float(excitation.rf.delay) == pytest.approx(DEAD + UNBLANK - 20e-6)
    assert pp.check_timing(excitation.seq)[0]


@pytest.mark.parametrize(("window", "extra"), [(WINDOW, SETUP), (0.0, 0.0)])
def test_a_zte_pulse_leaves_room_for_the_receiver_its_readout_sets_up_before_it(
    window, extra
):
    system = _system(adc_setup_window=window)
    rf = pp.make_block_pulse(np.deg2rad(4.0), duration=20e-6, delay=DEAD, system=system)
    readout = design.ZteReadout(system, rf, fov=0.2, matrix=32, n_shots=8)
    assert float(readout.rf.delay) == pytest.approx(DEAD + UNBLANK - 20e-6 + extra)


def test_a_short_ptx_pulse_starts_at_its_own_dead_time():
    system = _system()
    rf = pp.make_ptx_pulse(np.full((2, 10), 100.0 + 0j), system=system)
    assert float(rf.shape_dur) == pytest.approx(20e-6)
    assert float(rf.delay) == pytest.approx(pp.calc_rf_dead_time(system, 20e-6))
