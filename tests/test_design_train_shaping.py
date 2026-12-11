"""Train period and ramp slew chosen from the scanner's forbidden bands and nerve model."""

from __future__ import annotations

import copy

import pytest

import pypulseqpp as pp
from pypulseqpp import safety
from pypulseqpp import sequences as design

MODEL = safety.ChronaxieModel(chronaxie=360e-6, rheobase=20.0, alpha=0.333)
PNS_LIMIT = 0.8


def band(f_min, f_max, tolerance=0.0):
    return safety.ForbiddenBand(None, f_min, f_max, tolerance)


@pytest.fixture
def system():
    return pp.Opts(
        max_grad=50,
        grad_unit="mT/m",
        max_slew=180,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        rf_ringdown_time=20e-6,
        adc_dead_time=10e-6,
    )


def with_safety(system, **limits):
    shaped = copy.copy(system)
    for name, value in limits.items():
        setattr(shaped, name, value)
    return shaped


def readout(system, flyback=False):
    excitation = design.SpatialSelectiveExcitation(system, 60.0, 3e-3)
    return design.EpiReadout2D(
        system,
        excitation.rf,
        excitation.gz,
        excitation.gz_reph,
        fov=0.22,
        matrix=96,
        readout_bandwidth_hz=250e3,
        flyback=flyback,
    )


def test_a_frequency_clear_of_every_band_is_kept():
    assert safety.allowed_frequency(400.0, [band(500.0, 700.0)]) == 400.0


def test_a_fundamental_in_a_band_drops_a_margin_below_its_lower_edge():
    found = safety.allowed_frequency(600.0, [band(500.0, 700.0)], margin=50.0)
    assert found == pytest.approx(450.0)


def test_a_third_harmonic_in_a_band_lowers_the_fundamental_below_it():
    found = safety.allowed_frequency(
        400.0, [band(1100.0, 1300.0)], harmonics=(1, 3), margin=0.0
    )
    assert found == pytest.approx(1100.0 / 3)


def test_a_band_whose_tolerance_the_amplitude_does_not_exceed_is_not_avoided():
    found = safety.allowed_frequency(600.0, [band(500.0, 700.0, 10.0)], amplitude=8.0)
    assert found == 600.0


def test_lowering_below_one_band_into_another_lowers_below_both():
    bands = [band(500.0, 700.0), band(450.0, 520.0)]
    found = safety.allowed_frequency(600.0, bands, margin=0.0)
    assert found == pytest.approx(450.0)


def test_a_system_without_safety_limits_designs_the_train_unchanged(system):
    plain = readout(system)
    shaped = readout(with_safety(system))
    assert shaped.esp == plain.esp
    assert len(shaped.seq.block_events) == len(plain.seq.block_events)


@pytest.mark.parametrize("flyback", [False, True])
def test_an_echo_spacing_in_a_band_lengthens_until_the_read_gradient_clears_it(
    system, flyback
):
    cycle = 1.0 if flyback else 2.0
    plain = readout(system, flyback)
    f = 1.0 / (cycle * plain.esp)
    shaped = readout(
        with_safety(system, forbidden_bands=(band(f - 100.0, f + 100.0),)), flyback
    )
    assert shaped.esp > plain.esp
    assert 1.0 / (cycle * shaped.esp) <= f - 100.0 - safety.BAND_MARGIN_HZ + 1e-6


def test_the_read_train_is_held_under_the_nerve_target_while_the_prewinder_keeps_full_slew(
    system,
):
    shaped_system = with_safety(system, pns_model=MODEL, pns_limit=PNS_LIMIT)
    plain = readout(system)
    shaped = readout(shaped_system)
    assert shaped.esp > plain.esp

    train = pp.Sequence(system)
    for line in range(8):
        blip = shaped.gy_blips[line]
        train.add_block(shaped.gx[line], *([] if blip is None else [blip]))
    response = max(
        safety.check_pns(train, MODEL, rotation=onto, system=system)[1].peak.value
        for onto in safety._shaping._ONTO_EACH_AXIS
    )
    assert response <= pp.MAX_PNS_DERATE * PNS_LIMIT

    def slew(trapezoid):
        return abs(float(trapezoid.amplitude)) / float(trapezoid.rise_time)

    # The second block holds the read prewinder, designed under the full slew rate.
    prewinder = shaped.seq.get_block(2).gx
    assert slew(prewinder) > 1.5 * slew(shaped.gx[0])
