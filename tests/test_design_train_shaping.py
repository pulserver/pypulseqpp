"""Train period and ramp slew chosen from the scanner's forbidden bands and nerve model."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import safety
from pypulseqpp import sequences as design
from pypulseqpp.safety import _shaping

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
    assert 1.0 / (cycle * shaped.esp) <= f - 100.0 - _shaping.BAND_MARGIN_HZ + 1e-6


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


@pytest.fixture
def system_3t():
    return pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s", B0=3.0
    )


def test_a_thin_spsp_slab_takes_the_ramp_slew_that_keeps_its_train_under_the_nerve_target(
    system_3t,
):
    plain = design.make_excitation(system_3t, "spsp", 12.0, 0.02)
    shaped = design.make_excitation(
        with_safety(system_3t, pns_model=MODEL, pns_limit=0.8), "spsp", 12.0, 0.02
    )
    _, before = safety.check_pns(plain.seq, MODEL, system=system_3t)
    _, after = safety.check_pns(shaped.seq, MODEL, system=system_3t)

    assert before.peak.value > 0.8
    assert after.peak.value <= 1.02 * pp.MAX_PNS_DERATE * 0.8
    assert shaped.n_subpulses == plain.n_subpulses


def test_an_spsp_design_whose_train_lies_in_a_band_is_passed_over_for_the_next(
    system_3t,
):
    plain = design.make_excitation(system_3t, "spsp", 12.0, 0.12)
    moved = design.make_excitation(
        with_safety(system_3t, forbidden_bands=(band(650.0, 800.0),)),
        "spsp",
        12.0,
        0.12,
    )
    everywhere = design.make_excitation(
        with_safety(system_3t, forbidden_bands=(band(100.0, 5000.0),)),
        "spsp",
        12.0,
        0.12,
    )

    assert moved.n_subpulses != plain.n_subpulses
    assert everywhere.n_subpulses == plain.n_subpulses


def test_a_wave_under_a_nerve_model_lowers_its_amplitude_and_keeps_its_cycles(system):
    from pypulseqpp.sequences._readout._common import make_wave

    def wave(limits):
        return make_wave(limits, 10e-3, 8, 0.03, sine="y", cosine="z", delay=0.0)

    plain_y, _, plain_peak = wave(system)
    gy, gz, peak = wave(with_safety(system, pns_model=MODEL, pns_limit=0.8))
    sequence = pp.Sequence(system)
    sequence.add_block(gy, gz)
    _, found = safety.check_pns(sequence, MODEL, system=system)

    assert peak < plain_peak
    assert found.peak.value <= 1.02 * pp.MAX_PNS_DERATE * 0.8
    assert pp.calc_duration(gy) == pp.calc_duration(plain_y)


def test_the_nerve_search_never_designs_a_train_below_its_floor(system, monkeypatch):
    """Two slew rates the raster rounds to one train read alike; the fit through them must not send the search near zero."""
    nerved = with_safety(
        system, pns_model=safety.ChronaxieModel(360e-6, 20.0), pns_limit=0.8
    )
    # Each slew rate is read on three axes; the third and fourth readings
    # are one train above target, read alike.
    responses = [2.0, 0.9, 0.73, 0.72999999] + [0.5] * 20
    readings = iter([value for value in responses for _ in range(3)])
    monkeypatch.setattr(
        safety._shaping,
        "check_pns",
        lambda *args, **kwargs: (
            True,
            SimpleNamespace(peak=SimpleNamespace(value=next(readings))),
        ),
    )
    tried = []

    def build(slew):
        tried.append(slew)
        return [(pp.make_trapezoid("x", area=100.0, system=nerved),)]

    safety.pns_limited_slew(build, nerved)

    assert min(tried) >= 0.25 * nerved.max_slew


def test_a_remembered_slew_rate_is_found_once_per_train_and_limits(system):
    found = []

    def find():
        found.append(1)
        return 1.0

    key = ("test train", safety._shaping.hashable({"steps": np.arange(3)}))
    safety._shaping.remembered_slew(key, system, find)
    safety._shaping.remembered_slew(key, system, find)
    safety._shaping.remembered_slew(key, with_safety(system, max_slew=1e9), find)

    assert len(found) == 2


def test_a_train_the_limits_cannot_design_is_refused_again_without_designing_it(
    system,
):
    found = []

    def find():
        found.append(1)
        raise ValueError("no train")

    for _ in range(2):
        with pytest.raises(ValueError, match="no train"):
            safety._shaping.remembered_slew(("refused train",), system, find)

    assert len(found) == 1
