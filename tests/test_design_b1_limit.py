"""Pulses fitted to the system's peak-B1 limit: kept when within it, lengthened when not."""

from __future__ import annotations

import copy
import importlib

import numpy as np
import pypulseq as upstream
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences as design
from pypulseqpp.sequences.excitation._base import (
    ADIABATIC_MAX_STRETCH,
    ADIABATICITY_FLOOR,
    b1_fitted,
    held_sweep,
)

se2D = importlib.import_module("pypulseqpp.sequences.sequence.se2D_sequence")
zte3D = importlib.import_module("pypulseqpp.sequences.sequence.zte3D_sequence")

GAMMA = 42.576e6


def _limits(**kwargs):
    return pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", **kwargs
    )


def _peak(rf):
    return float(np.abs(np.asarray(rf.signal)).max())


def _design_limit(system):
    """The peak a fitted pulse may reach (Hz): the derated ``max_b1``."""
    return pp.MAX_B1_DERATE * system.max_b1


def _refocusing_thickness(module):
    return pp.calc_rf_bandwidth(module.rf_ref) / abs(module.selection_amplitude)


# --- Opts and cap_system --------------------------------------------------------


def test_opts_store_the_limit_as_gamma_b1():
    system = pp.Opts(max_b1=11.2)
    assert system.max_b1 == pytest.approx(11.2e-6 * system.gamma)
    assert pp.Opts(max_b1=0.112, b1_unit="G").max_b1 == pytest.approx(system.max_b1)
    assert pp.Opts(max_b1=500.0, b1_unit="Hz").max_b1 == 500.0


def test_opts_without_a_limit_have_none():
    assert pp.Opts().max_b1 is None


def test_an_unknown_b1_unit_is_refused():
    with pytest.raises(ValueError, match="b1_unit"):
        pp.Opts(max_b1=11.2, b1_unit="mT/m")


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_limit_that_is_not_positive_is_refused(value):
    with pytest.raises(ValueError, match="positive"):
        pp.Opts(max_b1=value)
    with pytest.raises(ValueError, match="positive"):
        pp.cap_system(pp.Opts(), max_b1=value)


def test_copies_and_the_text_form_carry_the_limit():
    system = pp.Opts(max_b1=11.2)
    assert copy.copy(system).max_b1 == system.max_b1
    assert copy.deepcopy(system).max_b1 == system.max_b1
    assert "max_b1" in str(system)


def test_cap_system_sets_a_limit_on_a_system_without_one():
    capped = pp.cap_system(pp.Opts(), max_b1=11.2)
    assert capped.max_b1 == pytest.approx(11.2e-6 * capped.gamma)


def test_cap_system_lowers_and_never_raises_the_limit():
    system = pp.Opts(max_b1=15.0)
    lowered = pp.cap_system(system, max_b1=11.2)
    assert lowered.max_b1 == pytest.approx(11.2e-6 * system.gamma)
    assert system.max_b1 == pytest.approx(15.0e-6 * system.gamma)
    assert pp.cap_system(system, max_b1=20.0).max_b1 == system.max_b1
    assert pp.cap_system(system, max_grad=20.0).max_b1 == system.max_b1


def test_cap_system_takes_a_plain_pypulseq_system():
    plain = upstream.Opts()
    assert getattr(pp.cap_system(plain, max_grad=20.0), "max_b1", None) is None
    capped = pp.cap_system(plain, max_b1=1.0, b1_unit="G")
    assert capped.max_b1 == pytest.approx(1e-4 * plain.gamma)
    assert not hasattr(plain, "max_b1")


# --- Derate ---------------------------------------------------------------------


def test_derating_scales_the_limit_once_and_leaves_the_scanners():
    system = pp.Opts(max_b1=11.2)
    once = pp.apply_system_derates(system)
    assert once.max_b1 == pytest.approx(pp.MAX_B1_DERATE * system.max_b1)
    assert pp.apply_system_derates(once).max_b1 == pytest.approx(once.max_b1)
    assert system.max_b1 == pytest.approx(11.2e-6 * system.gamma)
    half = pp.apply_system_derates(system, b1_derate=0.5)
    assert half.max_b1 == pytest.approx(0.5 * system.max_b1)


def test_derating_a_system_without_a_limit_sets_none():
    assert pp.apply_system_derates(pp.Opts()).max_b1 is None
    assert not hasattr(pp.apply_system_derates(upstream.Opts()), "max_b1")


def test_a_pulse_is_fitted_to_the_margin_whether_or_not_the_system_was_derated():
    system = _limits(max_b1=11.2)
    raw = design.SpatialSelectiveRefocusing(system, 5e-3)
    derated = design.SpatialSelectiveRefocusing(pp.apply_system_derates(system), 5e-3)
    assert raw.pulse_duration == derated.pulse_duration
    np.testing.assert_array_equal(raw.rf_ref.signal, derated.rf_ref.signal)
    custom = pp.apply_system_derates(system, b1_derate=0.5)
    assert design.SpatialSelectiveRefocusing(custom, 5e-3).pulse_duration > (
        raw.pulse_duration
    )


# --- b1_fitted ------------------------------------------------------------------


def _block(system):
    return lambda duration: pp.make_block_pulse(np.pi, duration=duration, system=system)


def test_a_pulse_within_the_limit_is_designed_as_given():
    system = pp.Opts(max_b1=20.0)
    duration, rf = b1_fitted(system, 1e-3, _block(system))
    assert duration == 1e-3
    assert rf.shape_dur == pytest.approx(1e-3)


def test_a_pulse_above_the_limit_is_lengthened_by_the_ratio():
    """A 180 hard pulse peaks at 1/(2 duration): 2.610 ms at 0.9 of 5 uT, 2.62 ms on the raster."""
    system = pp.Opts(max_b1=5.0)
    duration, rf = b1_fitted(system, 1e-3, _block(system))
    assert duration == pytest.approx(2.62e-3)
    assert _peak(rf) <= _design_limit(system)
    assert duration - system.grad_raster_time < 1 / (2 * _design_limit(system))


def test_a_pulse_that_cannot_fit_is_refused():
    system = pp.Opts(max_b1=5.0)
    fixed = pp.make_block_pulse(np.pi, duration=1e-3, system=system)
    with pytest.raises(ValueError, match="designed to"):
        b1_fitted(system, 1e-3, lambda _: fixed)


def test_a_pulse_lengthened_past_its_longest_duration_is_kept_there_above_the_limit():
    system = pp.Opts(max_b1=5.0)
    duration, rf = b1_fitted(system, 1e-3, _block(system), longest=2.0e-3)
    assert duration == pytest.approx(2.0e-3)
    assert _peak(rf) > _design_limit(system)
    assert b1_fitted(system, 1e-3, _block(system), longest=5e-3)[0] == pytest.approx(
        2.62e-3
    )


# --- Modules --------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda system: design.SpatialSelectiveExcitation(system, 90.0, 5e-3).rf,
        lambda system: design.SpatialSelectiveRefocusing(system, 5e-3).rf_ref,
        lambda system: design.NonSelectiveExcitation(system, 90.0, 0.2e-3).rf,
        lambda system: design.NonSelectiveRefocusing(system, duration_s=0.2e-3).rf_ref,
    ],
    ids=[
        "selective",
        "selective-refocusing",
        "nonselective",
        "nonselective-refocusing",
    ],
)
def test_without_a_limit_or_within_it_the_pulse_is_unchanged(build):
    reference = build(_limits())
    rf = build(_limits(max_b1=100.0))
    np.testing.assert_array_equal(rf.signal, reference.signal)
    assert rf.shape_dur == reference.shape_dur


def test_a_plain_pypulseq_system_designs_every_fitted_module():
    plain = upstream.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s"
    )
    assert design.SpatialSelectiveExcitation(plain, 90.0, 5e-3).pulse_duration == 3e-3
    assert design.SpatialSelectiveRefocusing(plain, 5e-3).pulse_duration == 3e-3
    assert design.NonSelectiveExcitation(plain, 90.0).pulse_duration == 1e-3
    assert design.NonSelectiveRefocusing(plain).pulse_duration == 1e-3


def test_a_selective_excitation_is_lengthened_and_keeps_its_slice():
    free = design.SpatialSelectiveExcitation(_limits(), 90.0, 5e-3)
    system = _limits(max_b1=5.0)
    held = design.SpatialSelectiveExcitation(system, 90.0, 5e-3)
    assert _peak(free.rf) > _design_limit(system)
    assert held.pulse_duration > free.pulse_duration
    assert held.rf.shape_dur == pytest.approx(held.pulse_duration)
    assert _peak(held.rf) <= _design_limit(system)
    assert held.slice_thickness == pytest.approx(5e-3, rel=1e-3)
    # The time-bandwidth product is held, so the selection plateau is lower.
    ratio = held.pulse_duration / free.pulse_duration
    assert abs(held.selection_amplitude) == pytest.approx(
        abs(free.selection_amplitude) / ratio, rel=0.02
    )


def test_a_selective_refocusing_is_lengthened_and_keeps_its_slice():
    """The 7 T case: a 3 ms 180 of 30 uT, under 11.2 uT held to 10.08 uT, is about 8.9 ms."""
    free = design.SpatialSelectiveRefocusing(_limits(), 5e-3)
    system = _limits(max_b1=11.2)
    held = design.SpatialSelectiveRefocusing(system, 5e-3)
    assert _peak(free.rf_ref) / GAMMA * 1e6 == pytest.approx(29.9, abs=0.1)
    assert held.pulse_duration == pytest.approx(8.9e-3, abs=0.1e-3)
    assert _peak(held.rf_ref) <= _design_limit(system)
    assert _refocusing_thickness(held) == pytest.approx(
        _refocusing_thickness(free), rel=1e-2
    )


@pytest.mark.parametrize("refocusing", [False, True])
def test_a_nonselective_pulse_is_lengthened_with_its_centre_on_the_raster(refocusing):
    system = _limits(max_b1=11.2)
    if refocusing:
        module = design.NonSelectiveRefocusing(system, duration_s=0.2e-3)
        rf = module.rf_ref
    else:
        module = design.NonSelectiveExcitation(system, 90.0, 0.2e-3)
        rf = module.rf
    assert module.pulse_duration > 0.2e-3
    assert _peak(rf) <= _design_limit(system)
    raster = system.block_duration_raster
    assert module.center / raster == pytest.approx(round(module.center / raster))


def test_a_hard_pulse_off_the_block_raster_is_lengthened_on_the_rf_raster():
    """A ZTE pulse is brief beside the dwell, so it is not padded to two block rasters."""
    system = _limits(max_b1=11.2)
    module = design.NonSelectiveExcitation(system, 4.0, 10e-6)
    assert 10e-6 < module.pulse_duration < 2 * system.block_duration_raster
    samples = module.pulse_duration / system.rf_raster_time
    assert samples == pytest.approx(round(samples))
    assert _peak(module.rf) <= _design_limit(system)


# --- Sequences ------------------------------------------------------------------

SMALL = {"n_dummy": 0, "n_x": 32, "n_y": 16, "n_acs_y": 0, "tr": None, "te": None}


def _rf_peaks(seq):
    return [
        _peak(block.rf)
        for block in (seq.get_block(i) for i in range(1, seq.num_blocks + 1))
        if getattr(block, "rf", None) is not None
    ]


def test_a_spin_echo_designs_under_the_7t_limit():
    free = se2D.se2d(**SMALL)
    system = pp.Opts(max_b1=11.2)
    held = se2D.se2d(system, **SMALL)
    assert held.check_timing()[0]
    assert max(_rf_peaks(held)) <= _design_limit(system)
    assert max(_rf_peaks(free)) > system.max_b1
    durations = sorted(
        block.rf.shape_dur
        for block in (held.get_block(i) for i in range(1, held.num_blocks + 1))
        if getattr(block, "rf", None) is not None
    )
    assert durations[-1] >= se2D.PULSE_DURATION
    # The shortest echo time follows the lengthened refocusing pulse.
    assert held.get_definition("TE")[0] > free.get_definition("TE")[0]


def test_a_zte_designs_under_the_7t_limit_at_its_default_flip():
    """At 2.5 degrees the 10 us pulse fits 10.08 uT in 18 us; at 3 it needs 20 us, two dwells."""
    system = pp.Opts(max_b1=11.2)
    with pytest.raises(ValueError, match="dwell"):
        zte3D.main(system, n=32, n_shots=2, n_dummy=0, flip_angle_deg=3.0)
    held = zte3D.main(system, n=32, n_shots=2, n_dummy=0)
    seq = held[-1] if isinstance(held, list) else held
    assert seq.check_timing()[0]
    assert max(_rf_peaks(seq)) <= _design_limit(system)


# --- Adiabatic pulses -----------------------------------------------------------

#: B1 scales and off-resonance band an inversion is judged over.
B1_SCALES = (0.7, 0.85, 1.0, 1.15, 1.3)
BAND_HZ = 250.0

MPRAGE_SMALL = {
    "mprage3D_sequence": {"n_x": 32, "n_y": 16, "n_z": 8, "ti": 100e-3, "tr": 300e-3},
    "mprage_stack_of_stars3D_sequence": {
        "n": 32,
        "n_z": 4,
        "ti": 100e-3,
        "tr": 500e-3,
    },
    "mprage_stack_of_spirals3D_sequence": {
        "n": 32,
        "n_z": 4,
        "n_shots": 4,
        "ti": 100e-3,
        "tr": 300e-3,
    },
}


def _worst_inversion(rf):
    """The highest Mz after ``rf`` over ``BAND_HZ`` at each of ``B1_SCALES``."""
    signal = np.asarray(rf.signal)
    worst = []
    for scale in B1_SCALES:
        scaled = pp.make_arbitrary_rf(
            signal * scale,
            flip_angle=np.pi,
            no_signal_scaling=True,
            dwell=float(rf.shape_dur) / signal.size,
            use="inversion",
        )
        mz, _, frequency = pp.sim_rf(scaled, df=5.0)[:3]
        worst.append(float(mz[np.abs(frequency) <= BAND_HZ].max()))
    return np.asarray(worst)


def test_held_sweep_keeps_a_hyperbolic_secants_bandwidth():
    kept = held_sweep("hypsec", 1.7)
    assert kept["beta"] * kept["mu"] == pytest.approx(800.0 * 4.9)
    assert held_sweep("hypsec", 1.0) == {"beta": 800.0, "mu": 4.9}
    assert held_sweep("bir4", 1.7) == {}


def test_half_passages_default_to_the_upstream_sweep():
    down, _ = pp.make_half_passages(4e-3)
    full = upstream.make_adiabatic_pulse(
        "hypsec", duration=8e-3, dwell=10e-6, adiabaticity=8, use="preparation"
    )
    np.testing.assert_allclose(
        np.asarray(down.signal),
        np.asarray(full.signal)[: np.asarray(full.signal).size // 2],
    )


@pytest.mark.parametrize("max_b1", [None, 100.0])
def test_an_inversion_without_a_limit_or_within_it_is_unchanged(max_b1):
    reference = pp.make_adiabatic_pulse("hypsec", duration=10e-3, use="inversion")
    module = design.InversionPreparation(pp.Opts(max_b1=max_b1))
    np.testing.assert_array_equal(module.rf_prep.signal, reference.signal)
    assert module.pulse_duration == 10e-3
    assert module.adiabaticity == 4


def test_an_inversion_is_lengthened_at_its_adiabaticity_and_inverts_as_well():
    """The 7 T case: the 13.2 uT inversion fits 10.08 uT at 17.26 ms, adiabaticity 4."""
    free = design.InversionPreparation(pp.Opts())
    system = pp.Opts(max_b1=11.2)
    held = design.InversionPreparation(system)
    assert _peak(free.rf_prep) / GAMMA * 1e6 == pytest.approx(13.24, abs=0.01)
    assert _peak(held.rf_prep) <= _design_limit(system)
    assert held.adiabaticity == 4
    # The peak falls as the square root of the duration.
    stretch = (_peak(free.rf_prep) / _design_limit(system)) ** 2
    assert held.pulse_duration == pytest.approx(10e-3 * stretch, abs=10e-6)
    assert held.rf_prep.shape_dur == pytest.approx(held.pulse_duration)
    np.testing.assert_allclose(
        _worst_inversion(held.rf_prep), _worst_inversion(free.rf_prep), atol=0.015
    )


def test_an_inversion_past_twice_its_duration_lowers_its_adiabaticity_to_the_floor():
    system = pp.Opts(max_b1=9.5)
    held = design.InversionPreparation(system)
    assert held.pulse_duration == pytest.approx(ADIABATIC_MAX_STRETCH * 10e-3)
    assert ADIABATICITY_FLOOR * 4 <= held.adiabaticity < 4
    assert _peak(held.rf_prep) <= _design_limit(system)
    worst = _worst_inversion(held.rf_prep)
    # At the floor the inversion is still at least 0.98 at the nominal B1 and
    # 0.8 at 0.7 of it, over the band.
    assert worst[B1_SCALES.index(1.0)] < -0.98
    assert worst.max() < -0.8


def test_an_inversion_that_cannot_fit_is_refused():
    with pytest.raises(ValueError, match="adiabaticity"):
        design.InversionPreparation(pp.Opts(max_b1=9.0))


def test_the_adiabaticity_floor_inverts_better_than_half_the_adiabaticity():
    """Halving the adiabaticity, 4 to 2, leaves 0.6 inverted at 0.7 of the B1; the floor leaves 0.8."""
    floor = design.InversionPreparation(pp.Opts(), adiabaticity=4 * ADIABATICITY_FLOOR)
    half = design.InversionPreparation(pp.Opts(), adiabaticity=2)
    assert _worst_inversion(floor.rf_prep)[0] < -0.8
    assert _worst_inversion(half.rf_prep)[0] > -0.65


def test_a_t2_preparation_is_lengthened_and_keeps_its_echo_time():
    system = pp.Opts(max_b1=15.0)
    free = design.T2Preparation(pp.Opts(), 80e-3)
    held = design.T2Preparation(system, 80e-3)
    assert held.half_passage_duration > 4e-3
    assert held.refocusing_duration > 10.24e-3
    assert held.half_passage_adiabaticity == held.refocusing_adiabaticity == 8
    for rf in (held.rf_prep, held.rf_ref, held.rf_store):
        assert _peak(rf) <= _design_limit(system)
    assert held.echo_time == pytest.approx(free.echo_time, abs=20e-6)


def test_a_t2_preparation_at_7t_needs_a_lower_adiabaticity():
    """Its pulses need adiabaticity 4.6 at twice their duration: below 0.75 of 8, above 0.75 of 6."""
    system = pp.Opts(max_b1=11.2)
    with pytest.raises(ValueError, match="adiabaticity"):
        design.T2Preparation(system, 80e-3)
    held = design.T2Preparation(system, 80e-3, adiabaticity=6)
    assert held.refocusing_adiabaticity < 6
    for rf in (held.rf_prep, held.rf_ref, held.rf_store):
        assert _peak(rf) <= _design_limit(system)


@pytest.mark.parametrize("name", MPRAGE_SMALL)
def test_an_mprage_designs_under_the_7t_limit(name):
    system = pp.Opts(max_b1=11.2)
    sequence = importlib.import_module(f"pypulseqpp.sequences.sequence.{name}")
    free = sequence.main(pp.Opts(), **MPRAGE_SMALL[name], n_dummy=0)
    held = sequence.main(system, **MPRAGE_SMALL[name], n_dummy=0)
    assert held.check_timing()[0]
    assert max(_rf_peaks(free)) > system.max_b1
    assert max(_rf_peaks(held)) <= _design_limit(system)
    assert held.get_definition("TI")[0] == pytest.approx(
        free.get_definition("TI")[0], abs=20e-6
    )


def _fat_saturation(**limits):
    return design.FatSaturation(_limits(B0=7.0, **limits)).rf_prep


def test_a_fat_saturation_within_the_limit_keeps_its_passband():
    reference = _fat_saturation()
    rf = _fat_saturation(max_b1=25.0)
    assert rf.shape_dur == reference.shape_dur


def test_a_fat_saturation_above_the_limit_is_lengthened_down_to_its_narrowest_passband():
    reference = _fat_saturation()
    limit = 0.9 * _peak(reference) / GAMMA * 1e6
    held = _fat_saturation(max_b1=limit)
    assert reference.shape_dur < held.shape_dur
    assert _peak(held) <= pp.MAX_B1_DERATE * limit * GAMMA / 1e6 * (1 + 1e-6)
    narrowest = _fat_saturation(max_b1=0.1)
    passband = 1e-6 * GAMMA * 7.0 * design.FAT_SAT_MIN_BANDWIDTH_PPM
    assert narrowest.shape_dur == pytest.approx(2.0 / passband, abs=4e-6)
    assert len(narrowest.signal) % 2 == 0


def test_a_saturation_band_above_the_limit_is_lengthened_at_its_time_bandwidth_product():
    def band(**limits):
        return design.SpatialSaturation(_limits(**limits), (0, 1, 0), 0.05, 0.02)

    free, held = band(), band(max_b1=2.0)
    assert held.rf_prep.shape_dur > free.rf_prep.shape_dur
    assert _peak(held.rf_prep) <= pp.MAX_B1_DERATE * 2.0 * GAMMA / 1e6 * (1 + 1e-6)
    # Same slab: the selection amplitude falls as the pulse lengthens.
    ratio = free.rf_prep.shape_dur / held.rf_prep.shape_dur
    assert held.gy_sel.amplitude == pytest.approx(
        free.gy_sel.amplitude * ratio, rel=1e-6
    )
