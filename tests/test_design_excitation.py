"""Slice/slab rephasing, crusher moments and module-centre timing."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences as design


def response(module, **kwargs):
    """MATLAB's six outputs, under the names MATLAB gives them."""
    mz_z, mz_xy, frequency, ref_eff, mx_xy, my_xy = module.sim_rf(**kwargs)
    return SimpleNamespace(
        mz_z=mz_z,
        mz_xy=mz_xy,
        frequency=frequency,
        ref_eff=ref_eff,
        mx_xy=mx_xy,
        my_xy=my_xy,
    )


GAMMA_TOLERANCE = 1e-6


@pytest.fixture
def system():
    return pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def _moment(event) -> float:
    """Zeroth moment of a gradient event, whichever kind it is."""
    if event.type == "trap":
        return float(event.area)
    return float(np.trapezoid(np.asarray(event.waveform), np.asarray(event.tt)))


# ----------------------------------------------------------------------
# Non-selective
# ----------------------------------------------------------------------


def test_hard_pulse_is_one_block_centred_on_its_middle(system):
    excitation = design.NonSelectiveExcitation(
        system, flip_angle_deg=10.0, duration_s=1e-3
    )
    assert len(excitation.blocks) == 1
    assert excitation.blocks[0] == (excitation.rf,)
    assert excitation.center == pytest.approx(0.5e-3)
    assert excitation.rf.use == "excitation"


def test_hard_pulse_flip_angle_is_the_envelope_integral(system):
    excitation = design.NonSelectiveExcitation(
        system, flip_angle_deg=90.0, duration_s=1e-3
    )
    signal = np.asarray(excitation.rf.signal)
    times = np.asarray(excitation.rf.t)
    flip_deg = np.rad2deg(2 * np.pi * np.abs(np.trapezoid(signal, times)))
    assert flip_deg == pytest.approx(90.0, rel=1e-2)


def test_an_uncrushed_inversion_is_adiabatic_and_carries_no_gradient(system):
    inversion = design.InversionPreparation(system, duration_s=8e-3, spoiling_cycles=0)
    assert len(inversion.blocks) == 1
    assert inversion.rf_prep.use == "inversion"
    assert inversion.duration == pytest.approx(8e-3)
    # An adiabatic sweep is not symmetric, so its reference is not the middle.
    assert inversion.center != pytest.approx(4e-3)


# ----------------------------------------------------------------------
# Spatially selective
# ----------------------------------------------------------------------


def test_a_slice_keeps_its_rephaser_in_a_second_block(system):
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3)
    assert len(excitation.blocks) == 2
    assert excitation.blocks[0] == (excitation.rf, excitation.gz)
    assert excitation.blocks[1] == (excitation.gz_reph,)


def _moment_after(module, since: float, axis: int = 2) -> float:
    """Integral of the module's gradient on ``axis`` from ``since`` to its end.

    Read off the played waveform rather than off the events, so ramps count
    the way the scanner plays them.
    """
    times, amplitudes = np.asarray(module.waveforms_and_times()[0][axis])
    grid = np.unique(np.concatenate([times, [since]]))
    grid = grid[grid >= since]
    return float(np.trapezoid(np.interp(grid, times, amplitudes), grid))


def test_the_rephaser_undoes_the_selection_moment_after_isocentre(system):
    """Half the selection lobe dephases the slice; the rephaser puts it back.

    Measured from the RF isodelay, because that is where the transverse
    magnetisation starts accruing phase, and over the whole module, because
    the rephaser is in a block of its own.
    """
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3)
    scale = abs(excitation.gz.area)
    assert _moment_after(excitation, excitation.center) == pytest.approx(
        0.0, abs=1e-3 * scale
    )


def test_without_rephasing_the_slice_is_left_dephased(system):
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3, rephase=False)
    scale = abs(excitation.gz.area)
    assert abs(_moment_after(excitation, excitation.center)) > 0.4 * scale


def test_a_slab_merges_the_rephaser_into_one_gradient(system):
    slab = design.SpatialSelectiveExcitation(system, 8.0, 0.12, is_slab=True)
    assert len(slab.blocks) == 1
    assert slab.blocks[0] == (slab.rf, slab.gz)
    assert slab.gz.type == "grad"


def test_merging_moves_the_rephaser_without_changing_the_net_moment(system):
    """The slab and the slice deliver the same total moment, differently."""
    slice_ = design.SpatialSelectiveExcitation(system, 8.0, 0.12)
    slab = design.SpatialSelectiveExcitation(system, 8.0, 0.12, is_slab=True)

    separate = _moment(slice_.gz) + _moment(slice_.gz_reph)
    assert _moment(slab.gz) == pytest.approx(separate, rel=1e-6)


def test_a_slab_without_rephasing_is_the_selection_lobe_alone(system):
    """Nothing to concatenate, so the trapezoid is handed over as it stands."""
    rephased = design.SpatialSelectiveExcitation(system, 8.0, 0.12, is_slab=True)
    slab = design.SpatialSelectiveExcitation(
        system, 8.0, 0.12, is_slab=True, rephase=False
    )

    assert len(slab.blocks) == 1
    assert slab.gz.type == "trap"
    assert _moment(slab.gz) > _moment(rephased.gz)


def test_a_slice_without_rephasing_drops_the_second_block(system):
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3, rephase=False)
    assert len(excitation.blocks) == 1
    assert not hasattr(excitation.events, "gz_reph")


def test_center_is_the_isodelay_not_the_start_of_the_envelope(system):
    """The pulse sits on the gradient's flat top, so its delay counts."""
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3, duration_s=3e-3)
    assert excitation.rf.delay > 0
    assert excitation.center == pytest.approx(
        excitation.rf.delay + excitation.rf.center
    )


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_selection_axis_is_honoured(system, axis):
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3, axis=axis)
    assert excitation.gz.channel == axis
    assert excitation.gz_reph.channel == axis


def test_a_thicker_slab_needs_a_weaker_gradient(system):
    """Bandwidth is fixed by the pulse, so thickness sets the amplitude."""
    thin = design.SpatialSelectiveExcitation(system, 15.0, 3e-3)
    thick = design.SpatialSelectiveExcitation(system, 15.0, 12e-3)
    assert abs(thick.gz.amplitude) == pytest.approx(
        abs(thin.gz.amplitude) / 4.0, rel=1e-6
    )


@pytest.mark.parametrize("is_slab", [False, True])
@pytest.mark.parametrize("pulse_type", ["st", "ex"])
def test_the_thickness_selected_is_the_thickness_prescribed(
    system, pulse_type, is_slab
):
    """The pulse's measured bandwidth over the selection plateau."""
    excitation = design.SpatialSelectiveExcitation(
        system, 15.0, 5e-3, pulse_type=pulse_type, is_slab=is_slab
    )
    selected = pp.calc_rf_bandwidth(excitation.rf) / excitation.selection_amplitude

    assert selected == pytest.approx(5e-3, rel=1e-9)
    assert excitation.slice_thickness == pytest.approx(5e-3, rel=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"thickness_m": 0.0}, "thickness_m must be positive"),
        ({"duration_s": -1e-3}, "duration_s must be positive"),
        ({"axis": "w"}, "axis must be one of"),
    ],
)
def test_an_impossible_excitation_is_refused(system, kwargs, message):
    arguments = {"flip_angle_deg": 15.0, "thickness_m": 5e-3, **kwargs}
    with pytest.raises(ValueError, match=message):
        design.SpatialSelectiveExcitation(system, **arguments)


# ----------------------------------------------------------------------
# Preparation
# ----------------------------------------------------------------------


def test_inversion_preparation_is_a_pulse_and_a_crusher(system):
    prep = design.InversionPreparation(system, duration_s=8e-3)
    assert len(prep.blocks) == 2
    assert prep.blocks[0] == (prep.rf_prep,)
    assert prep.blocks[1] == (prep.gz_spoil,)


def test_the_crusher_winds_the_cycles_it_was_asked_for(system):
    """Cycles across a voxel is an area: `cycles / voxel_size`."""
    prep = design.InversionPreparation(system, spoiling_cycles=6.0, voxel_size_m=1e-3)
    assert _moment(prep.gz_spoil) == pytest.approx(6.0 / 1e-3, rel=1e-3)


def test_labels_get_one_slot_each_on_the_inversion_block(system):
    prep = design.InversionPreparation(system, labels=("REP", "SET"))
    assert [event.label for event in prep.prep_labels] == ["REP", "SET"]
    assert prep.blocks[0] == (prep.rf_prep, *prep.prep_labels)


def test_one_label_is_published_as_the_event_itself(system):
    prep = design.InversionPreparation(system, labels=("REP",))
    assert prep.prep_labels.label == "REP"


def test_no_labels_publishes_nothing(system):
    prep = design.InversionPreparation(system)
    assert not hasattr(prep.events, "prep_labels")


def test_writing_a_label_shows_through_the_block(system):
    prep = design.InversionPreparation(system, labels=("REP", "SET"))
    prep.prep_labels[0].value = 7
    assert prep.blocks[0][1].value == 7


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"voxel_size_m": 0.0}, "voxel_size_m must be positive"),
        ({"spoiling_cycles": -1.0}, "spoiling_cycles must be >= 0"),
        ({"axis": "w"}, "axis must be one of"),
    ],
)
def test_an_impossible_preparation_is_refused(system, kwargs, message):
    with pytest.raises(ValueError, match=message):
        design.InversionPreparation(system, **kwargs)


# ----------------------------------------------------------------------
# Composition
# ----------------------------------------------------------------------


def test_modules_compose_into_a_plain_pypulseq_loop(system):
    prep = design.InversionPreparation(system, duration_s=8e-3)
    excitation = design.SpatialSelectiveExcitation(system, 15.0, 5e-3)

    seq = pp.Sequence(system)
    for block in prep.blocks:
        seq.add_block(*block)
    for shot in range(3):
        excitation.rf.phase_offset = 0.5 * shot
        for block in excitation.blocks:
            seq.add_block(*block)

    assert len(seq.block_events) == len(prep.blocks) + 3 * len(excitation.blocks)
    assert seq.check_timing()[0]


def test_sim_rf_answers_for_the_published_pulse(system):
    excitation = design.SpatialSelectiveExcitation(system, 90.0, 5e-3, pulse_type="ex")
    answer = response(excitation)
    assert answer.mz_z.shape == answer.frequency.shape
    # On resonance a 90 leaves essentially nothing along z.
    on_resonance = int(np.argmin(np.abs(answer.frequency)))
    assert abs(answer.mz_z[on_resonance]) < 0.2


@pytest.mark.parametrize(
    "build",
    [
        lambda s: design.SpatialSelectiveExcitation(s, 15.0, 5e-3),
        lambda s: design.SpatialSelectiveExcitation(s, 8.0, 0.12, is_slab=True),
        lambda s: design.SpatialSelectiveRefocusing(s, 180.0, 5e-3, voxel_size_m=1e-3),
        lambda s: design.NonSelectiveExcitation(s, 10.0),
        lambda s: design.NonSelectiveRefocusing(s, 180.0, voxel_size_m=1e-3),
        lambda s: design.FrequencySelectiveExcitation(s, 10.0, bandwidth_hz=500.0),
        lambda s: design.MultibandExcitation(
            s, 500.0, duration_s=5e-3, band_offset_hz=1000.0
        ),
        lambda s: design.SpatialSelective2DExcitation(s, 10.0, fov=0.2, matrix=16),
        lambda s: design.SpspExcitation(
            s, 30.0, thickness_m=10e-3, spectral_bandwidth_hz=300.0
        ),
    ],
)
def test_a_pulse_starts_after_the_transmit_dead_time_without_a_warning(build):
    system = pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Specified RF delay")
        module = build(system)
    blocks = (module.seq.get_block(i) for i in range(1, len(module.blocks) + 1))
    rf = next(block.rf for block in blocks if block.rf is not None)
    assert float(rf.delay) >= system.rf_dead_time


@pytest.mark.parametrize("thickness", [0.032, 0.128])
@pytest.mark.parametrize("slew", [150, 200])
def test_a_water_selective_slab_at_7t_is_designed_down_to_a_32_mm_slab(thickness, slew):
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=slew, slew_unit="T/m/s", B0=7.0
    )

    module = design.make_excitation(system, "spsp", 10.0, thickness)

    assert isinstance(module, design.SpspExcitation)
    assert module.gz is not None


@pytest.mark.parametrize("design_", design._excitation._choose.SPSP_DESIGNS)
def test_every_water_selective_design_excites_fat_at_7t_below_a_twentieth_of_water(
    design_,
):
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", B0=7.0
    )
    fat_hz = -3.4e-6 * system.gamma * 7.0
    n_subpulses, spectral_tbw = design_
    module = design.SpspExcitation(
        system,
        10.0,
        thickness_m=0.128,
        spectral_bandwidth_hz=abs(fat_hz),
        n_subpulses=n_subpulses,
        spectral_time_bw_product=spectral_tbw,
        is_slab=True,
    )
    _, mz_xy, frequency, *_ = module.sim_rf()
    transverse = np.abs(mz_xy)
    water = np.interp(0.0, frequency, transverse)
    for offset in (-100.0, 0.0, 100.0):
        assert np.interp(fat_hz + offset, frequency, transverse) < water / 20


def test_water_selective_slab_at_7t_keeps_methylene_in_the_stopband_300_hz_above_resonance():
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", B0=7.0
    )
    fat_hz = -3.4e-6 * system.gamma * 7.0
    module = design.make_excitation(system, "spsp", 10.0, 0.128)
    _, mz_xy, frequency, *_ = module.sim_rf()
    transverse = np.abs(mz_xy)
    on_resonance = np.interp(0.0, frequency, transverse)
    water = np.interp(300.0, frequency, transverse)
    assert water > 0.9 * on_resonance
    assert np.interp(fat_hz + 300.0, frequency, transverse) < water / 20


def test_water_selective_designs_below_7t_are_tried_shortest_envelope_first():
    from pypulseqpp.sequences._excitation._choose import (
        SPSP_MAX_ENVELOPE_S,
        spsp_designs,
    )

    fat_3t = 3.4e-6 * pp.Opts().gamma * 3.0
    order = spsp_designs(fat_3t)
    envelopes = [tbw / fat_3t for _, tbw in order]
    assert min(envelopes) > SPSP_MAX_ENVELOPE_S
    assert envelopes == sorted(envelopes)
    assert order[0] == (10, 3.0)


def test_water_selective_slab_at_7t_keeps_fat_below_a_twentieth_of_water_across_and_beyond_the_slab():
    system = pp.Opts(
        max_grad=80, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s", B0=7.0
    )
    fat_hz = -3.4e-6 * system.gamma * 7.0
    slab = 0.1152
    module = design.make_excitation(system, "spsp", 20.0, slab)
    waves = module.seq.waveforms_and_times(append_RF=True)[0]
    gz_time, gz = np.real(waves[2][0]), np.real(waves[2][1])
    rf_time, rf = np.real(waves[3][0]), waves[3][1]
    dt = 2e-6
    time = np.arange(0.0, max(gz_time.max(), rf_time.max()) + dt, dt)
    gradient = np.interp(time, gz_time, gz, left=0.0, right=0.0)
    b1 = np.interp(time, rf_time, rf.real, left=0.0, right=0.0) + 1j * np.interp(
        time, rf_time, rf.imag, left=0.0, right=0.0
    )
    z = np.linspace(-slab, slab, 97)

    def transverse(offset_hz):
        m = pp.sim_bloch(b1, np.outer(z, gradient) + offset_hz, dt)
        return np.abs(m[:, 0] + 1j * m[:, 1])

    water = transverse(0.0).max()
    for offset in (-100.0, 0.0, 100.0, 300.0):
        assert transverse(fat_hz + offset).max() < water / 20


def _seven_tesla():
    return pp.Opts(
        max_grad=80, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s", B0=7.0
    )


def test_a_sharper_spsp_subpulse_narrows_the_slab_by_a_stronger_selection():
    system = _seven_tesla()
    soft = design.make_excitation(system, "spsp", 15.0, 0.023)
    sharp = design.make_excitation(
        system, "spsp", 15.0, 0.023, spatial_time_bw_product=8.0
    )

    assert np.abs(sharp.rf.signal).max() > 1.5 * np.abs(soft.rf.signal).max()


def test_spsp_subpulse_time_bandwidth_products_fall_back_in_order_when_the_slew_refuses():
    system = _seven_tesla()
    with pytest.raises(ValueError, match="max_slew"):
        design.make_excitation(system, "spsp", 15.0, 0.008, spatial_time_bw_product=8.0)
    soft = design.make_excitation(system, "spsp", 15.0, 0.008)

    fallen = design.make_excitation(
        system, "spsp", 15.0, 0.008, spatial_time_bw_product=(8.0, 4.0)
    )

    np.testing.assert_allclose(fallen.rf.signal, soft.rf.signal)


def test_a_sharper_slr_profile_reaches_its_stopband_closer_to_the_slab_edge():
    soft = design.SpatialSelectiveExcitation(pp.Opts(), 15.0, 5e-3, time_bw_product=4.0)
    sharp = design.SpatialSelectiveExcitation(
        pp.Opts(), 15.0, 5e-3, time_bw_product=12.0
    )

    assert 1.0 < sharp.stopband_edge < soft.stopband_edge


@pytest.mark.parametrize("thickness", [0.02, 0.025, 0.05, 0.128])
def test_spsp_slabs_at_least_the_timing_thickness_play_one_rf_waveform(thickness):
    system = _seven_tesla()
    designed = design.make_excitation(
        system,
        "spsp",
        15.0,
        0.02,
        spatial_time_bw_product=(8.0, 4.0),
        spsp_timing_thickness_m=0.02,
    )

    thicker = design.make_excitation(
        system,
        "spsp",
        15.0,
        thickness,
        spatial_time_bw_product=(8.0, 4.0),
        spsp_timing_thickness_m=0.02,
    )

    np.testing.assert_allclose(thicker.rf.signal, designed.rf.signal)
    assert thicker.gz.amplitude * thickness == pytest.approx(
        designed.gz.amplitude * 0.02
    )


def test_an_spsp_slab_without_a_timing_thickness_changes_its_waveform_once_the_slew_binds():
    system = _seven_tesla()
    thick = design.make_excitation(
        system, "spsp", 15.0, 0.128, spatial_time_bw_product=8.0
    )
    thin = design.make_excitation(
        system, "spsp", 15.0, 0.02, spatial_time_bw_product=8.0
    )

    assert not np.allclose(thick.rf.signal, thin.rf.signal)
