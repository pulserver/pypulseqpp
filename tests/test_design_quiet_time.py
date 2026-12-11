"""The silence a readout module ends each repetition on, ``Opts.segment_dead_time`` plus ``segment_ringdown_time``."""

from __future__ import annotations

import numpy as np
import pytest
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

import pypulseqpp as pp
from pypulseqpp import sequences as design

QUIET = 108e-6
ADC_BUSY = 250e-6
RF_BUSY = 248e-6


def _system(quiet: float = 0.0) -> pp.Opts:
    return pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        grad_raster_time=4e-6,
        block_duration_raster=4e-6,
        rf_dead_time=100e-6,
        rf_ringdown_time=20e-6,
        adc_dead_time=10e-6,
        segment_ringdown_time=quiet,
        rf_ssp_clearance=RF_BUSY,
        adc_ssp_clearance=ADC_BUSY,
    )


def _silence(seq: pp.Sequence) -> tuple[float, float]:
    """Time from the last gradient, and from the last sample, to the end of ``seq``."""
    end = start = float(seq.duration()[0])
    gradient = sample = None
    for index in range(len(seq.block_durations), 0, -1):
        start -= seq.block_durations[index]
        block = seq.get_block(index)
        for g in (block.gx, block.gy, block.gz):
            if g is None or gradient is not None:
                continue
            if g.type == "trap":
                gradient = start + pp.calc_duration(g)
            else:
                active = np.flatnonzero(np.asarray(g.waveform))
                if active.size == 0:
                    continue
                last = int(active[-1])
                times = np.asarray(g.tt)
                after = times[last + 1] if last + 1 < times.size else g.shape_dur
                gradient = start + g.delay + after
        if block.adc is not None and sample is None:
            adc = block.adc
            sample = start + adc.delay + adc.num_samples * adc.dwell
    return end - gradient, end - sample


def _line(system: pp.Opts, **kwargs) -> design.LineReadout3D:
    exc = design.SpatialSelectiveExcitation(system, 15.0, 0.1, 1e-3)
    return design.LineReadout3D(
        system, exc.rf, exc.gz, fov=(0.22, 0.22, 0.1), matrix=(64, 64, 16), **kwargs
    )


def test_a_negative_segment_time_or_ssp_clearance_is_refused():
    with pytest.raises(ValueError, match="must not be negative"):
        pp.Opts(segment_ringdown_time=-1e-6)
    with pytest.raises(ValueError, match="must not be negative"):
        pp.Opts(adc_ssp_clearance=-1e-6)


def test_the_shortest_line_repetition_ends_on_the_quiet_time():
    """Its rewinder runs to the end of its block, so the quiet time is added whole."""
    plain = _line(_system())
    quiet = _line(_system(QUIET))

    assert quiet.duration - plain.duration == pytest.approx(QUIET)
    assert _silence(quiet.seq)[0] == pytest.approx(QUIET)


def test_a_requested_tr_is_kept_and_must_leave_the_quiet_time():
    shortest = _line(_system(QUIET)).duration

    assert _line(_system(QUIET), tr=shortest + 1e-3).duration == pytest.approx(
        shortest + 1e-3
    )
    with pytest.raises(ValueError, match="shorter than"):
        _line(_system(QUIET), tr=shortest - 4e-6)


def _bssfp(system: pp.Opts, **kwargs) -> design.BssfpReadout2D:
    exc = design.SpatialSelectiveExcitation(system, 40.0, 5e-3, 1e-3, rephase=False)
    return design.BssfpReadout2D(
        system,
        exc.rf,
        exc.gz,
        fov=(0.28, 0.28),
        matrix=(128, 128),
        half_flip_prep=False,
        **kwargs,
    )


@pytest.mark.parametrize("tr", [None, 8e-3])
def test_a_bssfp_repetition_ends_on_the_quiet_time_with_its_echo_at_half_tr(tr):
    bssfp = _bssfp(_system(QUIET), tr=tr)
    rf_centre = float(bssfp.rf.delay) + float(bssfp.rf.center)

    gradient, sample = _silence(bssfp.seq)

    assert bssfp.center - rf_centre == pytest.approx(0.5 * bssfp.tr)
    assert bssfp.seq.duration()[0] == pytest.approx(bssfp.tr)
    assert gradient >= QUIET - 1e-9
    assert sample >= QUIET + ADC_BUSY - 1e-9


def test_the_shortest_bssfp_repetition_holds_the_quiet_time_on_both_sides_of_its_echo():
    """The rewinders bound the rewind window, so the encode window grows as much."""
    plain = _bssfp(_system())
    quiet = _bssfp(_system(QUIET))

    assert quiet.tr - plain.tr == pytest.approx(2 * QUIET)


def _zte(system: pp.Opts) -> design.ZteReadout:
    rf = pp.make_block_pulse(
        np.deg2rad(4.0), duration=20e-6, system=system, use="excitation"
    )
    return design.ZteReadout(system, rf, fov=0.2, matrix=32, n_shots=8)


def test_a_zte_shell_ends_its_last_sample_the_ssp_clearance_and_segment_times_before_its_end():
    plain = _zte(_system())
    quiet = _zte(_system(QUIET))

    gradient, sample = _silence(quiet.seq)

    assert not hasattr(plain, "wait_close")
    assert sample >= QUIET + ADC_BUSY - 1e-9
    assert gradient >= QUIET - 1e-9
    assert quiet.tr == pytest.approx(plain.tr)


@pytest.mark.parametrize("tr", [None, 0.25])
def test_a_multislice_shot_plays_the_quiet_time_its_duration_counts(tr):
    """A sequence that closes its shots itself plays the readout's quiet time in that delay."""
    common = {"n_x": 64, "n_y": 32, "n_slices": 3, "tr": tr, "n_dummy": 0}
    plain = gre2d(_system(), **common)
    quiet = gre2d(_system(QUIET), **common)
    lines = 32

    longer = 0.0 if tr else 3 * QUIET

    assert float(quiet.definitions["TR"][0]) == pytest.approx(
        float(plain.definitions["TR"][0]) + longer
    )
    assert quiet.duration()[0] == pytest.approx(plain.duration()[0] + lines * longer)


def test_an_epi3d_gradient_echo_calibration_ends_each_view_on_the_quiet_time():
    """Each view of the 3D EPI gradient-echo calibration plays its readout's quiet time."""
    from pypulseqpp.sequences.sequence.epi3D_sequence import epi3d

    common = {
        "n_x": 32,
        "n_y": 32,
        "n_z": 8,
        "n_acs_y": 4,
        "n_acs_z": 2,
        "calibration": "gre",
        "field_pair": False,
    }
    plain = epi3d(_system(), **common)[0]
    quiet = epi3d(_system(QUIET), **common)[0]
    views = 4 * 2

    assert quiet.definitions["Name"].endswith("_calibration")
    gradient, sample = _silence(quiet)
    assert gradient >= QUIET - 1e-9
    assert sample >= QUIET + ADC_BUSY - 1e-9
    assert quiet.duration()[0] > plain.duration()[0] + views * (QUIET - 1e-9)
