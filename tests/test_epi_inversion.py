"""Interleaved IR and external FLEET/phase-reference contracts for 2D EPI."""

from collections import defaultdict

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences


def system():
    return pp.Opts(
        max_grad=50,
        grad_unit="mT/m",
        max_slew=200,
        slew_unit="T/m/s",
        B0=3.0,
        max_b1=14.0,
    )


def rf_times(seq):
    """RF centres grouped by physical slab/slice centre, in metres."""
    result = defaultdict(list)
    t = 0.0
    for i in range(1, seq.num_blocks + 1):
        block = seq.get_block(i)
        rf = block.rf
        if rf is not None and rf.use in ("inversion", "excitation"):
            position = round(float(rf.freq_offset / block.gz.amplitude), 7)
            result[(rf.use, position)].append(t + rf.delay + rf.center)
        t += block.block_duration
    return result


def clinical(**kwargs):
    opts = system()
    return sequences.epi2D_sequence(
        opts,
        **(
            {
                "fov_x": 0.24,
                "fov_y": 0.24,
                "n_x": 180,
                "n_y": 180,
                "n_slices": 18,
                "slice_thickness": 0.004,
                "slice_spacing": 0.004,
                "flip_angle_deg": 90,
                "te": 0.0179,
                "tr": None,
                "n_frames": 5,
                "ry": 3,
                "partial_fourier_y": 0.6,
                "n_acs_y": 48,
                "n_dummy": 1,
                "ti": 0.58,
                "fat_saturation": True,
                "fat_saturation_bandwidth_ppm": 3,
                "field_pair": False,
                "external_phase_reference": True,
                "fleet_dummy_shots": 0,
                "fleet_flip_angle_deg": 15,
            }
            | kwargs
        ),
    )


def test_ir_epi_acquires_every_slice_at_its_own_exact_ti_and_no_orphan_inversion():
    opts = system()
    calibration, seq = clinical()
    assert seq.check_timing()[0]
    assert pp.safety.check_max_grad(seq, opts)[0]
    assert pp.safety.check_max_slew(seq, opts)[0]
    assert pp.safety.check_grad_continuity(seq, opts)[0]
    times = rf_times(seq)
    positions = [pos for use, pos in times if use == "excitation"]
    assert len(positions) == 18
    for pos in positions:
        excitation = times["excitation", pos]
        inversion = times["inversion", pos]
        assert len(excitation) == 6
        # All acquired shots have a real predecessor inversion, not an
        # inversion at the nominal time of the centre of a gradient block.
        assert len(inversion) in (5, 6)
        assert max(inversion) < max(excitation)
        for exc in excitation[1:]:
            previous = max(inv for inv in inversion if inv < exc)
            assert exc - previous == pytest.approx(0.58, abs=opts.block_duration_raster)
        assert np.diff(excitation) == pytest.approx(
            [seq.definitions["TR"][0]] * 5, abs=1e-8
        )
    flags = seq.evaluate_labels(evolution="adc")
    assert len(flags["SLC"]) == 5 * 18 * 36
    assert set(flags["USER0"]) == set(range(36))
    assert not np.any(flags.get("PHASECORR", 0))
    assert not np.any(flags.get("NAV", 0))
    assert seq.definitions["ExternalPhaseReference"] == [1.0]
    assert calibration.definitions["ExternalPhaseReference"] == [1.0]
    assert len(calibration.evaluate_labels(evolution="adc")["LIN"]) == 18 * 48


def test_infeasible_exact_ti_is_refused_instead_of_silently_adjusted():
    with pytest.raises(ValueError, match=r"inversion.*overlaps"):
        clinical(tr=1.3)


def test_forward_and_reverse_fleet_are_separate_and_keep_the_same_readout():
    forward, reverse, seq = clinical(fleet_reversed=True)
    f, r = [x.evaluate_labels(evolution="adc") for x in (forward, reverse)]
    assert set(f["SET"]) == {0}
    assert set(r["SET"]) == {1}
    assert np.array_equal(f["LIN"] + r["LIN"], np.full_like(f["LIN"], 180))
    assert np.array_equal(f["USER0"], r["USER0"])
    assert (
        forward.definitions["EchoSpacing"]
        == reverse.definitions["EchoSpacing"]
        == seq.definitions["EchoSpacing"]
    )
    assert forward.duration()[0] == pytest.approx(reverse.duration()[0])
    assert forward.check_timing()[0] and reverse.check_timing()[0]


def test_local_reference_and_external_reference_are_mutually_exclusive():
    with pytest.raises(ValueError, match="local or external"):
        clinical(phase_reference=True)


def test_ir_does_not_invert_the_field_pair():
    chain = clinical(field_pair=True, field_pair_n_x=36, field_pair_n_y=36)
    assert len(chain) == 4
    for seq in chain[1:-1]:
        assert not any(use == "inversion" for use, _ in rf_times(seq))
        assert "TI" not in seq.definitions
