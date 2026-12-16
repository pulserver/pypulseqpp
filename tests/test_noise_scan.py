import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences


def test_a_noise_scan_flags_every_readout_noise_and_plays_no_rf_or_gradient():
    seq = sequences.noise_scan(dwell=4e-6, n_samples=256, n_readouts=8)
    events = np.asarray(seq._native.block_events())

    assert np.all(events[:, 4] > 0)
    assert not events[:, 1:4].any()
    assert seq.evaluate_labels(evolution="adc")["NOISE"].tolist() == [1] * 8


def test_a_noise_scan_reads_at_the_given_dwell_and_sample_count():
    seq = sequences.noise_scan(dwell=4e-6, n_samples=256, n_readouts=2)
    adc = seq.get_block(1).adc

    assert adc.num_samples == 256
    assert adc.dwell == pytest.approx(4e-6)


def test_a_noise_scan_creates_one_adc_event_and_blocks_on_the_block_raster():
    system = pp.Opts()
    seq = sequences.noise_scan(system, dwell=4e-6, n_samples=200, n_readouts=5)
    events = np.asarray(seq.remove_duplicates()._native.block_events())
    durations = np.asarray(seq._native.block_durations())

    assert np.unique(events[:, 4]).size == 1
    steps = durations / system.block_duration_raster
    assert np.allclose(steps, np.round(steps))


@pytest.mark.parametrize(("n_samples", "n_readouts"), [(0, 4), (256, 0)])
def test_a_noise_scan_refuses_an_empty_acquisition(n_samples, n_readouts):
    with pytest.raises(ValueError):
        sequences.noise_scan(dwell=4e-6, n_samples=n_samples, n_readouts=n_readouts)


def test_noise_scan_is_named_noise():
    seq = sequences.noise_scan(dwell=4e-6, n_samples=64, n_readouts=2)
    assert seq.get_definition("Name") == "noise"
