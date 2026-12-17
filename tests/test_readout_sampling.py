"""Acquired k-space of the non-Cartesian readouts, read from the gradients they play."""

import numpy as np
import pytest
from zoo import SMALL

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences._readout._trajectories import Radial

FOV, MATRIX = 0.22, 220

#: Gradient, RF, ADC and block rasters of three scanner families, and an ADC
#: raster coarser than the 4 us dwell a 250 kHz readout asks for.
RASTERS = {
    "siemens": {
        "grad_raster_time": 10e-6,
        "rf_raster_time": 1e-6,
        "adc_raster_time": 100e-9,
        "block_duration_raster": 10e-6,
    },
    "ge": {
        "grad_raster_time": 4e-6,
        "rf_raster_time": 2e-6,
        "adc_raster_time": 2e-6,
        "block_duration_raster": 4e-6,
    },
    "coarse_adc": {"adc_raster_time": 20e-6},
}


def _system(rasters):
    return pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        **RASTERS[rasters],
    )


def _acquired(arm):
    """K-space (1/m) at the ADC samples of ``arm``, played from k = 0."""
    seq = pp.Sequence(arm.system)
    if arm.prewinders:
        seq.add_block(*arm.prewinders)
    seq.add_block(*arm.gradients, arm.adc)
    if arm.rewinders:
        seq.add_block(*arm.rewinders)
    return np.asarray(seq.calculate_kspace()[0])[: len(arm.axes)].T


def _largest_step(k):
    return float(np.max(np.linalg.norm(np.diff(k, axis=0), axis=1)))


def _spiral_path():
    return pp.calc_spiral_trajectory(FOV, MATRIX, 16)


def _path_fov(path):
    return MATRIX / (2 * float(np.max(np.linalg.norm(path, axis=1))))


ARMS = {
    "spiral": (lambda system: sequences.Spiral(system, FOV, MATRIX, 16), FOV),
    "rosette": (lambda system: sequences.Rosette(system, FOV, 64), FOV),
    "arbitrary_spiral": (
        lambda system: sequences.Arbitrary(system, _spiral_path(), matrix=MATRIX),
        _path_fov(_spiral_path()),
    ),
}


@pytest.mark.parametrize("rasters", RASTERS)
@pytest.mark.parametrize("name", ARMS)
def test_adjacent_acquired_samples_are_within_one_over_fov(name, rasters):
    make, fov = ARMS[name]

    k = make(_system(rasters)).adc_trajectory()

    assert _largest_step(k) <= 1.0 / fov * (1 + 1e-3)


@pytest.mark.parametrize("rasters", RASTERS)
@pytest.mark.parametrize("name", ARMS)
def test_adc_trajectory_is_the_k_space_the_prewinder_and_readout_play(name, rasters):
    arm = ARMS[name][0](_system(rasters))

    assert np.allclose(arm.adc_trajectory(), _acquired(arm), atol=1e-6)


def test_adc_trajectory_turns_with_the_interleaf():
    arm = sequences.Spiral(pp.Opts(), FOV, MATRIX, 16)
    angle = 0.7
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    turned = arm.rotated(angle).adc_trajectory()

    assert np.allclose(turned, arm.adc_trajectory() @ turn.T, atol=1e-3)


@pytest.mark.parametrize("rasters", RASTERS)
def test_an_arbitrary_spiral_path_is_sampled_to_its_end(rasters):
    path = _spiral_path()
    system = _system(rasters)
    arm = sequences.Arbitrary(system, path, matrix=MATRIX)

    k = arm.adc_trajectory()

    # The sample count is a multiple of the ADC divisor, so the last few
    # dwells of the arm may stay unsampled.
    reach = (system.adc_samples_divisor + 1) / _path_fov(path)
    assert np.linalg.norm(k[-1] - path[-1]) <= reach


@pytest.mark.parametrize("rasters", RASTERS)
def test_an_arbitrary_spoke_takes_one_sample_per_matrix_point(rasters):
    kmax = MATRIX / (2 * FOV)
    spoke = np.column_stack([np.linspace(-kmax, kmax, MATRIX), np.zeros(MATRIX)])

    arm = sequences.Arbitrary(_system(rasters), spoke, matrix=MATRIX)
    k = arm.adc_trajectory()

    assert arm.n_samples == MATRIX
    assert _largest_step(k) <= 1.0 / FOV * (1 + 1e-3)


@pytest.mark.parametrize("rasters", RASTERS)
def test_a_radial_spoke_spans_the_diameter_in_matrix_steps(rasters):
    arm = Radial(_system(rasters), FOV, MATRIX)

    k = arm.adc_trajectory()[:, 0]

    assert np.allclose(np.diff(k), 1.0 / FOV, rtol=1e-3)


@pytest.mark.parametrize("dead_time", [0.0, 10e-6])
@pytest.mark.parametrize("matrix,oversampling,count", [(31, 1.0, 32), (32, 1.01, 36)])
def test_radial_rounds_up_the_adc_count_without_changing_the_spoke(
    dead_time, matrix, oversampling, count
):
    divisor = 4
    system = pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        adc_samples_divisor=divisor,
        adc_dead_time=dead_time,
        **RASTERS["siemens"],
    )
    arm = Radial(
        system, FOV, matrix, readout_bandwidth_hz=250e3, oversampling=oversampling
    )
    assert arm.n_samples == count

    # Compare against the actual played gradients and ADC timestamps, not the
    # design polyline. Sample bin edges span the requested k-space diameter.
    seq = pp.Sequence(arm.system)
    seq.add_block(*arm.prewinders)
    seq.add_block(*arm.gradients, arm.adc)
    seq.add_block(*arm.rewinders)
    ok, errors = seq.check_timing()
    assert ok, errors
    k = np.asarray(seq.calculate_kspace()[0])[0]
    expected_step = matrix / (FOV * arm.n_samples)
    expected = (np.arange(arm.n_samples) + 0.5 - arm.n_samples / 2) * expected_step
    np.testing.assert_allclose(k, expected, rtol=0, atol=1e-3 / FOV)
    assert _largest_step(k[:, None]) <= 1 / (FOV * oversampling) * (1 + 1e-3)
    np.testing.assert_allclose(arm.adc_trajectory()[:, 0], k, atol=1e-6)
    total_area = sum(g.area for g in (*arm.prewinders, *arm.gradients, *arm.rewinders))
    assert abs(total_area) < 1e-3 / FOV


NONCARTESIAN = [
    name
    for name in sequences.ZOO
    if any(kind in name for kind in ("radial", "spiral", "stars"))
]


def _moments(seq):
    """Gradient area (1/m) of each excitation-to-excitation interval, per axis."""
    waves, excitations, _, _, _ = seq.waveforms_and_times()
    edges = np.append(np.asarray(excitations[0]), seq.duration()[0])
    areas = []
    for wave in waves[:3]:
        times, amplitudes = np.asarray(wave[0]), np.asarray(wave[1])
        accumulated = np.concatenate(
            [[0.0], np.cumsum(np.diff(times) * (amplitudes[1:] + amplitudes[:-1]) / 2)]
        )
        areas.append(np.diff(np.interp(edges, times, accumulated)))
    return np.array(areas)


@pytest.mark.parametrize("rasters", ["siemens", "ge"])
@pytest.mark.parametrize("name", NONCARTESIAN)
def test_shipped_noncartesian_readouts_rewind_in_plane_and_spoil_on_a_fixed_axis(
    name, rasters
):
    seq = getattr(sequences, name)(_system(rasters), **SMALL[name])
    fov = float(seq.get_definition("FOV")[0])
    inversion = "mprage" in name

    areas = _moments(seq)[:, :-1]
    if inversion:
        # The inversion and its spoiler fall in the interval that closes a train.
        trains = np.isclose(areas[2], np.median(areas[2]), rtol=0, atol=1e-3 / fov)
        areas = areas[:, trains]

    assert seq.check_timing()[0]
    assert np.max(np.abs(areas[:2])) * fov < 1e-3
    assert np.ptp(areas[2]) * fov < 1e-3


@pytest.mark.parametrize("rasters", RASTERS)
@pytest.mark.parametrize("name", NONCARTESIAN)
def test_shipped_noncartesian_readouts_sample_within_one_over_fov(name, rasters):
    seq = getattr(sequences, name)(_system(rasters), **SMALL[name])
    fov = float(seq.get_definition("FOV")[0])
    k, _, _, _, t = seq.calculate_kspace()
    k, t = np.asarray(k)[:2], np.asarray(t)

    within = np.diff(t) < 1.5 * np.min(np.diff(t))
    steps = np.linalg.norm(np.diff(k, axis=1), axis=0)[within]

    assert np.max(steps) <= 1.0 / fov * (1 + 1e-3)


SPOILED = [name for name in NONCARTESIAN if not name.startswith("se_")]


@pytest.mark.parametrize("name", SPOILED)
def test_the_z_spoiler_winds_its_cycles_across_one_slice_or_partition(name):
    module = getattr(sequences, name)
    seq = module(**SMALL[name])
    voxel = float(seq.get_definition("FOV")[2]) / float(seq.get_definition("Matrix")[2])

    cycles = set()
    for index in range(1, len(seq.block_events) + 1):
        block = seq.get_block(index)
        z_only = block.gz is not None and block.gx is None and block.gy is None
        if z_only and block.rf is None and block.adc is None:
            cycles.add(round(abs(float(block.gz.area)) * voxel, 6))

    assert module.SPOILING_CYCLES in cycles


def _excitation_phase_offsets(seq):
    """Receiver phase less the excitation's phase at its centre, per readout (rad)."""
    rf, offsets = None, []
    for index in range(1, len(seq.block_events) + 1):
        block = seq.get_block(index)
        if block.rf is not None and block.rf.use == "excitation":
            rf = block.rf
        if block.adc is not None and rf is not None:
            at_centre = rf.phase_offset + 2 * np.pi * rf.freq_offset * rf.center
            offsets.append(np.angle(np.exp(1j * (block.adc.phase_offset - at_centre))))
    return np.array(offsets)


@pytest.mark.parametrize("rasters", ["siemens", "ge"])
@pytest.mark.parametrize("name", NONCARTESIAN)
def test_the_receiver_follows_the_excitation_phase_of_every_shot(name, rasters):
    seq = getattr(sequences, name)(_system(rasters), **SMALL[name])

    assert np.ptp(_excitation_phase_offsets(seq)) < 1e-9


@pytest.mark.parametrize("rasters", ["siemens", "ge"])
@pytest.mark.parametrize("name", NONCARTESIAN)
def test_played_gradients_are_continuous_and_within_the_slew_limit(name, rasters):
    system = _system(rasters)
    seq = getattr(sequences, name)(system, **SMALL[name])

    for wave in seq.waveforms_and_times()[0][:3]:
        times, amplitudes = np.asarray(wave[0]), np.asarray(wave[1])
        spans, steps = np.diff(times), np.diff(amplitudes)
        timed = spans > 1e-12
        assert np.all(np.abs(steps[~timed]) < 1e-6 * system.max_grad)
        assert np.max(np.abs(steps[timed] / spans[timed])) <= system.max_slew * (
            1 + 1e-6
        )


@pytest.mark.parametrize("rasters", ["siemens", "ge"])
@pytest.mark.parametrize("name", NONCARTESIAN)
def test_the_first_readout_crosses_the_centre_within_a_dwell_of_te(name, rasters):
    seq = getattr(sequences, name)(_system(rasters), **SMALL[name])
    k, _, excitations, _, t = seq.calculate_kspace()
    k, t, excitations = np.asarray(k), np.asarray(t), np.asarray(excitations)
    dwell = np.min(np.diff(t))
    breaks = np.flatnonzero(np.diff(t) > 1.5 * dwell)
    first = slice(0, breaks[0] + 1 if breaks.size else t.size)
    excited = excitations[excitations < t[0]].max()

    crossing = t[first][np.argmin(np.linalg.norm(k[:2, first], axis=0))]
    te = float(np.atleast_1d(seq.get_definition("TE"))[0])

    assert abs(crossing - excited - te) <= dwell


STACKS = [name for name in NONCARTESIAN if "3D" in name]


@pytest.mark.parametrize("name", STACKS)
def test_a_stack_reads_each_partition_on_its_own_kz_and_holds_it_over_the_readout(
    name,
):
    seq = getattr(sequences, name)(_system("ge"), **SMALL[name])
    fov_z = float(seq.get_definition("FOV")[2])
    n_z = int(seq.get_definition("Matrix")[2])
    k, _, _, _, t = seq.calculate_kspace()
    kz, t = np.asarray(k)[2], np.asarray(t)
    readouts = np.split(kz, np.flatnonzero(np.diff(t) > 1.5 * np.min(np.diff(t))) + 1)

    levels = np.array([readout[0] for readout in readouts]) * fov_z
    assert all(np.ptp(readout) * fov_z < 1e-6 for readout in readouts)
    assert np.allclose(np.unique(np.round(levels, 6)), np.arange(n_z) - n_z // 2)
