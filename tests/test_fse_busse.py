"""Prescribed-PSS schedules are the angles and startup echoes actually played."""

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences

# The schedules and their effective TE are computed by blochsim.trains.
pytest.importorskip("blochsim.trains")


def value(seq, name):
    return float(np.atleast_1d(seq.definitions[name])[0])


def build(**protocol):
    return sequences.fse3D_sequence(
        pp.Opts(rf_dead_time=100e-6, rf_ringdown_time=20e-6),
        n_x=32,
        n_y=16,
        n_z=8,
        etl=20,
        te=None,
        tr=0.5,
        n_dummy=1,
        flip_modulation="busse",
        **protocol,
    )


def test_played_angles_startup_acquisitions_and_centre_match_prescription():
    seq = build()
    assert seq.check_timing()[0]
    expected = pp.make_busse_schedule(26)
    time = 0.0
    flips, echoes, acquisitions, excitation = [], [], [], None
    last_rf = -1
    for i in range(1, len(seq.block_events) + 1):
        block = seq.get_block(i)
        if block.rf is not None:
            rf = block.rf
            if rf.use == "excitation":
                flips.append([])
                acquisitions.append([])
                excitation = time + rf.delay + rf.center
                last_rf = -1
            else:
                last_rf += 1
                # RF integral rather than metadata measures the played flip.
                flips[-1].append(abs(np.trapezoid(rf.signal, rf.t) * 2 * np.pi))
        if block.adc is not None:
            acquisitions[-1].append(last_rf)
            centre = value(seq, "kSpaceCenterSample")
            echoes.append(
                time + block.adc.delay + centre * block.adc.dwell - excitation
            )
        time += block.block_duration
    np.testing.assert_allclose(flips, np.tile(expected, (len(flips), 1)), atol=1e-10)
    assert acquisitions[0] == []  # Dummy train.
    assert all(train == list(range(6, 26)) for train in acquisitions[1:])
    assert len(flips) == int(value(seq, "NumShots")) + 1
    assert value(seq, "StartupEchoes") == 6
    assert value(seq, "BusseCentreEcho") == 9
    echo = value(seq, "FirstEchoSpacing") + np.arange(26) * value(seq, "EchoSpacing")
    np.testing.assert_allclose(
        np.asarray(echoes).reshape(-1, 20)[0], echo[6:], atol=1e-9
    )
    assert value(seq, "TE") == pytest.approx(echo[15])
    np.testing.assert_allclose(
        seq.definitions["RefocusingFlipAngles"], np.rad2deg(expected)
    )


def test_the_busse_fit_keeps_the_family_and_effective_te_and_lowers_energy_plus_psf_width(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    simulators = pytest.importorskip("blochsim.simulators")
    from pypulseqpp._busse_opt import _optimize_controls as optimize_controls
    from pypulseqpp._busse_opt import psf_weights

    module = sequences.fse3D_sequence
    acquired = 40
    centre = 6 + (acquired - 1) // 2
    cal, img = pp.make_cartesian_plane_sampling(
        (32, 16), elliptical=True, train_length=acquired
    )
    sampled = sorted({*cal, *img})
    coordinates = (np.asarray(sampled) - [16, 8]) / [32, 16]
    order = pp.make_pclo_order(coordinates, acquired, center_echo=centre - 6, pad=True)
    echo_map = np.full((32, 16), -1, dtype=np.int32)
    for train in order:
        for echo, index in enumerate(train):
            if index is not None:
                echo_map[sampled[index]] = echo
    from pypulseqpp._busse_opt import _ForwardSignal

    seen = []
    simulate = simulators.FSESimulator.simulate
    magnitudes = _ForwardSignal.__call__
    slopes = _ForwardSignal.slopes

    def timed(self, **protocol):
        layout = self.layout(flip=torch.full((4,), 120.0), ESP=3.416)
        # Event times are seconds even though the simulator's ESP is ms.
        np.testing.assert_allclose(
            [layout[1][0], layout[2][0], layout[4][0]],
            [0.004162 / 2, 0.004162, 0.004162 + 0.003416],
        )
        return simulate(self, **protocol)

    def record(self, flips):
        result = magnitudes(self, flips)
        seen.append((np.rad2deg(flips), result))
        return result

    def record_slopes(self, flips, directions):
        result = slopes(self, flips, directions)
        seen.append((np.rad2deg(flips), result[0]))
        return result

    monkeypatch.setattr(simulators.FSESimulator, "simulate", timed)
    monkeypatch.setattr(_ForwardSignal, "__call__", record)
    monkeypatch.setattr(_ForwardSignal, "slopes", record_slopes)
    angles = optimize_controls(
        acquired + 6,
        minimum_flip_angle=np.deg2rad(25),
        centre_flip_angle=np.deg2rad(70),
        maximum_flip_angle=np.deg2rad(120),
        centre_echo=centre,
        startup_echoes=6,
        initial_decay=1.3,
        esp=0.003416,
        first_echo_time=0.004162,
        tr=3.431,
        echo_map=echo_map,
        t1_ms=module.DESIGN_T1_MS,
        t2_ms=module.DESIGN_T2_MS,
        b1_scales=module.DESIGN_B1_SCALES,
        contrast_pair=module.DESIGN_CONTRAST,
    )
    reference = pp.make_busse_schedule(acquired + 6, centre_echo=centre)
    low, middle, high = np.rad2deg(angles[[np.argmin(angles), centre, 0]])
    assert 5 - 1e-6 <= low <= 45 + 1e-6 and 50 - 1e-6 <= middle <= 90 + 1e-6
    assert 100 - 1e-6 <= high <= 120 + 1e-6
    np.testing.assert_allclose(
        angles,
        pp.make_busse_schedule(
            acquired + 6,
            minimum_flip_angle=np.deg2rad(low),
            centre_flip_angle=np.deg2rad(middle),
            maximum_flip_angle=np.deg2rad(high),
            centre_echo=centre,
        ),
        atol=1e-6,
    )
    assert sum(angles**2) <= sum(reference**2) * (1 + 1e-6)
    effective = pp.calc_fse_effective_te(
        np.stack([reference, angles])[:, : centre + 1],
        0.003416,
        first_echo_time=0.004162,
    )[:, -1]
    assert effective[1] == pytest.approx(effective[0], abs=1.01e-4)
    baseline = seen[0][1].reshape(3, 3, acquired + 6)
    final = seen[-1][1].reshape(3, 3, acquired + 6)
    np.testing.assert_allclose(np.rad2deg(angles), seen[-1][0])
    contrast = (final[:, 2, centre] - final[:, 0, centre]) / (
        baseline[:, 2, centre] - baseline[:, 0, centre]
    )
    assert contrast.min() >= 0.955 - 1e-4
    energy, moment = psf_weights(echo_map, acquired)

    def radius(signal):
        data = signal.reshape(-1, acquired + 6)[:, 6:]
        return np.sqrt(
            np.einsum("bi,ij,bj->b", data, moment, data)
            / np.einsum("bi,ij,bj->b", data, energy, data)
        ).mean()

    # The objective, RF energy plus PSF radius each relative to the
    # prescription, is no larger than at the prescription.
    assert sum(angles**2) / sum(reference**2) + radius(final) / radius(
        baseline
    ) <= 2 * (1 + 1e-4)


def test_busse_schedule_slopes_are_the_derivative_of_the_schedule():
    from pypulseqpp._busse import _schedule_slopes

    angles, slopes = _schedule_slopes(46, 25.0, 70.0, 120.0, 25, 1.3)
    np.testing.assert_allclose(
        angles, pp.make_busse_schedule(46, centre_echo=25), atol=1e-12
    )
    step = 1e-6
    for column, name in enumerate(
        ("minimum_flip_angle", "centre_flip_angle", "maximum_flip_angle")
    ):
        prescription = {
            "minimum_flip_angle": np.deg2rad(25.0),
            "centre_flip_angle": np.deg2rad(70.0),
            "maximum_flip_angle": np.deg2rad(120.0),
        }
        moved = []
        for sign in (1, -1):
            changed = dict(prescription)
            changed[name] += sign * step
            moved.append(pp.make_busse_schedule(46, centre_echo=25, **changed))
        np.testing.assert_allclose(
            slopes[:, column], (moved[0] - moved[1]) / (2 * step), atol=1e-6
        )


def test_psf_radius_slopes_are_its_derivative():
    from pypulseqpp._busse_opt import _psf_radius

    rng = np.random.default_rng(5)
    forms = rng.standard_normal((2, 12, 12))
    energy, moment = (form @ form.T for form in forms)
    signal = rng.random((4, 12))
    directions = rng.standard_normal((2, 4, 12))
    _, slopes = _psf_radius(signal, directions, energy, moment)
    step = 1e-7
    for k in range(2):
        moved = [
            _psf_radius(
                signal + sign * step * directions[k], directions, energy, moment
            )[0]
            for sign in (1, -1)
        ]
        np.testing.assert_allclose(
            slopes[k], (moved[0] - moved[1]) / (2 * step), rtol=1e-6
        )


def test_ensemble_echo_slopes_are_the_derivative_of_the_simulated_echoes():
    pytest.importorskip("blochsim.simulators")
    from blochsim.sequence import execution_device

    from pypulseqpp._busse_opt import _ForwardSignal

    module = sequences.fse3D_sequence
    flips = pp.make_busse_schedule(46, centre_echo=25)
    rng = np.random.default_rng(6)
    directions = 0.05 * rng.standard_normal((2, 46))
    with execution_device("cpu"):
        forward = _ForwardSignal(
            46,
            esp=0.003416,
            first_echo_time=0.004162,
            tr=1.5,
            t1_ms=module.DESIGN_T1_MS,
            t2_ms=module.DESIGN_T2_MS,
            b1_scales=module.DESIGN_B1_SCALES,
        )
        signal, slopes = forward.slopes(flips, directions)
        np.testing.assert_allclose(signal, forward(flips), rtol=1e-6)
        # The simulator runs in single precision, so the difference is taken
        # over a step its round-off does not swamp.
        step = 1e-2
        for k in range(2):
            moved = [forward(flips + sign * step * directions[k]) for sign in (1, -1)]
            np.testing.assert_allclose(
                slopes[k], (moved[0] - moved[1]) / (2 * step), atol=2e-4
            )


def _transition_deal(golden):
    deal = sequences.fse3D_sequence.deal_trains
    lengths, _, place = sequences.fse3D_sequence.shot_parameters(96, 8, 12, 0.5, 0.4)
    y, z = np.meshgrid(np.arange(-8, 8), np.arange(-8, 8), indexing="ij")
    coords = np.column_stack((y.ravel(), z.ravel())).astype(float)
    coords = coords[np.argsort(np.hypot(*coords.T), kind="stable")][: sum(lengths)]
    trains = deal(coords, list(lengths), place, 3, max(lengths), golden=golden)
    return coords, place, trains
