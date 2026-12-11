"""traj_to_grad under a nerve model and forbidden bands: local slew and amplitude limits along the path."""

import copy

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import safety

MODEL = safety.ChronaxieModel(chronaxie=360e-6, rheobase=20.0, alpha=0.333)


@pytest.fixture
def system():
    return pp.Opts(max_grad=50, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s")


def _spiral(kmax=500.0, turns=14, n=4000):
    theta = np.linspace(0, 2 * np.pi * turns, n)
    radius = kmax * theta / theta[-1]
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)])


def _with(system, **fields):
    shaped = copy.copy(system)
    for name, value in fields.items():
        setattr(shaped, name, value)
    return shaped


def _nerve_peak(g, system):
    seq = pp.Sequence(system)
    seq.add_block(
        *[
            pp.make_arbitrary_grad(axis, g[i], system=system, first=0.0, last=0.0)
            for i, axis in enumerate("xy")
        ]
    )
    _, found = safety.check_pns(seq, MODEL, system=system)
    return found.peak.value


def _rotation_frequency(g, dt):
    planar = np.vstack([g, np.zeros_like(g[:1])])
    turning = np.gradient(planar, dt, axis=1)
    cross = np.linalg.norm(np.cross(planar.T, turning.T), axis=1)
    power = np.sum(planar**2, axis=0)
    return np.divide(
        cross, 2 * np.pi * power, out=np.zeros_like(cross), where=power > 0
    )


def test_a_path_under_no_nerve_model_or_band_is_the_plain_solve(system):
    plain, _ = pp.traj_to_grad(_spiral(), system=system)
    unshaped, _ = pp.traj_to_grad(_spiral(), system=_with(system, forbidden_bands=()))
    np.testing.assert_array_equal(plain, unshaped)


def test_a_spiral_under_a_nerve_model_stays_within_its_target_and_beats_a_global_derate(
    system,
):
    plain, _ = pp.traj_to_grad(_spiral(), system=system)
    shaped, _ = pp.traj_to_grad(
        _spiral(), system=_with(system, pns_model=MODEL, pns_limit=1.0)
    )
    target = pp.MAX_PNS_DERATE

    assert _nerve_peak(plain, system) > 1.2 * target
    assert _nerve_peak(shaped, system) <= 1.02 * target
    derated = _with(system, max_slew=system.max_slew)
    while True:
        derated.max_slew *= 0.97
        globally, _ = pp.traj_to_grad(_spiral(), system=derated)
        if _nerve_peak(globally, system) <= 1.02 * target:
            break
    assert shaped.shape[1] < 0.95 * globally.shape[1]


def test_a_spiral_drops_below_a_forbidden_band_its_rotation_frequency_would_sweep(
    system,
):
    band = safety.ForbiddenBand(None, 900.0, 1100.0, 0.0)
    plain, _ = pp.traj_to_grad(_spiral(), system=system)
    shaped, _ = pp.traj_to_grad(
        _spiral(), system=_with(system, forbidden_bands=(band,))
    )
    dt = system.grad_raster_time

    def in_band(g):
        f = _rotation_frequency(g, dt)
        return int(np.count_nonzero((f > band.f_min) & (f < band.f_max)))

    assert in_band(plain) > 50
    assert in_band(shaped) <= 5
    k_plain = np.cumsum(plain, axis=1)[:, -1] * dt
    k_shaped = np.cumsum(shaped, axis=1)[:, -1] * dt
    np.testing.assert_allclose(k_shaped, k_plain, atol=2.0)


def test_a_band_below_its_tolerance_leaves_the_path_alone(system):
    quiet = safety.ForbiddenBand(None, 900.0, 1100.0, 60.0)
    plain, _ = pp.traj_to_grad(_spiral(), system=system)
    shaped, _ = pp.traj_to_grad(
        _spiral(), system=_with(system, forbidden_bands=(quiet,))
    )
    assert shaped.shape == plain.shape
    np.testing.assert_allclose(shaped, plain, atol=1e-3 * np.abs(plain).max())


def test_a_spiral_readout_and_its_rewinder_stay_under_the_nerve_target(system):
    import pypulseqpp.sequences as design

    shaped = _with(system, pns_model=MODEL, pns_limit=1.0)
    excitation = design.SpatialSelectiveExcitation(shaped, 15.0, 5e-3)
    readout = design.SpiralReadout2D(
        shaped, excitation.rf, excitation.gz, fov=0.22, matrix=220, design_interleaves=8
    )
    _, found = safety.check_pns(readout.seq, MODEL, system=system)
    assert found.peak.value <= 1.02 * pp.MAX_PNS_DERATE
