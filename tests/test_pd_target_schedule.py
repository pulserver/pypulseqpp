"""Target-signal PD trains: inverse EPG of an explicit signal, bounded."""

import json
from pathlib import Path

import numpy as np
import pytest

import pypulseqpp as pp

pytest.importorskip("blochsim.trains")

ESP, FIRST = 3.416e-3, 4.162e-3
FIGURE = json.loads(
    (Path(__file__).parent / "fixtures" / "buonincontri_figure1.json").read_text()
)["angles_deg"]


def design(length, maximum_deg=pp.PD_MAXIMUM_ANGLE_DEG, controls=pp.PD_CENTRE):
    names = (
        "first_flip_angle",
        "plateau_signal",
        "plateau_slope",
        "plateau_fraction",
        "tail_signal",
        "tail_exponent",
        "initial_signal",
        "initial_decay",
    )
    values = dict(zip(names, controls, strict=True))
    values["first_flip_angle"] = np.deg2rad(values["first_flip_angle"])
    return pp.make_pd_target_schedule(
        length,
        ESP,
        first_echo_time=FIRST,
        maximum_flip_angle=np.deg2rad(maximum_deg),
        **values,
    )


@pytest.mark.parametrize(
    ("name", "controls", "bound"),
    [("centre", pp.PD_CENTRE, 1.5), ("periphery", pp.PD_PERIPHERY, 3.0)],
)
def test_the_fitted_targets_reproduce_the_published_trains(name, controls, bound):
    published = FIGURE[name]
    angles = np.rad2deg(design(len(published), controls=controls))
    assert np.sqrt(np.mean((angles - published) ** 2)) < bound


def test_no_pulse_passes_the_maximum_angle():
    for length in (21, 40, 90, 160):
        for controls in (pp.PD_CENTRE, pp.PD_PERIPHERY):
            angles = design(length, 140.0, controls)
            assert np.rad2deg(angles).max() <= 140.0 + 1e-9


def test_the_first_angle_is_the_prescribed_one():
    assert np.isclose(np.rad2deg(design(40)[0]), pp.PD_CENTRE[0])


@pytest.mark.parametrize(
    "change",
    [
        {"length": 1},
        {"length": 2.5},
        {"first_flip_angle": np.deg2rad(160.0)},
        {"maximum_flip_angle": np.pi},
        {"plateau_signal": 0.0},
        {"plateau_fraction": 1.0},
        {"tail_signal": -0.1},
        {"tail_exponent": 0.0},
        {"initial_signal": 1.5},
        {"initial_decay": 0.0},
        {"reference_t2": 0.0},
    ],
)
def test_a_parameter_out_of_range_is_refused(change):
    arguments = {"length": 40, "echo_spacing": ESP} | change
    with pytest.raises(ValueError):
        pp.make_pd_target_schedule(**arguments)
