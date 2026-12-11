"""Ceilings per sequence-module role, and the limits each module is designed under."""

from __future__ import annotations

import numpy as np
import pytest
from pypulseq.convert import convert

import pypulseqpp as pp
from pypulseqpp import sequences


@pytest.fixture
def system():
    return pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def _mtm(opts, hz_per_m):
    return convert(
        from_value=hz_per_m, from_unit="Hz/m", to_unit="mT/m", gamma=opts.gamma
    )


def _peak_mtm(opts, *gradients):
    return max(_mtm(opts, np.max(np.abs(g.amplitude))) for g in gradients)


def _excitation(system, **kwargs):
    return sequences.SpatialSelectiveExcitation(system, 90.0, 5e-3, **kwargs)


def test_a_role_without_ceilings_is_designed_under_the_system_itself(system):
    capped = pp.with_module_caps(system, {"LineReadout2D": {"max_grad": 10}})
    assert pp.module_system(capped, "SpatialSelectiveExcitation") is capped
    assert pp.module_system(system, "LineReadout2D") is system


def test_a_module_is_designed_under_the_ceiling_of_its_class_name(system):
    plain = _excitation(system)
    capped = _excitation(
        pp.with_module_caps(system, {"SpatialSelectiveExcitation": {"max_grad": 10}})
    )
    assert plain.role == capped.role == "SpatialSelectiveExcitation"
    assert _peak_mtm(system, plain.gz, plain.gz_reph) > 10
    assert _peak_mtm(system, capped.gz, capped.gz_reph) <= 10 + 1e-9


def test_a_module_given_a_role_leaves_the_ceiling_of_its_class(system):
    caps = pp.with_module_caps(system, {"SpatialSelectiveExcitation": {"max_grad": 10}})
    refocusing = _excitation(caps, role="refocusing")
    assert refocusing.role == "refocusing"
    assert _peak_mtm(system, refocusing.gz, refocusing.gz_reph) > 10


def test_a_system_passed_by_keyword_is_capped_as_a_positional_one(system):
    caps = pp.with_module_caps(system, {"SpatialSelectiveExcitation": {"max_grad": 10}})
    by_keyword = sequences.SpatialSelectiveExcitation(
        system=caps, flip_angle_deg=90.0, thickness_m=5e-3
    )
    assert _peak_mtm(system, by_keyword.gz, by_keyword.gz_reph) <= 10 + 1e-9


def test_a_peak_b1_ceiling_lengthens_only_the_pulse_of_its_role(system):
    b1_system = pp.cap_system(system, max_b1=20.0)
    caps = pp.with_module_caps(b1_system, {"saturation": {"max_b1": 2.0}})
    plain = _excitation(caps)
    stretched = _excitation(caps, role="saturation")
    assert pp.calc_duration(stretched.rf) > pp.calc_duration(plain.rf)


def test_adding_ceilings_keeps_the_other_roles_and_leaves_the_source_alone(system):
    first = pp.with_module_caps(system, {"a": {"max_grad": 30}, "b": {"max_grad": 20}})
    second = pp.with_module_caps(first, {"a": {"max_slew": 100}})
    assert second.module_caps == {"a": {"max_slew": 100}, "b": {"max_grad": 20}}
    assert first.module_caps == {"a": {"max_grad": 30}, "b": {"max_grad": 20}}
    assert not getattr(system, "module_caps", None)


def test_a_module_ceiling_never_raises_a_derated_limit(system):
    derated = pp.apply_system_derates(system)
    caps = pp.with_module_caps(derated, {"r": {"max_grad": 80}})
    assert pp.module_system(caps, "r").max_grad == derated.max_grad


def test_a_ceiling_naming_an_unknown_limit_is_refused(system):
    with pytest.raises(ValueError, match="cap_system does not take"):
        pp.with_module_caps(system, {"r": {"max_gradient": 10}})
