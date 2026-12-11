import inspect

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import sequences

SYSTEM = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def _designed(function, **arguments):
    taken = inspect.signature(function).parameters
    arguments = {name: value for name, value in arguments.items() if name in taken}
    with sequences.record_modules() as modules:
        designed = function(SYSTEM, **arguments)
    return designed[-1] if isinstance(designed, list) else designed, modules


def _sequence_grad_energy(sequence):
    """Integral of G^2 per axis over the sequence's piecewise-linear gradient corners."""
    energies = []
    for corners in sequence.waveforms():
        if corners.size == 0:
            energies.append(0.0)
            continue
        t, g = corners
        a, b = g[:-1], g[1:]
        energies.append(float(np.sum(np.diff(t) * (a * a + a * b + b * b)) / 3))
    return np.array(energies)


def test_recorded_modules_are_those_the_design_constructed_inner_first():
    with sequences.record_modules() as modules:
        navigator = sequences.SpiralNavigator(SYSTEM)
    assert modules[-1] is navigator
    assert {"SpatialSelectiveExcitation", "SpiralReadout2D"} <= {
        module.role for module in modules[:-1]
    }


def test_nested_recording_collects_inner_modules_in_the_outer_list_too():
    with sequences.record_modules() as outer, sequences.record_modules() as inner:
        sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3)
    assert [module.role for module in inner] == ["SpatialSelectiveExcitation"]
    assert outer == inner


def test_modules_are_not_recorded_outside_a_recording():
    sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3)
    with sequences.record_modules() as modules:
        pass
    assert modules == []


@pytest.mark.parametrize(
    "name",
    ["gre2D_sequence", "se2D_sequence", "epi2D_sequence", "gre_spiral2D_sequence"],
)
def test_every_event_of_a_module_built_sequence_is_attributed_to_a_role(name):
    sequence, modules = _designed(
        getattr(sequences, name), n_x=32, n_y=8, n_slices=1, n_dummy=0
    )
    costs = pp.module_costs(sequence, modules)
    assert None not in costs
    assert set(costs) <= {module.role for module in modules}


def test_the_roles_gradient_energies_sum_to_the_sequences_per_axis():
    sequence, modules = _designed(
        sequences.gre2D_sequence, n_x=32, n_y=8, n_slices=1, n_dummy=0
    )
    costs = pp.module_costs(sequence, modules)
    summed = np.sum([cost.grad_energy for cost in costs.values()], axis=0)
    np.testing.assert_allclose(summed, _sequence_grad_energy(sequence), rtol=1e-6)


def test_arbitrary_gradients_under_block_rotation_keep_the_sequences_total():
    sequence, modules = _designed(
        sequences.gre_spiral2D_sequence, n_slices=1, n_dummy=0
    )
    costs = pp.module_costs(sequence, modules)
    summed = sum(sum(cost.grad_energy) for cost in costs.values())
    assert summed == pytest.approx(_sequence_grad_energy(sequence).sum(), rel=1e-6)


def test_the_roles_rf_energies_sum_to_the_sequences():
    sequence, modules = _designed(
        sequences.se2D_sequence, n_x=32, n_y=8, n_slices=1, n_dummy=0
    )
    costs = pp.module_costs(sequence, modules)
    *_, total_energy = sequence.calc_rf_power()
    summed = sum(cost.rf_energy for cost in costs.values())
    assert summed == pytest.approx(total_energy, rel=1e-6)


def test_rescaled_phase_encoding_stays_with_the_readout():
    sequence, modules = _designed(
        sequences.gre2D_sequence, n_x=32, n_y=8, n_slices=1, n_dummy=0
    )
    costs = pp.module_costs(sequence, modules)
    assert costs["LineReadout2D"].grad_energy[1] > 0
    assert costs["SpatialSelectiveExcitation"].grad_energy[1] == 0
    assert costs["SpatialSelectiveExcitation"].rf_energy > 0
    assert costs["LineReadout2D"].rf_energy == 0


def test_an_event_no_module_made_is_costed_under_none():
    excitation = sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3)
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(excitation.rf, excitation.gz)
    sequence.add_block(pp.make_trapezoid("x", area=1000, system=SYSTEM))
    costs = pp.module_costs(sequence, [excitation])
    assert costs[None].grad_energy[0] > 0
    assert costs[None].rf_energy == 0


def test_an_event_two_roles_make_alike_is_shared_equally():
    first = sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3)
    second = sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3, role="second")
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(first.rf, first.gz)
    costs = pp.module_costs(sequence, [first, second])
    assert costs["SpatialSelectiveExcitation"].rf_energy == pytest.approx(
        costs["second"].rf_energy
    )
    *_, total_energy = sequence.calc_rf_power()
    assert 2 * costs["second"].rf_energy == pytest.approx(total_energy, rel=1e-6)


def test_a_trapezoid_is_costed_in_closed_form():
    g = pp.make_trapezoid(
        "z", amplitude=2e5, rise_time=1e-4, flat_time=1e-3, system=SYSTEM
    )
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(g)
    cost = pp.module_costs(sequence, [])[None]
    assert cost.grad_energy[2] == pytest.approx(4e10 * (1e-4 / 3 + 1e-3 + 1e-4 / 3))
    assert cost.grad_peak == pytest.approx(2e5)
    assert cost.grad_time == pytest.approx(1.2e-3)


def test_a_block_range_costs_only_its_blocks():
    excitation = sequences.SpatialSelectiveExcitation(SYSTEM, 10, 5e-3)
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(excitation.rf, excitation.gz)
    sequence.add_block(pp.make_trapezoid("x", area=1000, system=SYSTEM))
    first = pp.module_costs(sequence, [excitation], block_range=(1, 1))
    second = pp.module_costs(sequence, [excitation], block_range=(2, 2))
    assert set(first) == {"SpatialSelectiveExcitation"}
    assert set(second) == {None}


def test_a_readout_given_the_excitation_does_not_take_its_rf_over():
    sequence, modules = _designed(sequences.epi2D_sequence, n_slices=1, n_dummy=0)
    costs = pp.module_costs(sequence, modules)
    excited = [role for role, cost in costs.items() if cost.rf_energy > 0]
    assert "EpiReadout2D" not in excited
    assert "SpatialSelectiveExcitation" in excited
