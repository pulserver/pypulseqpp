"""Shipped sequences design their events before the acquisition loop, so playing more of the scan designs nothing more."""

import collections
import inspect
import sys

import pytest

import pypulseqpp as pp
from pypulseqpp import sequences

#: Factories that only time, label, rotate, order or schedule; a loop may call them.
PLAYOUT = {
    "make_delay",
    "make_soft_delay",
    "make_label",
    "make_rotation",
    "make_trigger",
    "make_digital_output_pulse",
}
#: The factories that design an RF pulse, a gradient or an ADC event.
DESIGN = {
    name
    for name in dir(pp)
    if name.startswith("make_")
    and name not in PLAYOUT
    and not name.endswith(("_order", "_schedule", "_sampling", "_packets", "_trains"))
    and name not in {"make_epi_shot_offsets", "make_rf_shim"}
}

SHIPPED = sorted(name for name in dir(sequences) if name.endswith("_sequence"))

SYSTEM = pp.Opts(
    max_grad=40,
    grad_unit="mT/m",
    max_slew=150,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    adc_raster_time=2e-6,
    grad_raster_time=4e-6,
    block_duration_raster=4e-6,
)
#: A small prescription; each repetition axis a sequence takes is doubled in turn.
SMALL = {
    "n_x": 32,
    "n_y": 32,
    "n": 32,
    "n_z": 8,
    "n_slices": 2,
    "n_dummy": 2,
    "n_frames": 2,
}
REPEATED = ("n_slices", "n_dummy", "n_frames", "n_z", "n_y", "n")


def designs(function, **protocol) -> collections.Counter:
    """Count the design-factory calls and module constructions ``function(**protocol)`` makes.

    Only the outermost are counted: the events a module or a factory designs
    on its way to its own are part of that one design.
    """
    count = collections.Counter()
    designing = []

    def profile(frame, event, _):
        if event == "return":
            if designing and designing[-1] is frame:
                designing.pop()
            return
        if event != "call":
            return
        code = frame.f_code
        name = None
        if code.co_name in DESIGN and "pypulseq" in code.co_filename:
            name = code.co_name
        elif code.co_name == "__init__":
            module = frame.f_locals.get("self")
            if isinstance(module, sequences.SequenceModule):
                name = type(module).__name__
        if name is not None:
            if not designing:
                count[name] += 1
            designing.append(frame)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        function(SYSTEM, **protocol)
    finally:
        sys.setprofile(previous)
    return count


def _cases():
    for name in SHIPPED:
        function = getattr(sequences, name)
        parameters = inspect.signature(getattr(function, "main", function)).parameters
        for axis in REPEATED:
            if axis in parameters:
                yield pytest.param(name, axis, id=f"{name}-{axis}")


@pytest.mark.parametrize(("name", "axis"), list(_cases()))
def test_doubling_a_repetition_axis_designs_no_further_event(name, axis):
    function = getattr(sequences, name)
    parameters = inspect.signature(getattr(function, "main", function)).parameters
    small = {key: value for key, value in SMALL.items() if key in parameters}
    once = designs(function, **small)
    doubled = designs(function, **{**small, axis: 2 * small[axis]})
    assert doubled == once
