"""PyPulseq namespace compatibility and compiled-event interoperability."""

import importlib
import inspect
import math
import re

import numpy as np
import pypulseq as upstream
import pytest

import pypulseqpp as pp
from pypulseqpp import _events, _ext


def test_every_factory_hands_back_a_compiled_event():
    made = [
        pp.make_trapezoid("x", area=1000, duration=1e-3),
        pp.make_adc(num_samples=64, duration=1e-3),
        pp.make_delay(1e-3),
        pp.make_block_pulse(math.pi / 2, duration=1e-3, use="excitation"),
        pp.make_trigger("physio1", duration=1e-3),
    ]

    assert all(isinstance(event, _ext.Event) for event in made)


def test_a_factory_that_returns_several_converts_each_of_them():
    pulse, select, rephase = pp.make_sinc_pulse(
        flip_angle=math.pi / 8, duration=1e-3, slice_thickness=3e-3, return_gz=True
    )

    assert isinstance(pulse, _ext.RfEvent)
    assert isinstance(select, _ext.Event)
    assert isinstance(rephase, _ext.Event)


@pytest.mark.parametrize(
    "call",
    [
        lambda pp, gx: pp.calc_duration(gx),
        lambda pp, gx: pp.split_gradient_at(gx, 5e-4),
        lambda pp, gx: pp.split_gradient(gx),
        lambda pp, gx: pp.add_gradients(
            [gx, pp.make_trapezoid("x", area=-500, duration=1e-3, delay=2e-3)]
        ),
        lambda pp, gx: pp.align(right=[gx]),
        lambda pp, gx: pp.rotate(gx, angle=math.pi / 4, axis="z"),
        lambda pp, gx: pp.scale_grad(gx, 0.5),
    ],
    ids=[
        "calc_duration",
        "split_gradient_at",
        "split_gradient",
        "add_gradients",
        "align",
        "rotate",
        "scale_grad",
    ],
)
def test_upstreams_own_helpers_take_a_compiled_event(call):
    """They check isinstance and deepcopy, and an event satisfies neither.

    The decorator hands them a namespace on the way in, which is what makes
    the whole upstream namespace usable without forking any of it.
    """
    call(pp, pp.make_trapezoid("x", area=1000, duration=1e-3))


def test_a_helper_gives_back_what_the_rest_of_the_package_wants():
    gx = pp.make_trapezoid("x", area=1000, duration=1e-3)

    halves = pp.split_gradient_at(gx, 5e-4)

    assert all(isinstance(part, _ext.Event) for part in halves)


def test_scaling_a_gradient_stays_in_the_compiled_form():
    gx = pp.make_trapezoid("x", area=1000, duration=1e-3)

    scaled = pp.scale_grad(gx, 0.5)

    assert isinstance(scaled, _ext.TrapEvent)
    assert scaled.amplitude == pytest.approx(gx.amplitude * 0.5)


def _gradients(system):
    """One of each gradient form, each within `system` at scale one."""
    peak = system.max_grad
    return {
        "trapezoid": pp.make_trapezoid("x", area=100, system=system),
        "arbitrary": pp.make_arbitrary_grad(
            "x", 0.1 * peak * np.sin(20 * np.pi * np.linspace(0, 1, 200)), system=system
        ),
        "extended": pp.make_extended_trapezoid(
            "x",
            times=[0, 1e-4, 3e-4, 4e-4],
            amplitudes=[0, 0.3 * peak, 0.3 * peak, 0],
            system=system,
        ),
    }


@pytest.mark.parametrize("kind", ["trapezoid", "arbitrary", "extended"])
@pytest.mark.parametrize("scale", [-0.5, 1.0, 2.0, -2.0, 5.0])
def test_scaling_against_a_system_refuses_what_upstream_refuses(kind, scale):
    """The native check, called directly: `pp.scale_grad` would fall back to
    upstream on a TypeError and hide a broken one."""
    system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    ours = _gradients(system)[kind]
    limits = (system.max_grad, system.max_slew)

    try:
        expected = upstream.scale_grad(_events.as_namespace(ours), scale, system=system)
    except ValueError as refusal:
        limit = "slew rate" if "slew" in str(refusal) else "amplitude"
        with pytest.raises(ValueError, match=f"maximum {limit} exceeded"):
            _ext._scale_grad(ours, scale, *limits)
        return

    scaled = _ext._scale_grad(ours, scale, *limits)
    assert type(scaled) is type(ours)
    assert scaled.area == pytest.approx(expected.area)


def test_scaling_against_a_system_checks_peak_and_slew_apart():
    system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    # Ramps at the slew limit, a plateau far below the peak.
    ramped = _gradients(system)["trapezoid"]

    with pytest.raises(ValueError, match="maximum slew rate exceeded"):
        pp.scale_grad(ramped, 1.5, system=system)
    with pytest.raises(ValueError, match="maximum amplitude exceeded"):
        pp.scale_grad(ramped, system.max_grad / ramped.amplitude * 1.01, system=system)


def test_scaling_a_namespace_is_upstreams_scaling():
    gx = upstream.make_trapezoid("x", area=1000, duration=1e-3)

    scaled = pp.scale_grad(gx, 0.5)

    assert scaled.area == pytest.approx(upstream.scale_grad(gx, 0.5).area)


_NOTES = re.compile(r"^[ \t]*Notes\n[ \t]*-+\n", re.MULTILINE)


def _documented():
    for name in pp.__all__:
        value = getattr(pp, name)
        if callable(value) and value.__doc__:
            yield name, value


def test_only_upstreams_own_code_is_documented_as_upstreams():
    ours = [
        name
        for name, value in _documented()
        if "This is PyPulseq's" in value.__doc__
        and inspect.unwrap(value).__module__.startswith("pypulseqpp")
    ]

    assert ours == []


def test_scale_grad_documents_the_path_it_takes():
    assert "C++" in pp.scale_grad.__doc__
    assert "This is PyPulseq's" not in pp.scale_grad.__doc__


def test_no_docstring_has_two_notes_sections():
    doubled = [
        name for name, value in _documented() if len(_NOTES.findall(value.__doc__)) > 1
    ]

    assert doubled == []


@pytest.mark.parametrize(
    "call",
    [
        lambda pp, gx, gy: pp.calc_duration(gx, gy),
        lambda pp, gx, gy: pp.add_gradients([gx, gy]).area,
        lambda pp, gx, gy: pp.split_gradient(gx)[0].area,
        lambda pp, gx, gy: pp.split_gradient_at(gx, 5e-4)[1].area,
        lambda pp, gx, gy: pp.rotate(gx, angle=math.pi / 3, axis="z")[0].area,
        lambda pp, gx, gy: pp.align(right=[gx], left=[gy])[0].delay,
    ],
    ids=[
        "calc_duration",
        "add_gradients",
        "split_gradient",
        "split_gradient_at",
        "rotate",
        "align",
    ],
)
def test_a_helper_answers_what_upstream_answers(call):
    system = upstream.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s"
    )

    def pair(module):
        return (
            module.make_trapezoid("x", area=1000, duration=1e-3, system=system),
            module.make_trapezoid(
                "x", area=-500, duration=1e-3, delay=1e-3, system=system
            ),
        )

    assert call(pp, *pair(pp)) == pytest.approx(call(upstream, *pair(upstream)))


def test_block_to_events_is_a_function_where_upstream_has_a_module():
    assert callable(pp.block_to_events)
    assert isinstance(upstream.block_to_events, type(math))


@pytest.mark.parametrize("name", ["add_ramps", "add_custom_label", "compress_shape"])
def test_a_name_that_is_not_here_says_why(name):
    with pytest.raises(AttributeError, match=name):
        getattr(pp, name)


def test_every_upstream_name_a_script_could_write_still_resolves():
    """The drop-in contract: pp.x answers wherever pypulseq.x did."""
    withheld = {"compress_shape", "convert", "decompress_shape"}

    unresolved = {
        name
        for name in dir(upstream)
        if not name.startswith("_") and not hasattr(pp, name)
    }

    assert unresolved == withheld


@pytest.mark.parametrize(
    "name",
    ["np", "math", "importlib", "utils", "opts", "eps", "round_half_up"],
    ids=str,
)
def test_what_upstream_imported_is_reachable_but_not_vocabulary(name):
    """Reachable and advertised are different promises.

    Upstream's __init__ leaves its own imports in its namespace, and a
    rounding fix and a raster tolerance beside them. None of them describes a
    sequence, so none is in __all__ -- and all of them still answer.
    """
    assert hasattr(pp, name)
    assert name not in pp.__all__


def test_an_upstream_module_name_rebound_to_a_function_is_advertised():
    """Upstream names it as a module; here it is the function a script calls."""
    assert callable(pp.block_to_events)
    assert "block_to_events" in pp.__all__


@pytest.mark.parametrize("name", ["check_timing", "print_error_report"], ids=str)
def test_the_timing_report_is_reachable_but_read_through_sequence(name):
    """Sequence.check_timing and Sequence.test_report are the calls a script makes."""
    assert callable(getattr(pp, name))
    assert name not in pp.__all__


def test_calc_ramp_is_reachable_but_not_advertised_since_it_fails_on_real_joins():
    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    k_start = np.zeros((3, 2))
    k_end = np.array([[200.0, 201.0], [50.0, 50.0], [0.0, 0.0]])

    assert callable(pp.calc_ramp)
    assert "calc_ramp" not in pp.__all__
    with pytest.raises(ValueError):
        pp.calc_ramp(k_start, k_end, system=system)


def test_what_is_advertised_is_what_a_sequence_is_written_in():
    for name in pp.__all__:
        assert hasattr(pp, name), name
    assert {"make_trapezoid", "make_adc", "Sequence", "Opts"} <= set(pp.__all__)


@pytest.mark.parametrize(
    ("module", "name"),
    [(module, name) for module, names in pp._SAMPLING.items() for name in names],
    ids=lambda value: value,
)
def test_a_sampling_helper_is_advertised_and_is_the_one_its_module_defines(
    module, name
):
    """The shipped sequences are written against these, so they are public."""
    assert name in pp.__all__
    assert getattr(pp, name) is getattr(
        importlib.import_module(f"pypulseqpp.{module}"), name
    )


@pytest.mark.parametrize(
    "name", ["cli", "io", "plot", "safety", "sequences"], ids=lambda value: value
)
def test_a_public_subpackage_is_reached_as_an_attribute_of_the_package(name):
    """Imported on first use, so `import pypulseqpp` stays cheap."""
    assert getattr(pp, name) is importlib.import_module(f"pypulseqpp.{name}")


def test_calc_duration_agrees_with_upstream():
    theirs = upstream.make_trapezoid("x", area=1000, duration=1e-3)
    ours = pp.make_trapezoid("x", area=1000, duration=1e-3)

    assert pp.calc_duration(ours) == pytest.approx(upstream.calc_duration(theirs))


def test_a_namespace_and_a_compiled_event_convert_both_ways():
    gx = pp.make_trapezoid("x", area=1000, duration=1e-3)

    namespace = _events.as_namespace(gx)
    back = _events.convert(namespace)

    assert namespace.type == "trap"
    assert namespace.area == pytest.approx(gx.area)
    assert isinstance(back, _ext.TrapEvent)
    assert back.amplitude == gx.amplitude


# --------------------------------------------------------------------------
# What is ours rather than upstream's, and why.
# --------------------------------------------------------------------------


def test_upstream_has_no_rotation_or_shim_and_this_does():
    """Both arrived with Pulseq 1.5.1; upstream 1.5.0 predates them."""
    assert not hasattr(upstream, "make_rotation")
    assert not hasattr(upstream, "make_rf_shim")

    assert pp.make_rotation(math.pi / 4).type == "rot3D"
    assert pp.make_rf_shim([complex(1, 0), complex(0.5, 0.25)]).type == "rf_shim"


def test_a_label_upstream_refuses_is_accepted_here():
    """A label is named, not numbered, so the list need not be closed."""
    with pytest.raises(ValueError):
        upstream.make_label(label="SPARKLE", type="SET", value=1)

    event = pp.make_label("SPARKLE", "SET", 1)

    assert isinstance(event, _ext.LabelEvent)
    assert (event.label, event.value, event.type) == ("SPARKLE", 1, "labelset")


def test_a_label_still_has_to_say_what_it_does():
    with pytest.raises(ValueError, match="SET"):
        pp.make_label("LIN", "TOGGLE", 1)


# --------------------------------------------------------------------------
# The sequence.
# --------------------------------------------------------------------------


def test_the_sequence_is_ours_not_upstreams():
    assert pp.Sequence is not upstream.Sequence


def gradient_echo(lines=4):
    sequence = pp.Sequence(pp.Opts())
    pulse, select, rephase = pp.make_sinc_pulse(
        flip_angle=math.pi / 8, duration=1e-3, slice_thickness=3e-3, return_gz=True
    )
    read = pp.make_trapezoid("x", area=1000, duration=1e-3)
    encode = pp.make_trapezoid("y", area=1000, duration=1e-3)
    window = pp.make_adc(num_samples=64, duration=1e-3)
    for line in range(lines):
        sequence.add_block(pulse, select)
        sequence.add_block(read, pp.scale_grad(encode, line / lines), rephase)
        sequence.add_block(read, window, pp.make_label("LIN", "SET", line))
    return sequence


def test_a_sequence_built_through_the_facade_writes_and_reads_back(tmp_path):
    sequence = gradient_echo()
    assert len(sequence) == 12

    sequence.write(str(tmp_path / "gre.seq"))
    loaded = pp.Sequence()
    loaded.read(str(tmp_path / "gre.seq"))

    assert len(loaded) == len(sequence)
    assert loaded.duration()[0] == pytest.approx(sequence.duration()[0])


def test_the_binary_form_round_trips_through_the_facade(tmp_path):
    sequence = gradient_echo()

    sequence.write_binary(str(tmp_path / "gre.bin"))
    loaded = pp.Sequence()
    loaded.read(str(tmp_path / "gre.bin"))

    assert len(loaded) == len(sequence)


def test_a_definition_survives_a_write_and_a_read(tmp_path):
    sequence = gradient_echo()
    sequence.set_definition("Name", "gre")

    sequence.write(str(tmp_path / "gre.seq"))
    loaded = pp.Sequence()
    loaded.read(str(tmp_path / "gre.seq"))

    assert loaded.get_definition("Name") == "gre"


def test_a_block_lasts_as_long_as_the_longest_thing_in_it():
    sequence = pp.Sequence(pp.Opts())
    read = pp.make_trapezoid("x", area=1000, duration=1e-3)

    sequence.add_block(read, pp.make_delay(5e-3))

    assert sequence.duration()[0] == pytest.approx(5e-3)


def test_the_namespace_carries_what_upstream_carries():
    missing = [
        name
        for name in dir(upstream)
        if not name.startswith("_")
        and name not in {"compress_shape", "convert", "decompress_shape"}
        and not hasattr(pp, name)
    ]

    assert missing == []


def test_a_sequence_built_through_the_facade_passes_its_timing_check():
    system = upstream.Opts(
        rf_dead_time=100e-6, rf_ringdown_time=30e-6, adc_dead_time=10e-6
    )
    seq = pp.Sequence(system=system)
    seq.add_block(
        pp.make_block_pulse(math.pi / 2, duration=1e-3, system=system, use="excitation")
    )
    seq.add_block(
        pp.make_trapezoid("x", area=1000, duration=2e-3, system=system),
        pp.make_adc(num_samples=100, duration=2e-3, delay=100e-6, system=system),
    )

    is_ok, error_report = seq.check_timing()

    assert is_ok
    assert error_report == []


def test_a_pulse_that_starts_inside_the_dead_time_is_reported_by_name(capsys):
    """The report names the block, the event and what is wrong with it."""
    system = upstream.Opts(rf_dead_time=100e-6, rf_ringdown_time=30e-6)
    seq = pp.Sequence(system=system)
    pulse = pp.make_block_pulse(
        math.pi / 2, duration=1e-3, system=system, use="excitation"
    )
    pulse.delay = 0.0
    seq.add_block(pulse)

    is_ok, error_report = seq.check_timing(print_errors=True)

    assert not is_ok
    assert [e.error_type for e in error_report] == ["RF_DEAD_TIME"]
    assert error_report[0].block == 1
    assert error_report[0].event == "rf"

    printed = capsys.readouterr().out
    assert "Block 1:" in printed
    assert "rf.delay" in printed
    assert "RF dead time" in printed


def test_checking_timing_without_a_system_says_so():
    with pytest.raises(ValueError, match="needs the system"):
        pp.Sequence().check_timing()


# --------------------------------------------------------------------------
# The methods a design script reaches for besides building blocks.
# --------------------------------------------------------------------------


def test_the_duration_says_what_the_sequence_is_made_of():
    """Three values, in upstream's shape: seconds, blocks, events per column."""
    sequence = gradient_echo()

    seconds, blocks, counts = sequence.duration()

    assert seconds == pytest.approx(sum(sequence.block_durations.values()))
    assert blocks == len(sequence)
    # delay, rf, gx, gy, gz, adc, extension -- upstream's columns, so a
    # caller indexing one of them reaches the same event kind here.
    assert list(counts) == [0.0, 4.0, 8.0, 4.0, 8.0, 4.0, 4.0]


def test_the_duration_matches_upstreams_on_the_same_sequence():
    system = upstream.Opts()
    theirs = upstream.Sequence(system=system)
    ours = pp.Sequence(system)
    for build, module in ((theirs, upstream), (ours, pp)):
        build.add_block(
            module.make_trapezoid("x", area=1000, duration=1e-3, system=system)
        )
        build.add_block(module.make_delay(2e-3))

    their_seconds, their_blocks, their_counts = theirs.duration()
    our_seconds, our_blocks, our_counts = ours.duration()

    assert our_seconds == pytest.approx(their_seconds)
    assert our_blocks == their_blocks
    assert list(our_counts) == list(their_counts)


def test_the_block_table_reads_back_in_upstreams_shape():
    """A dict from block index to a row of seven ids, as a script expects."""
    system = upstream.Opts()
    theirs = upstream.Sequence(system=system)
    ours = pp.Sequence(system)
    for build, module in ((theirs, upstream), (ours, pp)):
        build.add_block(
            module.make_trapezoid("x", area=1000, duration=1e-3, system=system)
        )
        build.add_block(module.make_delay(2e-3))

    assert list(ours.block_events) == list(theirs.block_events)
    for index, row in theirs.block_events.items():
        assert list(ours.block_events[index]) == list(row)


def test_a_time_lands_in_the_block_playing_then():
    sequence = pp.Sequence(pp.Opts())
    for _ in range(4):
        sequence.add_block(pp.make_delay(1e-3))

    assert sequence.find_block_by_time(0.0) == 1
    assert sequence.find_block_by_time(1.5e-3) == 2
    assert sequence.find_block_by_time(3.5e-3) == 4
    assert sequence.find_block_by_time(10e-3) is None


def test_a_definition_that_was_never_set_reads_as_empty():
    """Upstream's contract: not a KeyError, and not None."""
    assert pp.Sequence().get_definition("Nothing") == ""


def test_definitions_can_be_taken_from_another_sequence():
    source = pp.Sequence(pp.Opts())
    source.set_definition("Name", "gre")
    source.set_definition("FOV", [0.256, 0.256, 0.005])
    target = pp.Sequence(pp.Opts())

    target.copy_definitions(source)

    assert target.get_definition("Name") == "gre"
    assert target.get_definition("FOV") == pytest.approx([0.256, 0.256, 0.005])


def test_an_extension_name_and_its_number_find_each_other():
    sequence = pp.Sequence()

    number = sequence.get_extension_type_ID("TRIGGERS")

    assert sequence.get_extension_type_string(number) == "TRIGGERS"
    assert sequence.get_extension_type_ID("TRIGGERS") == number


def test_an_extension_number_nothing_claims_is_an_error():
    with pytest.raises(ValueError, match="unknown"):
        pp.Sequence().get_extension_type_string(42)


def test_an_extension_can_be_pinned_to_a_chosen_number():
    sequence = pp.Sequence()

    sequence.set_extension_string_ID("ROTATIONS", 7)

    assert sequence.get_extension_type_ID("ROTATIONS") == 7


def test_a_repetition_named_twice_keeps_one_number():
    sequence = pp.Sequence(pp.Opts())

    assert sequence.get_or_create_trid_id("readout") == 1
    assert sequence.get_or_create_trid_id("prep") == 2
    assert sequence.get_or_create_trid_id("readout") == 1


def test_a_repetition_needs_a_name():
    with pytest.raises(ValueError, match="non-empty"):
        pp.Sequence(pp.Opts()).get_or_create_trid_id("")


def test_naming_a_repetition_adds_the_block_that_labels_it():
    sequence = pp.Sequence(pp.Opts())

    sequence.add_trid("readout")

    assert len(sequence) == 1


# -- collapsing ------------------------------------------------------------


def repeated_gradient(times=5):
    sequence = pp.Sequence(pp.Opts())
    gradient = pp.make_trapezoid("x", area=1000, duration=1e-3)
    for _ in range(times):
        sequence.add_block(gradient)
    return sequence


def test_collapsing_duplicates_leaves_the_sequence_it_was_asked_about_alone():
    sequence = repeated_gradient()

    collapsed = sequence.remove_duplicates()

    assert collapsed is not sequence
    assert collapsed._native.num_gradients() == 1
    assert sequence._native.num_gradients() == 5
    assert collapsed.duration()[0] == pytest.approx(sequence.duration()[0])


def test_collapsing_duplicates_in_place_changes_the_sequence():
    sequence = repeated_gradient()

    collapsed = sequence.remove_duplicates(in_place=True)

    assert collapsed is sequence
    assert sequence._native.num_gradients() == 1


def test_a_collapsed_copy_carries_the_definitions_and_the_blocks(tmp_path):
    sequence = repeated_gradient()
    sequence.set_definition("Name", "repeated")

    collapsed = sequence.remove_duplicates()

    assert collapsed.get_definition("Name") == "repeated"
    assert len(collapsed) == len(sequence)


# -- writing ---------------------------------------------------------------


def test_writing_hands_back_the_signature_it_wrote(tmp_path):
    sequence = gradient_echo()
    path = tmp_path / "gre.seq"

    signature = sequence.write(str(path))

    assert signature is not None
    assert f"Hash {signature}" in path.read_text()
    assert sequence.signature_value == signature
    assert sequence.signature_type == "md5"


def test_an_unsigned_file_has_no_signature_to_hand_back(tmp_path):
    sequence = gradient_echo()
    path = tmp_path / "gre.seq"

    assert sequence.write(str(path), create_signature=False) is None
    assert "[SIGNATURE]" not in path.read_text()


def test_writing_collapses_duplicates_without_touching_the_sequence(tmp_path):
    sequence = repeated_gradient()

    sequence.write(str(tmp_path / "repeated.seq"))

    assert sequence._native.num_gradients() == 5
    loaded = pp.Sequence()
    loaded.read(str(tmp_path / "repeated.seq"))
    assert loaded._native.num_gradients() == 1


def test_writing_can_be_asked_to_judge_the_timing_first(tmp_path):
    system = upstream.Opts(rf_dead_time=100e-6, rf_ringdown_time=30e-6)
    sequence = pp.Sequence(system=system)
    pulse = pp.make_block_pulse(
        math.pi / 2, duration=1e-3, system=system, use="excitation"
    )
    pulse.delay = 0.0
    sequence.add_block(pulse)

    with pytest.warns(UserWarning, match="1 timing errors"):
        sequence.write(str(tmp_path / "bad.seq"), check_timing=True)


def test_a_1_4_1_file_can_be_asked_for_through_write(tmp_path):
    sequence = gradient_echo()
    path = tmp_path / "gre141.seq"

    sequence.write(str(path), v141_compat=True)

    assert "minor 4" in path.read_text()


# -- aliases ---------------------------------------------------------------


def test_write_file_writes_the_file_unsigned(tmp_path):
    sequence = gradient_echo()
    path = tmp_path / "gre.seq"

    sequence.write_file(str(path))

    assert "[SIGNATURE]" not in path.read_text()
    assert path.read_text().startswith("# Pulseq sequence file")


def test_read_binary_reads_the_binary_form(tmp_path):
    sequence = gradient_echo()
    path = tmp_path / "gre.bin"
    sequence.write_binary(str(path))

    loaded = pp.Sequence()
    loaded.read_binary(str(path))

    assert len(loaded) == len(sequence)


def test_the_binary_form_is_signed_like_the_text_one(tmp_path):
    """An MD5 over everything above the section that carries it."""
    sequence = gradient_echo()
    path = tmp_path / "gre.bin"

    signature = sequence.write_binary(str(path))

    assert signature is not None
    assert sequence.signature_value == signature
    assert sequence.signature_type == "md5"
    assert sequence.signature_file == "bin"


def test_a_binary_file_can_be_written_unsigned(tmp_path):
    sequence = gradient_echo()

    assert (
        sequence.write_binary(str(tmp_path / "gre.bin"), create_signature=False) is None
    )
    assert sequence.signature_value is None


# -- no-ops ----------------------------------------------------------------


def test_the_caches_a_script_asks_about_are_empty_because_there_are_none():
    sequence = gradient_echo()

    assert sequence.block_cache_size == 0
    assert sequence.event_cache_size == 0
    sequence.clear_block_cache()
    sequence.clear_event_cache()
    sequence.clear_caches()

    assert len(sequence) == 12


def test_a_cache_flag_reads_back_as_it_was_set():
    sequence = pp.Sequence(pp.Opts(), use_block_cache=False)

    assert sequence.use_block_cache is False
    sequence.use_block_cache = True
    assert sequence.use_block_cache is True

    sequence.use_event_cache = False
    assert sequence.use_event_cache is False


def test_a_sequence_can_be_used_as_a_context():
    with pp.Sequence(pp.Opts()) as sequence:
        sequence.add_block(pp.make_delay(1e-3))

    assert len(sequence) == 1


def test_printing_a_sequence_says_what_is_in_it():
    printed = str(gradient_echo())

    assert printed.startswith("Sequence:")
    assert "blocks: 12" in printed


# -- registering an event on its own ---------------------------------------


def test_registering_a_pulse_hands_back_its_row_and_its_shapes():
    sequence = pp.Sequence(pp.Opts())
    pulse = pp.make_sinc_pulse(
        flip_angle=math.pi / 8, duration=1e-3, use="excitation", return_gz=False
    )

    rf_id, shape_ids = sequence.register_rf_event(pulse)

    assert rf_id == 1
    magnitude, phase, time = shape_ids
    assert magnitude and phase
    # A pulse on the RF raster carries no time shape of its own.
    assert time == 0


def test_registering_a_pulse_twice_registers_its_shapes_once():
    sequence = pp.Sequence(pp.Opts())
    pulse = pp.make_sinc_pulse(
        flip_angle=math.pi / 8, duration=1e-3, use="excitation", return_gz=False
    )

    first, first_shapes = sequence.register_rf_event(pulse)
    second, second_shapes = sequence.register_rf_event(pulse)

    assert first_shapes == second_shapes
    assert sequence._native.num_shapes() == 2
    # The row is per use, and deduplication is what collapses those.
    assert second == first + 1


def test_a_trapezoid_has_a_row_and_no_shapes():
    sequence = pp.Sequence(pp.Opts())

    stored = sequence.register_grad_event(
        pp.make_trapezoid("x", area=1000, duration=1e-3)
    )

    assert stored == 1


def test_an_arbitrary_gradient_has_a_row_and_a_waveform():
    sequence = pp.Sequence(pp.Opts())

    grad_id, shape_ids = sequence.register_grad_event(
        pp.make_arbitrary_grad("y", waveform=np.linspace(0, 1000, 20))
    )

    assert grad_id == 1
    waveform, time = shape_ids
    assert waveform
    assert time == 0


def test_an_adc_without_phase_modulation_has_no_shape():
    sequence = pp.Sequence(pp.Opts())

    adc_id, shape_id = sequence.register_adc_event(
        pp.make_adc(num_samples=64, duration=1e-3)
    )

    assert adc_id == 1
    assert shape_id == 0


@pytest.mark.parametrize(
    ("make", "register"),
    [
        (lambda: pp.make_label("LIN", "SET", 3), "register_label_event"),
        (lambda: pp.make_label("LIN", "INC", 1), "register_label_event"),
        (lambda: pp.make_trigger("physio1", duration=1e-3), "register_control_event"),
        (
            lambda: pp.make_soft_delay(numID=1, hint="TE", offset=0.0, factor=1.0),
            "register_soft_delay_event",
        ),
        (
            lambda: pp.make_rf_shim(np.array([1 + 0j, 0.5 + 0.5j])),
            "register_rf_shim_event",
        ),
    ],
)
def test_an_extension_event_is_stored_as_a_row_of_its_own(make, register):
    sequence = pp.Sequence(pp.Opts())

    assert getattr(sequence, register)(make()) == 1


def test_registering_an_event_of_the_wrong_kind_says_which_it_got():
    sequence = pp.Sequence(pp.Opts())

    with pytest.raises(ValueError, match="takes an RF pulse, not a grad event"):
        sequence.register_rf_event(pp.make_trapezoid("x", area=1000, duration=1e-3))


def test_registering_a_pulse_early_leaves_the_same_file_behind(tmp_path):
    """Pre-registration moves cost, and changes nothing about the sequence."""
    pulse = pp.make_sinc_pulse(
        flip_angle=math.pi / 8, duration=1e-3, use="excitation", return_gz=False
    )
    read = pp.make_trapezoid("x", area=1000, duration=1e-3)

    written = []
    for pre_register in (False, True):
        sequence = pp.Sequence(pp.Opts())
        if pre_register:
            sequence.register_rf_event(pulse)
        for _ in range(3):
            sequence.add_block(pulse)
            sequence.add_block(read)
        path = tmp_path / f"{pre_register}.seq"
        sequence.write(str(path))
        written.append(path.read_text())

    assert written[0] == written[1]


# -- a block read back out -------------------------------------------------


def test_a_block_reads_back_as_the_events_it_plays():
    sequence = pp.Sequence(pp.Opts())
    pulse, select, _ = pp.make_sinc_pulse(
        flip_angle=math.pi / 8,
        duration=1e-3,
        slice_thickness=3e-3,
        use="excitation",
        return_gz=True,
    )
    sequence.add_block(pulse, select)

    block = sequence.get_block(1)

    assert block.rf.type == "rf"
    assert block.rf.use == "excitation"
    assert block.gz.type == "trap"
    assert block.gx is None and block.gy is None and block.adc is None
    assert block.block_duration == pytest.approx(sequence.block_durations[1])


def test_a_block_reads_back_as_compiled_events():
    """One object that reads like a namespace and adds like a compiled event."""
    sequence = pp.Sequence(pp.Opts())
    sequence.add_block(pp.make_trapezoid("x", area=1000, duration=1e-3))

    read = sequence.get_block(1).gx

    assert isinstance(read, _ext.Event)
    assert read.area == pytest.approx(1000)


def test_a_block_put_back_registers_no_waveform_twice():
    sequence = pp.Sequence(pp.Opts())
    sequence.add_block(pp.make_arbitrary_grad("y", waveform=np.linspace(0, 1000, 20)))
    shapes = sequence._native.num_shapes()

    sequence.set_block(1, sequence.get_block(1))

    assert sequence._native.num_shapes() == shapes


def test_a_block_moves_to_another_sequence_whole():
    system = upstream.Opts()
    source = pp.Sequence(system)
    source.add_block(pp.make_trapezoid("x", area=1000, duration=1e-3, system=system))
    source.add_block(pp.make_delay(5e-3))

    target = pp.Sequence(system)
    for index in range(1, len(source) + 1):
        target.add_block(source.get_block(index))

    assert len(target) == len(source)
    assert list(target.block_durations.values()) == pytest.approx(
        list(source.block_durations.values())
    )


def test_the_raw_block_says_which_rows_it_points_at():
    sequence = pp.Sequence(pp.Opts())
    sequence.add_block(
        pp.make_trapezoid("x", area=1000, duration=1e-3),
        pp.make_adc(num_samples=64, duration=1e-3),
    )

    raw = sequence.get_raw_block_content_IDs(1)

    assert raw.rf == 0
    assert raw.gx == 1
    assert raw.gy == 0 and raw.gz == 0
    assert raw.adc == 1
    assert raw.ext.shape == (2, 0)


def test_a_trigger_reads_back_by_the_name_it_was_made_with():
    for name in ("osc0", "osc1", "ext1"):
        assert pp.make_digital_output_pulse(name, duration=1e-3).channel == name
    for name in ("physio1", "physio2"):
        assert pp.make_trigger(name, duration=1e-3).channel == name


# -- reading a file that does not say what its pulses are for --------------


def test_an_unlabelled_pulse_is_labelled_from_what_it_does(tmp_path):
    """Before 1.5.0 the format had nowhere to record it."""
    system = upstream.Opts()
    written = pp.Sequence(system)
    written.add_block(
        pp.make_block_pulse(math.pi / 6, duration=1e-3, system=system, use="excitation")
    )
    written.add_block(
        pp.make_block_pulse(math.pi, duration=1e-3, system=system, use="refocusing")
    )
    path = tmp_path / "unlabelled.seq"
    written.write_v141(str(path))

    loaded = pp.Sequence(system)
    loaded.read(str(path), detect_rf_use=True)

    assert loaded.get_block(1).rf.use == "excitation"
    assert loaded.get_block(2).rf.use == "refocusing"


def test_a_pulse_the_file_labels_is_left_alone(tmp_path):
    system = upstream.Opts()
    written = pp.Sequence(system)
    written.add_block(
        pp.make_block_pulse(math.pi, duration=1e-3, system=system, use="inversion")
    )
    path = tmp_path / "labelled.seq"
    written.write(str(path))

    loaded = pp.Sequence(system)
    with pytest.warns(UserWarning, match="nothing to do"):
        loaded.read(str(path), detect_rf_use=True)

    # A hundred and eighty degrees would be read as refocusing if it were
    # guessed at; the file says otherwise and the file wins.
    assert loaded.get_block(1).rf.use == "inversion"


def test_a_sequence_in_memory_is_labelled_as_its_file_would_be(tmp_path):
    system = upstream.Opts()
    written = pp.Sequence(system)
    written.add_block(pp.make_block_pulse(math.pi / 6, duration=1e-3, system=system))
    written.add_block(pp.make_block_pulse(math.pi, duration=1e-3, system=system))
    path = tmp_path / "unlabelled.seq"
    written.write(str(path))
    loaded = pp.Sequence(system)
    loaded.read(str(path), detect_rf_use=True)

    assert written.detect_rf_use() == 2
    assert [written.get_block(i).rf.use for i in (1, 2)] == [
        loaded.get_block(i).rf.use for i in (1, 2)
    ]


def test_installing_is_upstreams_own():
    """The only thing an installer asks of a sequence is that it writes."""
    assert pp.Sequence.install is upstream.Sequence.install


def test_a_large_binary_file_holds_the_bytes_the_serializer_returns(tmp_path):
    # Enough blocks for the block section to be encoded across threads.
    seq = pp.Sequence(pp.Opts())
    for n in range(70000):
        seq.add_block(
            pp.make_trapezoid("x", amplitude=100 * (n % 7 + 1), duration=1e-3)
        )
    signature = seq.write_binary(tmp_path / "large.bseq")
    written = (tmp_path / "large.bseq").read_bytes()
    assert written == _ext.write_binary(seq._native)
    assert _ext.binary_signature(written, check=True) == {
        "type": "md5",
        "value": signature,
        "valid": True,
    }
    assert seq.write_binary(tmp_path / "unsigned.bseq", create_signature=False) is None
    assert (
        _ext.binary_signature((tmp_path / "unsigned.bseq").read_bytes())["type"] == ""
    )


def test_every_upstream_name_is_either_advertised_or_withheld_by_decision():
    """A name upstream adds fails here until it joins __all__ or _UNADVERTISED."""
    upstream_names = {
        name
        for name in dir(upstream)
        if not name.startswith("_")
        and name not in pp._EXCLUDED
        and not inspect.ismodule(getattr(upstream, name))
    }

    undecided = upstream_names - set(pp.__all__) - pp._UNADVERTISED

    assert not undecided


def test_no_name_is_advertised_twice():
    assert len(pp.__all__) == len(set(pp.__all__))


def test_tuple_results_name_their_fields():
    system = pp.Opts()
    timing = pp.calc_adc_timing(
        256,
        bandwidth=250e3,
        grad_raster_time=system.grad_raster_time,
        adc_raster_time=system.adc_raster_time,
    )
    gradient = pp.traj_to_grad(np.linspace(0.0, 100.0, 20), time_optimal=False)
    crusher = pp.make_crusher(4, 5e-3, "z")
    views = pp.make_cartesian_axis_sampling(64, acceleration=2, n_acs=8)
    offsets = pp.calc_absolute_offsets(pp.make_adc(10, duration=1e-3))

    assert timing.duration == pytest.approx(256 * timing.dwell)
    assert gradient.g.shape == gradient.slew.shape
    assert crusher.grad.channel == "z"
    assert crusher.times[-1] == pytest.approx(crusher.grad.shape_dur)
    assert set(views.calibration) <= set(range(64))
    assert offsets == (offsets.freq_offset, offsets.phase_offset)
