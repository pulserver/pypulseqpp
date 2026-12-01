"""Packed sections: the runs of blocks PACK_START and PACK_END mark."""

import numpy as np
import pytest

import pypulseqpp as pp

START = pp.make_label("PACK_START", "SET", 1)
END = pp.make_label("PACK_END", "SET", 1)


def sequence(*markers):
    """One 1 ms delay block per entry, carrying that entry's label events."""
    seq = pp.Sequence(pp.Opts())
    for labels in markers:
        seq.add_block(pp.make_delay(1e-3), *labels)
    return seq


def test_a_section_runs_from_the_block_opening_it_to_the_block_closing_it():
    seq = sequence((), (START,), (), (END,), ())

    assert seq.pack_sections().tolist() == [[2, 4]]


def test_an_end_and_a_start_on_consecutive_blocks_make_contiguous_sections():
    seq = sequence((START,), (END,), (START,), (), (END,))

    assert seq.pack_sections().tolist() == [[1, 2], [3, 5]]


def test_a_block_setting_both_is_a_section_of_its_own():
    """The block opens at its start and closes at its end, in either chain order."""
    seq = sequence((START, END), (END, START), (), (START,), (END,))

    assert seq.pack_sections().tolist() == [[1, 1], [2, 2], [4, 5]]


def test_a_section_closed_on_the_last_block_ends_the_sequence():
    seq = sequence((), (START,), (), (END,))

    assert seq.pack_sections().tolist() == [[2, 4]]


def test_a_sequence_without_markers_has_no_section():
    sections = sequence((), (pp.make_label("LIN", "SET", 1),)).pack_sections()

    assert sections.shape == (0, 2)
    assert sections.dtype == np.int32


def test_a_marker_set_again_on_the_next_section_is_found_again():
    """The running value stays 1; the statement on the block is the marker."""
    seq = sequence(*[(START,), (), (END,)] * 3)

    assert seq.pack_sections().tolist() == [[1, 3], [4, 6], [7, 9]]
    assert set(seq.evaluate_labels(evolution="blocks")["PACK_START"].tolist()) == {1}


def test_a_marker_set_to_zero_marks_nothing():
    clear = (
        pp.make_label("PACK_START", "SET", 0),
        pp.make_label("PACK_END", "SET", 0),
    )
    seq = sequence(clear, (START,), clear, (END,), clear)

    assert seq.pack_sections().tolist() == [[2, 4]]


@pytest.mark.parametrize(
    ("body", "sections"),
    [
        (
            ((pp.make_label("LIN", "SET", 3),), (START,), (), (END,)),
            [[2, 4], [6, 8], [10, 12]],
        ),
        (((START,), (), (END,)), [[1, 3], [4, 6], [7, 9]]),
    ],
    ids=["closed-inside-the-copy", "opened-on-the-first-block"],
)
def test_each_copy_expand_repeats_writes_keeps_its_own_sections(body, sections):
    """A copy's head sets both labels back to 0, which marks nothing."""
    seq = sequence(*body)

    seq.expand_repeats(3)

    assert seq.pack_sections().tolist() == sections


@pytest.mark.parametrize(
    ("markers", "message"),
    [
        (((START,), (START,), (END,)), "block 2 sets PACK_START while"),
        (((), (END,)), "block 2 sets PACK_END while no packed section is open"),
        (((START,), (END,), (END,)), "block 3 sets PACK_END while no"),
        (((START, END), (START,)), "opened at block 2 is open after the last block"),
        (
            ((pp.make_label("PACK_START", "SET", 2),), (END,)),
            "block 1 sets PACK_START to 2",
        ),
        (
            ((START,), (pp.make_label("PACK_END", "INC", 1),)),
            "block 2 increments PACK_END",
        ),
    ],
    ids=[
        "start-while-open",
        "end-while-closed",
        "end-twice",
        "open-after-the-last-block",
        "value-other-than-0-or-1",
        "increment",
    ],
)
def test_markers_that_do_not_alternate_are_refused(markers, message):
    with pytest.raises(ValueError, match=message):
        sequence(*markers).pack_sections()


@pytest.mark.parametrize("form", ["text", "binary"])
def test_the_sections_survive_a_file(form, tmp_path):
    """Both are custom labels: the binary form names them in CustomLabels."""
    seq = sequence((pp.make_label("LIN", "SET", 0), START), (END,), (START,), (END,))
    path = tmp_path / "packed.seq"
    if form == "text":
        seq.write(path)
    else:
        seq.write_binary(path)

    read = pp.Sequence(pp.Opts())
    read.read(path)

    assert read.pack_sections().tolist() == [[1, 2], [3, 4]]
    assert read.label_blocks("PACK_START").tolist() == [1, 3]
    assert read.label_blocks("PACK_END").tolist() == [2, 4]
    assert read.definitions["CustomLabels"] == "PACK_START PACK_END"
