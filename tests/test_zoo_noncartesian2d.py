"""The 2D non-Cartesian example sequences: radial, spiral and PROPELLER, gradient and spin echo."""

import importlib
import math
from itertools import pairwise

import numpy as np
import pytest
from zoo import packets

import pypulseqpp as pp
from pypulseqpp import cli, sequences

#: A prescription small enough to build in a moment, per example sequence.
SMALL = {
    "gre_radial2D_sequence": {"n": 32, "tr": None},
    "gre_spiral2D_sequence": {"n": 32, "n_shots": 4, "tr": None},
    "gre_propeller2D_sequence": {"n": 32, "blade_width": 8, "tr": None},
    "se_radial2D_sequence": {"n_dummy": 0, "n": 32, "tr": None},
    "se_spiral2D_sequence": {"n_dummy": 0, "n": 32, "n_shots": 4, "tr": None},
    "se_propeller2D_sequence": {
        "n_dummy": 0,
        "n": 32,
        "blade_width": 8,
        "te": None,
        "tr": None,
    },
    "se_epi_propeller2D_sequence": {
        "n_dummy": 0,
        "n_x": 32,
        "blade_width": 8,
        "n_blades": 4,
        "te": None,
        "tr": None,
    },
}

RADIAL = ["gre_radial2D_sequence", "se_radial2D_sequence"]
SPIRAL = ["gre_spiral2D_sequence", "se_spiral2D_sequence"]
PROPELLER = ["gre_propeller2D_sequence", "se_propeller2D_sequence"]
#: One tilt per excitation, played in order.
TILTED = RADIAL + SPIRAL + PROPELLER
SPIN_ECHO = ["se_radial2D_sequence", "se_spiral2D_sequence", "se_propeller2D_sequence"]

#: Every definition each entry writes.
DEFINITIONS = {
    **dict.fromkeys(
        RADIAL, frozenset({"NumSpokes", "kSpaceCenterSample", "SlicePositions"})
    ),
    **dict.fromkeys(
        SPIRAL, frozenset({"NumArms", "kSpaceCenterSample", "SlicePositions"})
    ),
    **dict.fromkeys(
        PROPELLER, frozenset({"BladeWidth", "NumBlades", "kSpaceCenterLine"})
    ),
    "se_epi_propeller2D_sequence": {"BladeWidth", "NumBlades"},
}
COMMON = {"FOV", "Matrix", "Name", "TE", "TR", "Trajectory"}


def module(name):
    return importlib.import_module(f"pypulseqpp.sequences.sequence.{name}")


def built(name, **kwargs):
    """The sequence a function entry designs from its small prescription."""
    return module(name).main(**{**SMALL[name], **kwargs})


def se_epi(**kwargs):
    """The PROPELLER spin echo with EPI blades, built from its small prescription."""
    name = "se_epi_propeller2D_sequence"
    return module(name).main(**{**SMALL[name], **kwargs})


def adc_labels(seq, *names):
    """Each label's value at every acquisition, as an int array per name."""
    found = seq.evaluate_labels(evolution="adc")
    return [np.atleast_1d(found.get(name, 0)) for name in names]


def blocks(seq):
    return [seq.get_block(i) for i in range(1, len(seq.block_events) + 1)]


def rotation_angle(block):
    """The in-plane angle a block's rotation extension turns by, in radians."""
    q = np.asarray(block.rotation.quaternion)
    return 2.0 * np.arctan2(q[3], q[0])


def same_angles(played, intended):
    """Equal modulo a full turn."""
    return np.allclose(
        np.exp(1j * np.asarray(played)), np.exp(1j * np.asarray(intended))
    )


def in_plane(block):
    return block.gx is not None or block.gy is not None


#: The Nyquist set of each function entry's small prescription: the number of
#: tilts, the span they cover (rad), and the excitations that play each one. A
#: PROPELLER blade plays its lines at one tilt.
TILTS = {
    **dict.fromkeys(RADIAL, (math.ceil(np.pi / 2 * 32), np.pi, 1)),
    **dict.fromkeys(SPIRAL, (4, 2 * np.pi, 1)),
    **dict.fromkeys(PROPELLER, (math.ceil(np.pi * 32 / 16), np.pi, 8)),
}


def planned_tilts(name, ry=1, n_dummy=0):
    """The tilt of each excitation of one slice, in rad, in play order.

    The dummies are at the first angle, and then every ``ry``-th angle of the
    Nyquist set is played.
    """
    nyquist, span, lines = TILTS[name]
    played = span * np.arange(0, nyquist, ry) / nyquist
    return np.concatenate([np.zeros(n_dummy), np.repeat(played, lines)])


def excitation_angles(seq):
    """The angle the first in-plane block after each excitation is turned by, in rad."""
    found = []
    for block in blocks(seq):
        if block.rf is not None and block.rf.use == "excitation":
            found.append(None)
        elif in_plane(block) and found and found[-1] is None:
            found[-1] = rotation_angle(block)
    return found


@pytest.mark.parametrize("name", SMALL)
def test_a_small_prescription_builds_a_sequence_that_passes_its_timing_check(name):
    seq = module(name).main(**SMALL[name])

    is_ok, errors = seq.check_timing()
    assert is_ok, errors


@pytest.mark.parametrize("name", SMALL)
def test_every_definition_is_written(name):
    seq = module(name).main(**SMALL[name])

    assert COMMON | DEFINITIONS[name] <= set(seq.definitions)


# -- the tilts ---------------------------------------------------------------


@pytest.mark.parametrize("ry", [1, 2, 3])
@pytest.mark.parametrize("name", TILTED)
def test_ry_plays_every_ryth_tilt_of_the_nyquist_set_in_order(name, ry):
    played = excitation_angles(built(name, ry=ry, n_dummy=0))

    intended = planned_tilts(name, ry=ry)
    assert len(played) == len(intended)
    assert same_angles(played, intended)


@pytest.mark.parametrize("name", TILTED)
def test_every_in_plane_block_of_a_shot_is_turned_by_its_tilt(name):
    seq = built(name, n_dummy=2)
    shots = iter(planned_tilts(name, n_dummy=2))

    played, intended = [], []
    for block in blocks(seq):
        if block.rf is not None and block.rf.use == "excitation":
            angle = next(shots)
        elif in_plane(block):
            played.append(rotation_angle(block))
            intended.append(angle)

    assert next(shots, None) is None
    assert played
    assert same_angles(played, intended)


@pytest.mark.parametrize("name", [*SPIN_ECHO, "se_epi_propeller2D_sequence"])
def test_the_refocusing_pulse_is_not_turned(name):
    seq = module(name).main(**SMALL[name])

    assert all(b.rotation is None for b in blocks(seq) if b.rf is not None)


# -- labels ------------------------------------------------------------------


@pytest.mark.parametrize("name", RADIAL + SPIRAL)
def test_each_acquisition_carries_its_shot_and_slice_in_play_order(name):
    seq = built(name, n_dummy=2, n_slices=3)
    lin, slc = adc_labels(seq, "LIN", "SLC")

    # One packet, whose even slices are excited before its odd ones.
    expected = [(i, s) for i in range(len(planned_tilts(name))) for s in (0, 2, 1)]
    assert list(zip(lin, slc, strict=True)) == expected


@pytest.mark.parametrize("name", PROPELLER)
def test_each_blade_line_carries_its_line_blade_and_slice_in_play_order(name):
    seq = built(name, n_dummy=2, n_slices=3)
    lin, seg, slc = adc_labels(seq, "LIN", "SEG", "SLC")

    nyquist, _, width = TILTS[name]
    expected = [
        (line, blade, s)
        for blade in range(nyquist)
        for line in range(width)
        for s in (0, 2, 1)
    ]
    assert list(zip(lin, seg, slc, strict=True)) == expected


def test_each_line_of_an_epi_blade_carries_its_line_blade_and_slice():
    seq = se_epi(n_slices=2, n_dummy=1)
    lin, slc, seg = adc_labels(seq, "LIN", "SLC", "SEG")

    small = SMALL["se_epi_propeller2D_sequence"]
    # One pass holds both slices, and each is excited once per blade.
    expected = [
        (line, s, b)
        for b in range(small["n_blades"])
        for s in pp.make_traversal_order(2, "interleaved")
        for line in range(small["blade_width"])
    ]
    assert list(zip(lin, slc, seg, strict=True)) == expected


@pytest.mark.parametrize("scheme", ["uniform", "golden"])
def test_every_encoding_block_of_an_epi_blade_is_turned_by_its_angle(scheme):
    n_blades, n_dummy = SMALL["se_epi_propeller2D_sequence"]["n_blades"], 1
    angles = (
        pp.calc_uniform_angles(n_blades, span=np.pi)
        if scheme == "uniform"
        else pp.calc_golden_angles(n_blades)
    )

    shots = iter([0] * n_dummy + list(range(n_blades)))
    played, intended = [], []
    for block in blocks(se_epi(angle_scheme=scheme, n_dummy=n_dummy)):
        if block.rf is not None and block.rf.use == "excitation":
            angle = angles[next(shots)]
        elif in_plane(block):
            played.append(rotation_angle(block))
            intended.append(angle)

    assert next(shots, None) is None
    assert same_angles(played, intended)


# -- timing ------------------------------------------------------------------


def played(seq):
    """RF ``(centre time, use)`` and echo-sample times, in play order."""
    center = int(np.atleast_1d(seq.definitions["kSpaceCenterSample"])[0])
    t, pulses, echoes = 0.0, [], []
    for block in blocks(seq):
        if block.rf is not None:
            pulses.append((t + block.rf.delay + block.rf.center, block.rf.use))
        if block.adc is not None:
            echoes.append(t + block.adc.delay + center * block.adc.dwell)
        t += block.block_duration
    return pulses, echoes


@pytest.mark.parametrize("offset", [4e-3, 4.013e-3], ids=["on raster", "off raster"])
@pytest.mark.parametrize("name", SPIN_ECHO)
def test_a_spin_echo_samples_its_centre_where_the_180_refocuses(name, offset):
    """The 180 sits midway even for a TE off the raster, which is rounded up."""
    requested = np.atleast_1d(built(name).definitions["TE"])[0] + offset
    seq = built(name, te=requested)
    pulses, echoes = played(seq)
    (excitation, _), (refocusing, use) = pulses[:2]
    written = np.atleast_1d(seq.definitions["TE"])[0]
    raster = seq.system.block_duration_raster

    assert use == "refocusing"
    assert echoes[0] - excitation == pytest.approx(written, abs=1e-9)
    assert refocusing - excitation == pytest.approx(written / 2, abs=1e-9)
    assert requested - 1e-9 <= written <= requested + 2 * raster


@pytest.mark.parametrize(
    "te", [None, 60e-3, 60.0047e-3], ids=["shortest", "on raster", "off raster"]
)
def test_an_epi_blade_reads_its_central_line_at_the_resolved_echo_time(te):
    seq = se_epi(te=te)
    k, _, t_excitation, _, t_adc = seq.calculate_kspace()
    n = int(next(b.adc.num_samples for b in blocks(seq) if b.adc is not None))
    centre = SMALL["se_epi_propeller2D_sequence"]["blade_width"] // 2
    kx = np.asarray(k)[0, centre * n : (centre + 1) * n]
    t = np.asarray(t_adc)[centre * n : (centre + 1) * n]
    # The first blade reads along x, and crosses k = 0 between two samples.
    i = int(np.flatnonzero(np.diff(np.sign(kx)))[0])
    crossing = t[i] - kx[i] * (t[i + 1] - t[i]) / (kx[i + 1] - kx[i])
    written = np.atleast_1d(seq.definitions["TE"])[0]

    assert crossing - t_excitation[0] == pytest.approx(written, abs=1e-9)
    if te is not None:
        assert written == pytest.approx(te, abs=2 * seq.system.block_duration_raster)


def test_a_blade_count_left_to_the_design_resolves_to_the_nyquist_set_played():
    seq = se_epi(n_blades=None)
    (seg,) = adc_labels(seq, "SEG")
    n_blades = math.ceil(np.pi * 32 / (2 * 8))

    assert np.atleast_1d(seq.definitions["NumBlades"])[0] == n_blades
    assert sorted(set(seg)) == list(range(n_blades))


@pytest.mark.parametrize(
    ("name", "prescription"),
    [
        *((name, {"te": 1e-6}) for name in RADIAL[:1] + SPIRAL[:1] + PROPELLER[:1]),
        *((name, {"tr": 1e-4}) for name in RADIAL[:1] + SPIRAL[:1] + PROPELLER[:1]),
        *((name, {"te": 1e-3}) for name in SPIN_ECHO),
        *((name, {"tr": 1e-3}) for name in SPIN_ECHO),
        ("se_epi_propeller2D_sequence", {"te": 1e-3}),
        ("se_epi_propeller2D_sequence", {"tr": 1e-3}),
    ],
)
def test_an_infeasible_prescription_is_refused(name, prescription):
    with pytest.raises(ValueError, match="shorter than"):
        module(name).main(**{**SMALL[name], **prescription})


@pytest.mark.parametrize("name", TILTED)
def test_every_slice_is_excited_at_the_repetition_time_asked_for(name):
    tr = 3 * np.atleast_1d(built(name).definitions["TR"])[0]
    seq = built(name, n_dummy=0, n_slices=5, tr=tr)
    dealt = packets(seq)
    excited = np.asarray(seq.rf_times()[0])
    shots = len(planned_tilts(name))

    assert len(dealt) > 1
    assert len(excited) == 5 * shots
    at = 0
    for packet in dealt:
        spacing = np.diff(excited[at : at + len(packet) * shots][:: len(packet)])
        assert spacing == pytest.approx(tr, abs=1e-9)
        at += len(packet) * shots


# -- every shot ----------------------------------------------------------------


def area(event):
    if event.type == "trap":
        return float(event.area)
    return float(np.trapezoid(np.asarray(event.waveform), np.asarray(event.tt)))


@pytest.mark.parametrize("name", TILTED)
def test_every_shot_closes_its_in_plane_gradient_moment(name):
    """A residual moment would turn with the shot and differ from one to the next."""
    seq, shots = built(name, n_dummy=1), len(planned_tilts(name, n_dummy=1))
    delta_k = 1.0 / np.atleast_1d(seq.definitions["FOV"])[0]

    # Nothing in-plane plays before a refocusing pulse, so a shot's moment is
    # the plain integral of the played physical waveforms between excitations.
    waveforms = seq.waveforms()
    excitations = np.asarray(seq.rf_times()[0])
    edges = [*excitations, seq.duration()[0]]

    def moment(axis, start, stop):
        t, g = (np.asarray(v, dtype=float) for v in waveforms[axis][:2])
        grid = np.unique(np.concatenate([t[(t > start) & (t < stop)], [start, stop]]))
        return np.trapezoid(np.interp(grid, t, g, left=0.0, right=0.0), grid)

    moments = [[moment(axis, a, b) for axis in (0, 1)] for a, b in pairwise(edges)]

    assert len(moments) == shots
    assert np.abs(moments).max() < 1e-3 * delta_k


def test_every_shot_of_an_epi_blade_closes_its_in_plane_gradient_moment():
    """A residual moment would turn with the blade and differ from one to the next."""
    seq = se_epi(n_dummy=1)
    delta_k = 1.0 / seq.definitions["FOV"][0]

    # Nothing in-plane plays before the refocusing pulse, so a shot's moment is
    # the plain integral of the played physical waveforms between excitations.
    waveforms = seq.waveforms()
    excitations = np.asarray(seq.rf_times()[0])
    edges = [*excitations, seq.duration()[0]]

    def moment(axis, start, stop):
        t, g = (np.asarray(v, dtype=float) for v in waveforms[axis][:2])
        grid = np.unique(np.concatenate([t[(t > start) & (t < stop)], [start, stop]]))
        return np.trapezoid(np.interp(grid, t, g, left=0.0, right=0.0), grid)

    moments = [[moment(axis, a, b) for axis in (0, 1)] for a, b in pairwise(edges)]

    assert len(moments) == 1 + SMALL["se_epi_propeller2D_sequence"]["n_blades"]
    assert np.abs(moments).max() < 1e-3 * delta_k


def layout(block):
    return (
        round(block.block_duration, 9),
        *(getattr(block, c) is not None for c in ("rf", "gx", "gy", "gz", "adc")),
        *(
            area(getattr(block, c))
            for c in ("gx", "gy", "gz")
            if getattr(block, c) is not None
        ),
    )


def solved_readout(name, seq, **prescription):
    """The readout module a function entry drives, designed from the same protocol.

    ``seq`` is what the function designed for ``prescription``. A spin echo's
    readout is solved for the half TE from the 180 to the echo.
    """
    mod = module(name)
    protocol = {
        **{key: value.default for key, value in sequences.parameters(mod.main).items()},
        **SMALL[name],
        **prescription,
    }
    system = seq.system
    pulse = {"duration_s": mod.PULSE_DURATION, "time_bw_product": mod.TIME_BW_PRODUCT}
    if name in SPIN_ECHO:
        ref = sequences.SpatialSelectiveRefocusing(
            system,
            protocol["slice_thickness"],
            spoiling_cycles=mod.CRUSHER_CYCLES,
            **pulse,
        )
        drive = (ref.rf_ref, ref.gz)
        te = np.atleast_1d(seq.definitions["TE"])[0] / 2
    else:
        exc = sequences.SpatialSelectiveExcitation(
            system, protocol["flip_angle_deg"], protocol["slice_thickness"], **pulse
        )
        drive = (exc.rf, exc.gz, exc.gz_reph)
        te = protocol["te"]
    spoiling = 0.0 if name in SPIN_ECHO else mod.SPOILING_CYCLES
    if name in RADIAL:
        return sequences.RadialReadout2D(
            system,
            *drive,
            fov=protocol["fov"],
            matrix=protocol["n"],
            te=te,
            oversampling=protocol["readout_oversampling"],
            readout_bandwidth_hz=protocol["readout_bandwidth_hz"],
            spoiling_cycles=spoiling,
        )
    shaped = {}
    if protocol["density"] != "constant":
        shaped = {
            "inner_design_interleaves": protocol["n_shots"],
            "outer_design_interleaves": protocol["n_shots"]
            * protocol["periphery_undersampling"],
            "variable_density_power": mod.VARIABLE_DENSITY_POWER,
            "transition_radius": mod.TRANSITION_RADIUS,
            "transition_speed": protocol["transition_speed"],
        }
    return sequences.SpiralReadout2D(
        system,
        *drive,
        fov=protocol["fov"],
        matrix=protocol["n"],
        design_interleaves=protocol["n_shots"],
        density=protocol["density"],
        te=te,
        readout_bandwidth_hz=protocol["readout_bandwidth_hz"],
        spoiling_cycles=spoiling,
        **shaped,
    )


@pytest.mark.parametrize(
    ("name", "prescription"),
    [
        ("gre_radial2D_sequence", {"te": None}),
        ("gre_radial2D_sequence", {"te": 5e-3, "slice_thickness": 20e-3}),
        ("gre_spiral2D_sequence", {"te": None}),
        ("gre_spiral2D_sequence", {"te": 6e-3}),
        ("gre_spiral2D_sequence", {"density": "dual", "periphery_undersampling": 3}),
        ("se_radial2D_sequence", {"te": None}),
        ("se_spiral2D_sequence", {"te": None}),
    ],
)
def test_a_shot_plays_the_block_layout_its_readout_solved(name, prescription):
    """Same blocks, durations and gradient areas as the readout module's."""
    seq = built(name, n_dummy=0, **prescription)
    ro = solved_readout(name, seq, **prescription)
    solved = [layout(ro.seq.get_block(i)) for i in range(2, len(ro.blocks) + 1)]
    use = "refocusing" if name in SPIN_ECHO else "excitation"
    pulse = next(
        i for i, b in enumerate(blocks(seq), 1) if b.rf is not None and b.rf.use == use
    )

    played_layout = [
        layout(seq.get_block(i)) for i in range(pulse + 1, pulse + len(solved) + 1)
    ]
    # A played shot's gradient areas match the solved ones to a few 1e-6 1/m.
    for played, design in zip(played_layout, solved, strict=True):
        assert played == pytest.approx(design, abs=1e-4)


# -- spiral density ------------------------------------------------------------


def interleaf_duration(seq):
    """The duration of the first acquiring block, which plays one interleaf, in s."""
    return next(b.block_duration for b in blocks(seq) if b.adc is not None)


@pytest.mark.parametrize("name", SPIRAL)
@pytest.mark.parametrize("density", ["variable", "dual"])
def test_a_sparser_periphery_shortens_the_interleaf(name, density):
    constant = interleaf_duration(built(name))
    sparse = interleaf_duration(built(name, density=density, periphery_undersampling=3))

    assert sparse < constant


@pytest.mark.parametrize("name", SPIRAL)
@pytest.mark.parametrize(
    "prescription", [{"density": "logarithmic"}, {"periphery_undersampling": 0.5}]
)
def test_an_unknown_density_or_a_denser_periphery_is_refused(name, prescription):
    with pytest.raises(ValueError):
        built(name, **prescription)


@pytest.mark.parametrize("name", PROPELLER)
@pytest.mark.parametrize("blade_width", [0, 33])
def test_a_blade_wider_than_the_matrix_is_refused(name, blade_width):
    with pytest.raises(ValueError, match="blade_width"):
        built(name, blade_width=blade_width)


# -- the command line ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "flag", "help_text"),
    [
        ("gre_radial2D_sequence", "--readout-oversampling", "Readout oversampling"),
        ("gre_spiral2D_sequence", "--n-shots", "Interleaves that sample the centre"),
        ("se_propeller2D_sequence", "--blade-width", "Phase-encode lines per blade"),
        (
            "se_epi_propeller2D_sequence",
            "--blade-width",
            "Phase-encode lines per blade",
        ),
    ],
)
def test_a_flag_is_named_and_described_by_the_function_it_runs(
    capsys, name, flag, help_text
):
    with pytest.raises(SystemExit):
        cli.run(module(name).main, ["--help"])

    printed = capsys.readouterr().out

    assert flag in printed
    assert help_text in printed


@pytest.mark.parametrize("n_slices", [3, 8])
def test_the_shortest_tr_stated_in_microseconds_plays_every_slice_in_one_pass(
    n_slices,
):
    shortest = se_epi(n_slices=n_slices, tr=None, n_dummy=0)
    tr = round(float(np.atleast_1d(shortest.definitions["TR"])[0]), 6)

    prescribed = se_epi(n_slices=n_slices, tr=tr, n_dummy=0)

    assert prescribed.duration()[0] == pytest.approx(shortest.duration()[0])
