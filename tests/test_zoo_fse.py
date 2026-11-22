"""The 3D fast spin-echo example sequence: views, echo times, refocusing trains and shots."""

import itertools

import numpy as np
import pytest

import pypulseqpp as pp
from pypulseqpp import cli, sequences

fse3d = sequences.fse3D_sequence

#: Without dummy trains, so that every train played acquires.
SMALL = {
    "n_x": 32,
    "n_y": 16,
    "n_z": 8,
    "etl": 8,
    "te": 10e-3,
    "tr": 300e-3,
    "n_dummy": 0,
}
N_Y, N_Z, ETL = SMALL["n_y"], SMALL["n_z"], SMALL["etl"]
RASTER = pp.Opts().block_duration_raster

#: Individually parameterized trains: short and fast at the periphery.
INDIVIDUAL = {"tr_periphery": 150e-3, "etl_periphery": 5}


def built(**kwargs):
    """The sequence the function designs from the small prescription."""
    return fse3d.main(pp.Opts(), **{**SMALL, **kwargs})


def definition(seq, key):
    """The first value of a numeric definition."""
    return np.atleast_1d(seq.definitions[key])[0]


def labels(seq, *names):
    """Each label's value at every acquisition, as an int array per name."""
    found = seq.evaluate_labels(evolution="adc")
    return [np.atleast_1d(found.get(name, 0)) for name in names]


def blocks(seq):
    return [seq.get_block(i) for i in range(1, len(seq.block_events) + 1)]


def pulses(seq):
    """``(time, use, amplitude)`` of every RF pulse, in play order."""
    t, found = 0.0, []
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None:
            found.append((t + rf.delay + rf.center, rf.use, abs(rf.signal).max()))
        t += block.block_duration
    return found


def echo_times(seq):
    """Time (s) of each acquisition's echo sample after the excitation that opened its train."""
    centre = int(definition(seq, "kSpaceCenterSample"))
    t, excited, found = 0.0, 0.0, []
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == "excitation":
            excited = t + rf.delay + rf.center
        if block.adc is not None:
            found.append(t + block.adc.delay + centre * block.adc.dwell - excited)
        t += block.block_duration
    return np.asarray(found)


def places(seq):
    """Each acquisition's line, partition and place in its train, as arrays in play order."""
    acquisitions = [a for train in trains(seq) for a in train]
    return (np.array([a[k] for a in acquisitions]) for k in range(3))


def trains(seq):
    """The acquisitions of each train as ``(line, partition, echo)``, in play order.

    ``echo`` counts the refocusing pulses played since the train's excitation,
    from 0. A train that acquires nothing is an empty list. The sequence has
    no navigators.
    """
    found = iter(zip(*labels(seq, "LIN", "PAR"), strict=True))
    played, echo = [], -1
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == "excitation":
            played.append([])
            echo = -1
        if rf is not None and rf.use == "refocusing":
            echo += 1
        if block.adc is not None:
            played[-1].append((*(int(v) for v in next(found)), echo))
    return played


def refocusing_flips(seq):
    """Each train's refocusing angles (degrees) from the pulses played, ``(trains, ETL)``.

    A 180 degree pulse has the amplitude the pulses of a constant train play.
    """
    full = max(a for _, use, a in pulses(built()) if use == "refocusing")
    played = [a for _, use, a in pulses(seq) if use == "refocusing"]
    return 180.0 * np.reshape(played, (-1, ETL)) / full


def sampling(
    ry=1, rz=1, n_acs_y=24, n_acs_z=16, ordering="radial", etl_periphery=None, **_
):
    """The calibration and imaging views the prescription samples, from the helper the sequence calls."""
    return pp.make_cartesian_plane_sampling(
        (N_Y, N_Z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        elliptical=True,
        sampling="poisson" if ordering == "shuffling" else "lattice",
        seed=fse3d.SHUFFLE_SEED,
        train_length=ETL if etl_periphery is None else 1,
    )


def radius(line, partition):
    return np.hypot((line - N_Y // 2) / N_Y, (partition - N_Z // 2) / N_Z)


def along_cubic(n, centre, periphery):
    """``n`` values moving from ``centre`` to ``periphery`` along ``3 u**2 - 2 u**3``."""
    place = np.arange(n) / max(n - 1, 1)
    return centre + (periphery - centre) * (3 * place**2 - 2 * place**3)


@pytest.mark.parametrize(
    "prescription",
    [{}, {"excitation": "nonselective", "te": None}, INDIVIDUAL],
    ids=["slab", "nonselective", "individual"],
)
def test_a_small_fse_passes_its_timing_check_and_repeats_one_train(prescription):
    seq = built(n_dummy=1, **prescription)
    size, start = seq.repetition()

    assert seq.check_timing()[0]
    assert start == 1
    assert size * (1 + int(definition(seq, "NumShots"))) == len(seq.block_events)


def test_none_uses_the_shortest_fse_repetition_time():
    seq = built(tr=None)
    shortest = definition(seq, "TR")
    excitations = [t for t, use, _ in pulses(seq) if use == "excitation"]

    assert seq.check_timing()[0]
    assert np.diff(excitations) == pytest.approx(shortest, abs=1e-9)
    with pytest.raises(ValueError, match="shorter than"):
        built(tr=shortest - RASTER)
    assert built(tr=shortest).duration()[0] == pytest.approx(seq.duration()[0])


@pytest.mark.parametrize(
    "prescription",
    [{}, {"ordering": "shuffling"}, INDIVIDUAL],
    ids=["radial", "shuffling", "individual"],
)
def test_a_tr_off_the_raster_is_the_tr_every_train_plays(prescription):
    requested = 300.0047e-3
    seq = built(tr=requested, n_dummy=1, **prescription)
    spacing = np.diff([t for t, use, _ in pulses(seq) if use == "excitation"])
    n = int(definition(seq, "NumShots"))
    periphery = prescription.get("tr_periphery", requested)
    times = along_cubic(n, requested, periphery)
    tr = definition(seq, "TR")

    assert tr == pytest.approx(requested, abs=RASTER)
    assert tr / RASTER == pytest.approx(round(tr / RASTER))
    # The dummy train plays the first shot's TR, at the centre of k-space.
    assert spacing[:2] == pytest.approx(tr, abs=1e-9)
    assert spacing[1:] == pytest.approx(times[:-1], abs=RASTER)
    assert seq.duration()[0] == pytest.approx(tr + sum(times), abs=n * RASTER)
    if "tr_periphery" in prescription:
        assert definition(seq, "TRPeriphery") == pytest.approx(periphery, abs=RASTER)
    else:
        assert "TRPeriphery" not in seq.definitions


def test_a_periphery_left_to_the_design_is_the_centre_tr_and_train_length():
    left = built(tr=300.0047e-3)
    named = built(tr=300.0047e-3, tr_periphery=300.0047e-3, etl_periphery=ETL)

    assert named.definitions == left.definitions
    assert [b.block_duration for b in blocks(named)] == [
        b.block_duration for b in blocks(left)
    ]
    assert "TRPeriphery" not in left.definitions
    assert definition(left, "EchoTrainLength") == ETL


@pytest.mark.parametrize(
    "prescription",
    [
        {},
        {"ordering": "shuffling", "ry": 2, "rz": 2, "n_acs_y": 4, "n_acs_z": 2},
        INDIVIDUAL,
    ],
    ids=["radial", "shuffling", "individual"],
)
def test_every_view_is_read_once_at_its_place_in_its_train(prescription):
    seq = built(**prescription)
    calibrating, imaging = sampling(**prescription)
    acquisitions = [a for train in trains(seq) for a in train]
    views = [(line, partition) for line, partition, _ in acquisitions]

    assert len(set(views)) == len(views)
    assert set(views) == {*calibrating, *imaging}
    for train in trains(seq):
        places = [place for *_, place in train]
        assert places == sorted(set(places))


@pytest.mark.parametrize(
    "prescription",
    [{}, {"ordering": "shuffling", "ry": 2, "rz": 2, "n_acs_y": 4, "n_acs_z": 2}],
    ids=["radial", "shuffling"],
)
def test_every_identical_train_acquires_one_view_per_echo(prescription):
    assert {len(train) for train in trains(built(**prescription))} == {ETL}


def test_a_radial_train_leaves_the_echo_counter_alone_as_one_image_fills_it():
    (eco,) = labels(built(), "ECO")

    assert set(eco) == {0}


def test_a_shuffled_train_counts_its_echoes_as_the_contrasts_it_resolves():
    seq = built(ordering="shuffling")
    _, _, place = places(seq)
    (eco,) = labels(seq, "ECO")

    assert list(eco) == list(place)
    assert len(set(eco)) > 1


def test_views_outside_the_inscribed_ellipse_only_fill_the_last_train():
    lin, par = labels(built(), "LIN", "PAR")
    outside = radius(lin, par) > 0.5
    inside = radius(*np.indices((N_Y, N_Z))) <= 0.5

    assert np.count_nonzero(~outside) == np.count_nonzero(inside)
    assert np.count_nonzero(outside) == -np.count_nonzero(inside) % ETL
    assert len(lin) < N_Y * N_Z


@pytest.mark.parametrize("te", [None, 10e-3, 16e-3])
def test_the_centre_of_k_space_is_read_at_the_te_written(te):
    seq = built(te=te)
    written, esp = definition(seq, "TE"), definition(seq, "EchoSpacing")
    lin, par, eco = places(seq)
    (centre,) = np.flatnonzero((lin == N_Y // 2) & (par == N_Z // 2))
    times = echo_times(seq)

    assert times[centre] == pytest.approx(written, abs=1e-9)
    # Every echo is its place in the train away from the TE echo, by one spacing each.
    assert times == pytest.approx(written + esp * (eco - eco[centre]), abs=1e-9)
    if te is None:
        assert eco[centre] == 0
    else:
        assert abs(written - te) <= esp / 2


def test_radial_trains_read_further_out_the_later_the_echo_comes_in_pclo_order():
    seq = built(te=16e-3)
    lin, par, eco = places(seq)
    (centre,) = np.flatnonzero((lin == N_Y // 2) & (par == N_Z // 2))
    ring = np.argsort(fse3d.pclo_rings(eco[centre], ETL))
    by_echo = {}
    for line, partition, echo in zip(lin, par, eco, strict=True):
        by_echo.setdefault(ring[echo], []).append(radius(line, partition))
    distances = sorted(by_echo)
    widest = [max(by_echo[d]) for d in distances]
    narrowest = [min(by_echo[d]) for d in distances]

    assert all(np.diff(narrowest) >= -1e-12)
    assert all(np.diff(widest) >= -1e-12)


# -- refocusing trains -----------------------------------------------------------


def test_constant_trains_refocus_at_the_angle_asked_for():
    """The first pulse of the packed train refocuses at 180 degrees."""
    seq = built(refocusing_angle_deg=140.0)
    flips = refocusing_flips(seq)

    assert flips[:, 0] == pytest.approx(180.0)
    assert flips[:, 1:] == pytest.approx(140.0)
    assert seq.definitions["RefocusingFlipAngles"] == pytest.approx(
        [180.0] + [140.0] * (ETL - 1)
    )


@pytest.fixture
def blochsim():
    return pytest.importorskip("blochsim")


@pytest.mark.parametrize("te", [None, 10e-3, 16e-3])
def test_an_optimized_train_peaks_at_the_prescribed_angle_and_passes_it_at_te(
    blochsim, te
):
    seq = built(te=te, flip_modulation="optimized", refocusing_angle_deg=120.0)
    lin, par, eco = places(seq)
    (centre,) = np.flatnonzero((lin == N_Y // 2) & (par == N_Z // 2))
    flips = refocusing_flips(seq)[0]

    assert flips[0] == pytest.approx(180.0)
    # The shortest TE falls on the first echo, which the 180 degree pulse makes.
    assert flips[eco[centre]] == pytest.approx(180.0 if eco[centre] == 0 else 120.0)
    assert flips[1:].min() >= min(fse3d.DESIGN_MIN_DEG, 60.0) - 1e-9
    assert flips[1:].max() == pytest.approx(120.0)
    assert not np.allclose(flips[1:], 120.0)
    assert seq.definitions["RefocusingFlipAngles"] == pytest.approx(flips)


#: A train of eight echoes at 5 ms spacing, its TE echo the third, at a
#: refocusing angle of 120 degrees.
DESIGNED = {"refocusing_angle_deg": 120.0, "te_echo": 2, "etl_max": 8, "esp": 5e-3}
#: Repetition counts move the descent by the rounding of a mean over shots:
#: about 1e-6 degrees.
REPEATED_DEG = 1e-5


def designed_trains(individual, lengths, times, place=None):
    place = np.zeros(len(lengths)) if place is None else np.asarray(place)
    return fse3d.design_trains(
        individual=individual, lengths=lengths, times=times, place=place, **DESIGNED
    )


def test_a_shared_train_is_the_one_designed_for_a_single_shot(blochsim):
    one = designed_trains(False, [8], [1.0])
    many = designed_trains(False, [8] * 6, [1.0] * 6)

    assert np.ptp(many, axis=0) == pytest.approx(np.zeros(8), abs=0.0)
    assert many[0] == pytest.approx(one[0], abs=REPEATED_DEG)


def test_a_shared_minimum_counts_each_train_as_often_as_shots_play_it(blochsim):
    lengths, times = [8, 8, 6], [1.0, 1.5, 1.5]
    once = designed_trains(False, lengths, times)
    twice = designed_trains(False, lengths * 2, times * 2)

    assert twice[:3] == pytest.approx(once, abs=REPEATED_DEG)


def test_individual_minima_step_from_the_centre_shot_to_the_periphery_shot(blochsim):
    lengths, times, place = [8, 8, 7, 6, 6], [1.0, 0.95, 0.75, 0.55, 0.5], None
    place = np.linspace(0.0, 1.0, len(lengths))
    flips = designed_trains(True, lengths, times, place)
    ends = designed_trains(True, lengths[::4], times[::4], place[::4])
    lowest = np.where(flips > 0.0, flips, np.inf).min(axis=1)
    step = 3 * place**2 - 2 * place**3

    assert flips[[0, -1]] == pytest.approx(ends, abs=1e-12)
    assert lowest == pytest.approx(lowest[0] + (lowest[-1] - lowest[0]) * step)
    assert lowest[0] != pytest.approx(lowest[-1])


def test_optimized_individual_trains_are_silent_past_their_length(blochsim):
    seq = built(flip_modulation="optimized", refocusing_angle_deg=120.0, **INDIVIDUAL)
    flips = refocusing_flips(seq)
    lengths = np.round(along_cubic(len(flips), ETL, INDIVIDUAL["etl_periphery"]))
    played = np.arange(ETL)[None, :] < lengths[:, None]

    assert np.all(flips[~played] == 0.0)
    assert np.all(flips[played] > 0.0)
    assert flips[:, 0] == pytest.approx(180.0)
    assert flips[:, 1:].max() <= 120.0 + 1e-9
    assert seq.check_timing()[0]


# -- individually parameterized trains ---------------------------------------------


def test_every_shot_moves_from_the_centre_to_the_periphery_along_a_cubic():
    seq = built(**INDIVIDUAL)
    n = int(definition(seq, "NumShots"))
    lengths = np.count_nonzero(refocusing_flips(seq), axis=1)
    excitations = [t for t, use, _ in pulses(seq) if use == "excitation"]

    assert lengths[0] == 8 and lengths[-1] == 5
    assert list(lengths) == list(np.round(along_cubic(n, 8, 5)))
    assert np.diff(excitations) == pytest.approx(
        along_cubic(n, 300e-3, 150e-3)[:-1], abs=RASTER / 2 + 1e-9
    )
    assert definition(seq, "TRPeriphery") == pytest.approx(
        150e-3, abs=RASTER / 2 + 1e-9
    )
    assert sum(lengths) >= sum(len(train) for train in trains(seq))
    shorter = fse3d.shot_parameters(sum(lengths[:-1]) - 1, 8, 5, 300e-3, 150e-3)[0]
    assert len(shorter) < n


def test_the_centre_of_k_space_is_read_by_the_first_shot_at_the_te_echo():
    seq = built(**INDIVIDUAL)
    first = trains(seq)[0]
    lin, par = labels(seq, "LIN", "PAR")
    (centre,) = np.flatnonzero((lin == N_Y // 2) & (par == N_Z // 2))

    assert (N_Y // 2, N_Z // 2) in [(line, partition) for line, partition, *_ in first]
    assert echo_times(seq)[centre] == pytest.approx(definition(seq, "TE"), abs=1e-9)


def test_every_shot_plays_the_longest_train_and_waits_out_its_own_tr():
    seq = built(**INDIVIDUAL)
    found = pulses(seq)
    excitations = [t for t, use, _ in found if use == "excitation"]
    refocusing = [a for _, use, a in found if use == "refocusing"]
    nominal = max(refocusing)
    n = int(definition(seq, "NumShots"))
    per_shot = np.reshape(refocusing, (n, ETL))
    lengths = np.round(along_cubic(n, 8, 5))

    assert np.diff(excitations) == pytest.approx(
        along_cubic(n, 300e-3, 150e-3)[:-1], abs=RASTER / 2 + 1e-9
    )
    for amplitudes, length in zip(per_shot, lengths, strict=True):
        assert amplitudes[: int(length)] == pytest.approx(nominal)
        assert np.all(amplitudes[int(length) :] == 0.0)


def test_individual_trains_read_nothing_past_their_length():
    seq = built(**INDIVIDUAL)
    lengths = np.round(along_cubic(int(definition(seq, "NumShots")), 8, 5))

    for train, length in zip(trains(seq), lengths, strict=True):
        assert all(echo < length for *_, echo in train)


@pytest.mark.parametrize(
    ("prescription", "match"),
    [
        ({"ordering": "shuffling", **INDIVIDUAL}, "radial"),
        ({"etl_periphery": 2, "te": 16e-3}, "ends before echo"),
        ({"tr": 10e-3}, "shorter than"),
        ({"tr_periphery": 10e-3}, "shorter than"),
        ({"flip_modulation": "variable"}, "flip_modulation"),
        ({"excitation": "spsp"}, "excitation"),
    ],
    ids=[
        "shuffled",
        "short train",
        "short TR",
        "short periphery TR",
        "modulation",
        "excitation",
    ],
)
def test_an_fse_that_cannot_be_played_is_refused(prescription, match):
    with pytest.raises(ValueError, match=match):
        built(**prescription)


# -- extras ---------------------------------------------------------------------


def test_the_wave_free_reference_trains_lead_and_are_marked_ref():
    prescription = {"ry": 2, "n_acs_y": 4, "n_acs_z": 2}
    seq = built(wave_amplitude=8e-3, wave_cycles=2, **prescription)
    ref, ima, lin, par = labels(seq, "REF", "IMA", "LIN", "PAR")
    calibrating, _ = sampling(**prescription)
    n_reference = len(calibrating)
    reads = [block for block in blocks(seq) if block.adc is not None]

    assert seq.check_timing()[0]
    assert list(ref) == [1] * n_reference + [0] * (len(ref) - n_reference)
    assert set(zip(lin[:n_reference], par[:n_reference], strict=True)) == set(
        calibrating
    )
    assert set(ima) == {0}
    assert all(block.gy.amplitude == 0 for block in reads[:n_reference])
    assert all(block.gy.amplitude != 0 for block in reads[n_reference:])


def test_navigators_ride_after_the_train_without_moving_the_excitations():
    seq = built(tr=800e-3, navigator=True)
    found = pulses(seq)
    # The navigators excite too, at their own amplitude.
    train = found[0][2]
    excitations = [t for t, use, a in found if use == "excitation" and a == train]
    navigating = [t for t, use, a in found if use == "excitation" and a != train]

    assert navigating
    assert np.diff(excitations) == pytest.approx(800e-3, abs=1e-9)


def test_dummy_trains_acquire_nothing():
    plain, dummied = built(), built(n_dummy=2)

    assert len(labels(dummied, "LIN")[0]) == len(labels(plain, "LIN")[0])


def test_the_centre_of_k_space_is_read_after_the_magnetisation_has_settled():
    seq = built(n_dummy=None)
    acquired = [False]
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == "excitation":
            acquired.append(False)
        acquired[-1] |= block.adc is not None

    settling = sequences.steady_state_dummies(definition(seq, "TR"), 90.0)

    assert settling > 0
    assert not any(acquired[1 : settling + 1])
    assert all(acquired[settling + 1 :])


def test_a_flag_is_named_and_described_by_the_function_it_runs(capsys):
    with pytest.raises(SystemExit):
        cli.run(fse3d.main, ["--help"])

    printed = " ".join(capsys.readouterr().out.split())

    assert "--etl-periphery" in printed
    assert "Echo train length at the periphery of k-space." in printed


def _navigating(seq):
    found = pulses(seq)
    train = found[0][2]
    return [t for t, use, a in found if use == "excitation" and a != train]


def test_the_shortest_tr_of_a_navigated_scan_holds_one_navigator():
    plain = built(tr=None)
    navigated = built(tr=None, navigator=True)
    tr = np.atleast_1d(navigated.definitions["TR"])[0]

    assert _navigating(navigated)
    assert tr > np.atleast_1d(plain.definitions["TR"])[0]


def test_a_tr_with_no_room_for_a_navigator_is_refused():
    shortest = np.atleast_1d(built(tr=None).definitions["TR"])[0]

    with pytest.raises(ValueError, match=r"no room .* for the .* navigator"):
        built(tr=shortest + 1e-3, navigator=True)


@pytest.mark.parametrize("etl", [1, 2, 8, 9, 45])
def test_pclo_rings_start_at_the_te_echo_and_step_at_most_two_echoes(etl):
    for te_echo in range(etl):
        rings = fse3d.pclo_rings(te_echo, etl)

        assert sorted(rings) == list(range(etl))
        assert rings[0] == te_echo
        assert all(abs(a - b) <= 2 for a, b in itertools.pairwise(rings))


# --- 2D single-shot FSE ---------------------------------------------------

ssfse2d = sequences.ssfse2D_sequence

#: A short single-shot prescription.
SSFSE = {"n_x": 64, "n_y": 48, "n_slices": 3, "n_acs_y": 4}


def ssfse_built(**kwargs):
    return ssfse2d.main(pp.Opts(), **{**SSFSE, **kwargs})


def test_ssfse_reads_every_kept_line_of_every_slice_once_in_one_train():
    seq = ssfse_built()
    slc, lin = labels(seq, "SLC", "LIN")
    etl = int(definition(seq, "EchoTrainLength"))
    assert len(lin) == SSFSE["n_slices"] * etl
    for s in range(SSFSE["n_slices"]):
        read = lin[slc == s]
        assert len(set(read.tolist())) == etl
        assert np.all(np.diff(read) > 0)


def test_ssfse_plays_even_slices_before_odd_ones():
    seq = ssfse_built(n_slices=5)
    (slc,) = labels(seq, "SLC")
    played = list(dict.fromkeys(slc.tolist()))
    assert played == [0, 2, 4, 1, 3]


def test_ssfse_effective_echo_time_is_the_echo_of_the_centre_line():
    seq = ssfse_built(n_slices=1)
    centre_line = SSFSE["n_y"] // 2
    sample = int(definition(seq, "kSpaceCenterSample"))
    t, excitation, echoes = 0.0, None, []
    for block in blocks(seq):
        rf = getattr(block, "rf", None)
        if rf is not None and rf.use == "excitation":
            excitation = t + rf.delay + rf.center
        adc = getattr(block, "adc", None)
        if adc is not None:
            echoes.append(t + adc.delay + (sample + 0.5) * adc.dwell)
        t += block.block_duration
    (lin,) = labels(seq, "LIN")
    echo = lin.tolist().index(centre_line)
    assert echoes[echo] - excitation == pytest.approx(
        definition(seq, "TE"), abs=2 * RASTER
    )


@pytest.mark.parametrize("modulation", ["constant", "traps", "pd_target"])
def test_ssfse_refocusing_amplitudes_follow_the_prescribed_angles(modulation):
    seq = ssfse_built(n_slices=1, flip_modulation=modulation)
    flips = np.asarray(seq.definitions["RefocusingFlipAngles"], dtype=float)
    peaks = np.array([peak for _, use, peak in pulses(seq) if use == "refocusing"])
    assert peaks.size == flips.size
    np.testing.assert_allclose(peaks / peaks.max(), flips / flips.max(), rtol=1e-6)


#: A single-shot prescription long enough for a Busse train.
BUSSE_SSFSE = {"n_y": 96, "n_slices": 1, "n_acs_y": 8, "partial_fourier_y": 0.75}


@pytest.mark.parametrize("effective_te", [0.035, 0.045])
def test_a_busse_ssfse_reaches_the_effective_echo_time_asked_for(effective_te):
    seq = ssfse_built(**BUSSE_SSFSE, flip_modulation="busse", effective_te=effective_te)
    assert definition(seq, "EffectiveEchoTime") == pytest.approx(
        effective_te, abs=0.5e-3
    )
    flips = np.asarray(seq.definitions["RefocusingFlipAngles"], dtype=float)
    assert flips[0] == pytest.approx(150.0) and flips[-1] == pytest.approx(150.0)


def test_a_busse_ssfse_names_the_effective_echo_times_it_can_reach():
    with pytest.raises(ValueError, match="reaches effective echo times of"):
        ssfse_built(**BUSSE_SSFSE, flip_modulation="busse", effective_te=0.5)


def test_ssfse_inversion_precedes_each_excitation_by_the_inversion_time():
    ti = 0.8
    seq = ssfse_built(ti=ti)
    played = pulses(seq)
    inversions = [t for t, use, _ in played if use == "inversion"]
    excitations = [t for t, use, _ in played if use == "excitation"]
    assert len(inversions) == len(excitations) == SSFSE["n_slices"]
    np.testing.assert_allclose(np.subtract(excitations, inversions), ti, atol=RASTER)


def test_ssfse_dummy_passes_excite_every_slice_without_acquiring():
    plain, dummied = ssfse_built(), ssfse_built(n_dummy=1)
    excitations = [
        sum(use == "excitation" for _, use, _ in pulses(seq))
        for seq in (plain, dummied)
    ]
    assert excitations == [SSFSE["n_slices"], 2 * SSFSE["n_slices"]]
    np.testing.assert_array_equal(
        labels(dummied, "SLC", "LIN"), labels(plain, "SLC", "LIN")
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"partial_fourier_y": 0.4},
        {"ry": 0},
        {"flip_modulation": "busse"},
        {"inversion_slab": 0.0},
        {"ti": 1e-3},
        {"tr": 1e-3},
        {"n_dummy": -1},
    ],
)
def test_ssfse_refuses_a_prescription_it_cannot_play(bad):
    with pytest.raises(ValueError):
        ssfse_built(**bad)
