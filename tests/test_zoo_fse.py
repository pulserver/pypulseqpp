"""The 3D fast spin-echo example sequence: views, echo times, refocusing trains and shots."""

import itertools

import numpy as np
import pytest
from pypulseqpp._ordering import _pclo_rings

import pypulseqpp as pp
from pypulseqpp import sequences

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


def sampling(ry=1, rz=1, n_acs_y=24, n_acs_z=16, **_):
    """The calibration and imaging views the prescription samples, from the helper the sequence calls."""
    return pp.make_cartesian_plane_sampling(
        (N_Y, N_Z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        elliptical=True,
        sampling="lattice",
        train_length=ETL,
    )


def radius(line, partition):
    return np.hypot((line - N_Y // 2) / N_Y, (partition - N_Z // 2) / N_Z)


@pytest.mark.parametrize(
    "prescription",
    [{}, {"excitation": "nonselective", "te": None}],
    ids=["slab", "nonselective"],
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


def test_every_view_is_read_once_at_its_place_in_its_train():
    seq = built()
    calibrating, imaging = sampling()
    acquisitions = [a for train in trains(seq) for a in train]
    views = [(line, partition) for line, partition, _ in acquisitions]

    assert len(set(views)) == len(views)
    assert set(views) == {*calibrating, *imaging}
    for train in trains(seq):
        places = [place for *_, place in train]
        assert places == sorted(set(places))


def test_every_identical_train_acquires_one_view_per_echo():
    assert {len(train) for train in trains(built())} == {ETL}


def test_a_radial_train_leaves_the_echo_counter_alone_as_one_image_fills_it():
    (eco,) = labels(built(), "ECO")

    assert set(eco) == {0}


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
    ring = np.argsort(_pclo_rings(eco[centre], ETL))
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
        rings = _pclo_rings(te_echo, etl)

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


@pytest.mark.parametrize("effective_te", [0.025, 0.033])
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
