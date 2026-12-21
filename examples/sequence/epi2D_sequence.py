"""Multi-slice 2D gradient-echo or spin-echo EPI, optionally segmented, multiband or diffusion-weighted."""

from __future__ import annotations

import itertools
import math
import sys
from enum import Enum

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

#: Slew-rate ceiling (T/m/s) of the fat saturation, whose spoilers play on three
#: axes at once: designed at the sequence's slew they would set its nerve
#: stimulation, and the slew search would slow every gradient for them.
PREPARATION_MAX_SLEW = 40.0


def _spoiling_phase(count: int) -> float:
    """Return the quadratic RF-spoiling phase (rad) of the excitation that follows ``count`` others of its slice."""
    return math.radians(RF_SPOIL_INCREMENT_DEG * count * (count + 1) / 2 % 360.0)


def _add_received(seq, events, phase: float) -> None:
    """Add a block of ``events`` to ``seq``, its ADCs advanced by ``phase`` (rad)."""
    adcs = [event for event in events if getattr(event, "type", None) == "adc"]
    offsets = [adc.phase_offset for adc in adcs]
    for adc in adcs:
        adc.phase_offset += phase
    try:
        seq.add_block(*events)
    finally:
        for adc, offset in zip(adcs, offsets, strict=True):
            adc.phase_offset = offset


def train_lines(
    n: int, ry: int, n_shots: int, partial_fourier: float
) -> tuple[int, int]:
    """Return the first line of shot 0 and the lines per shot.

    Shot ``s`` reads lines ``start + (s + i * n_shots) * ry``. The lattice
    keeps every line ``i`` with ``(i - n // 2) % ry == 0``, so the centre line
    is always read. The shots end on the lattice's last line and cover the
    lines from ``n - round(partial_fourier * n)`` up; when the shots cannot
    share them evenly, the extra lines extend below that, or are dropped where
    there is no room.

    Parameters
    ----------
    n : int
        Phase-encode lines across the full field of view.
    ry : int
        Acceleration along the phase-encode axis.
    n_shots : int
        Shots the train is segmented into.
    partial_fourier : float
        Fraction of k-space acquired, from the far side of the centre.

    Returns
    -------
    start : int
        The first line of shot 0.
    etl : int
        Lines each shot reads.

    Raises
    ------
    ValueError
        If the lines cannot be shared among ``n_shots`` shots.
    """
    first = n - round(partial_fourier * n)
    lattice = [i for i in range(n) if (i - n // 2) % ry == 0]
    count = sum(1 for i in lattice if i >= first)
    etl = math.ceil(count / n_shots)
    if lattice[-1] - (etl * n_shots - 1) * ry < 0:
        etl = count // n_shots
    if etl < 1:
        raise ValueError(
            f"{count} lines cannot be shared among {n_shots} shots; lower n_shots"
        )
    return lattice[-1] - (etl * n_shots - 1) * ry, etl


def packet_span(n: int, preparation: float, body: float, share: int = 1) -> float:
    """Return the time (s) ``n`` consecutive shots of a packet take.

    Each shot is ``body`` (s), and the first of every ``share`` shots is
    preceded by a fat preparation of ``preparation`` (s).
    """
    n_preparations = math.ceil(n / share)
    return n_preparations * preparation + n * body


def prepared_packets(
    n_groups: int,
    cycle: float | None,
    body: float,
    preparation: float,
    raster: float,
    *,
    share: int = 1,
    inversion_to_excitation: float | None = None,
) -> tuple[float, float, list[list[int]]]:
    """Return the wait after a fat inversion, the fat preparation's duration with it, and the packets of a volume.

    A packet holds the band groups one ``cycle`` (s) holds, at least one,
    dealt round-robin (:func:`packet_span`, :func:`~pypulseqpp.make_slice_packets`); without a
    cycle one packet holds every group. With ``inversion_to_excitation`` (s,
    from the inversion's centre to the excitation centre of the shot that
    follows it) the preparation is a fat inversion followed by a wait, on the
    block ``raster``, that centres the excitations sharing it on the time fat
    crosses zero, in the steady state of one inversion every ``share`` shots
    of the fullest packet spread over the cycle.

    Parameters
    ----------
    n_groups : int
        Band groups of a volume.
    cycle : float or None
        Time (s) one shot of every group of a packet may take.
    body : float
        Duration (s) of a shot without its preparation.
    preparation : float
        Duration (s) of the fat preparation pulse.
    raster : float
        Block duration raster (s).
    share : int, default=1
        Consecutive shots of a packet that share one preparation.
    inversion_to_excitation : float or None, default=None
        Present when the preparation is a fat inversion.

    Returns
    -------
    wait : float
        Wait (s) after the inversion; zero without one.
    prepared : float
        Duration (s) of the preparation with its wait.
    packets : list of list of int
        The groups of each packet, in excitation order.
    """

    def layout(wait: float) -> tuple[float, list[list[int]]]:
        prepared = preparation + wait
        per_packet = n_groups
        if cycle is not None:
            per_packet = 1
            while (
                per_packet < n_groups
                and packet_span(per_packet + 1, prepared, body, share) <= cycle + 1e-9
            ):
                per_packet += 1
        return prepared, pp.make_slice_packets(n_groups, per_packet)

    wait = 0.0
    prepared, packets = layout(wait)
    if inversion_to_excitation is None:
        return wait, prepared, packets
    for _ in range(INVERSION_WAIT_ITERATIONS):
        largest = max(map(len, packets))
        sharing = min(share, largest)
        period = max(
            prepared + sharing * body,
            (cycle or 0.0) / math.ceil(largest / share),
        )
        settled = pp.round_to_raster(
            max(
                sequences.fat_null_inversion_time(period)
                - inversion_to_excitation
                - (sharing - 1) / 2 * body,
                0.0,
            ),
            raster,
        )
        if settled == wait:
            break
        wait = settled
        prepared, packets = layout(wait)
    return wait, prepared, packets


def fleet_lines(n: int, extent: int, shots: int) -> range:
    """Return the lines of a FLEET calibration: ``extent`` about the centre, rounded up to whole shots.

    Each shot reads at least two lines, so the shot holding the centre line
    echoes it within its train.

    Parameters
    ----------
    n : int
        Phase-encode lines across the full field of view.
    extent : int
        Lines asked of the calibration.
    shots : int
        Interleaved shots that share them.

    Returns
    -------
    range
        Consecutive lines, as many as ``shots`` share evenly, at least two
        each, and ``n`` holds.
    """
    count = min(max(math.ceil(extent / shots), 2) * shots, n - n % shots)
    low = min(max(n // 2 - count // 2, 0), n - count)
    return range(low, low + count)


def fleet_train(
    system: pp.Opts,
    rf,
    gz,
    gz_reph,
    epi,
    lines: range,
    shots: int,
    **arguments,
):
    """Return a FLEET calibration train over ``lines``: ``epi``'s read lobe and blip window, at its shortest echo time.

    Shot ``s`` reads ``lines[s::shots]``, a step of ``shots`` lines, and is
    delayed by ``esp / shots``, so the echo time grows across the lines as it
    does across the lines of the imaging and the calibration is distorted as
    the imaging is. The echo time is the shortest the train admits: the
    phase an off-resonance accrues by the imaging echo time at 7T wraps
    within one calibration voxel near air-tissue interfaces, and coil maps
    fitted to that calibration take on its structure. ``arguments`` are those
    of the imaging train: matrix, field of view, navigator, sampling and
    spoiling.

    Raises
    ------
    ValueError
        If its echo spacing is not ``epi``'s.
    """
    n_y = arguments["matrix"][1]
    common = dict(
        arguments,
        order=np.arange(len(lines) // shots) * shots,
        te_line=(n_y // 2 - lines[0]) / shots,
        echo_shifts=shots,
        blip_span=epi.blip_span,
    )
    train = sequences.EpiReadout2D(system, rf, gz, gz_reph, **dict(common, te=None))
    if abs(train.esp - epi.esp) > 1e-9:
        raise ValueError(
            f"the FLEET calibration's echo spacing {train.esp * 1e3:.3f} ms is not "
            f"the imaging's {epi.esp * 1e3:.3f} ms"
        )
    return train


def spin_echo_timing(system, exc, refocus, make_train, te, b_value):
    """Return the timing of a spin-echo EPI shot and its diffusion lobes.

    The shot plays the excitation and its rephaser, the first diffusion lobe,
    a wait, the refocusing pulse between its crushers, the second lobe and
    the train. Each half of the echo time holds one lobe; the lobes are
    lengthened by ``DIFFUSION_LOBE_STEP`` at ``system.max_grad`` until they
    reach ``b_value``, and the echo time is the shortest the longer half
    admits unless ``te`` is given.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    exc : SpatialSelectiveExcitation
        The 90 degree excitation.
    refocus : SpatialSelectiveRefocusing
        The refocusing pulse and its crushers.
    make_train : callable
        Returns the train opened by the refocusing pulse at a given echo time
        from that pulse (s), ``None`` for the shortest.
    te : float | None
        Echo time (s); ``None`` is the shortest.
    b_value : float | None
        b-value (s/mm^2) of the lobes; ``None`` plays no lobes.

    Returns
    -------
    types.SimpleNamespace
        ``train``, ``echo_time`` (s), ``wait_half`` (the excitation half's
        wait, or None), ``lobes`` (the lobe at ``system.max_grad`` on x, y
        and z, or None), ``lobe_duration`` (s), ``b_value`` (s/mm^2, that of
        the lobes at full amplitude) and ``excitation_half`` (s, from the
        excitation's start to the refocusing block).

    Raises
    ------
    ValueError
        If ``te`` is shorter than either half admits, or the lobes cannot
        reach ``b_value`` within it.
    """
    import types

    raster = system.block_duration_raster
    exc_tail = float(exc.seq.duration()[0]) - float(exc.rf.delay + exc.rf.center)
    refocus_block = pp.calc_duration(refocus.rf_ref, refocus.gz)
    refocus_centre = float(refocus.rf_ref.delay + refocus.rf_ref.center)
    probe = make_train(None)

    def lobe(duration, channel="x"):
        return pp.make_trapezoid(
            channel=channel,
            amplitude=system.max_grad,
            duration=duration,
            system=system,
        )

    def halves(duration, half=None):
        excitation = exc_tail + duration + refocus_centre
        readout = float(probe.echo_time) + duration
        shortest = max(excitation, readout)
        if half is None:
            half = shortest
        if half < shortest - 1e-9:
            return None
        return half, pp.round_to_raster(half - excitation, raster)

    def search(half):
        """Return the shortest lobe that reaches ``b_value`` at ``half``, with its b-value."""
        duration, reached = 0.0, 0.0
        if b_value is None:
            return (duration, reached) if halves(duration, half) else None
        rise = system.max_grad / system.max_slew
        duration = pp.round_to_raster(2 * rise + DIFFUSION_LOBE_STEP, raster)
        while True:
            timing = halves(duration, half)
            if timing is None:
                return None
            reached = sequences.diffusion_pair_b_value(
                lobe(duration), timing[1] + refocus_block, system.grad_raster_time
            )
            if reached >= b_value:
                return duration, reached
            duration = pp.round_to_raster(duration + DIFFUSION_LOBE_STEP, raster)

    shortest = search(None)
    shortest_half = halves(shortest[0])[0]
    if te is not None and te / 2 < shortest_half - 1e-9:
        raise ValueError(
            f"TE {te * 1e3:.2f} ms is shorter than the spin echo admits; "
            f"the minimum is {2 * shortest_half * 1e3:.2f} ms"
        )
    duration, reached = shortest if te is None else search(te / 2)
    half, wait = halves(duration, None if te is None else te / 2)
    train = make_train(half - duration)
    echo_time = (
        exc_tail + duration + wait + refocus_centre + float(train.echo_time) + duration
    )
    lobes = None
    if b_value is not None:
        lobes = tuple(lobe(duration, channel) for channel in "xyz")
    return types.SimpleNamespace(
        train=train,
        echo_time=echo_time,
        wait_half=pp.make_delay(wait) if wait > 0 else None,
        lobes=lobes,
        lobe_duration=duration,
        b_value=reached,
        excitation_half=float(exc.seq.duration()[0]) + duration + wait,
    )


NAME = "epi_2d"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
#: SLR design of the selective pulses. The selection amplitude, which slice
#: offsets are converted against, is the pulse's measured bandwidth over the
#: thickness.
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
#: Dephasing of each crusher around the refocusing pulse of a spin echo, in
#: cycles across the slice.
CRUSHER_CYCLES = 4.0
#: Step (s) by which the diffusion lobes are lengthened until they reach the
#: b-value.
DIFFUSION_LOBE_STEP = 0.2e-3
#: Centre lines read without blips at the start of every shot when
#: ``navigator_lines`` asks for a navigator.
NAVIGATOR_LINES = 3
#: Counter holding each train line's position in its train, from zero, which
#: matches an imaging line to the reference line of the same echo.
ECHO_COUNTER = "USER0"
#: Dephasing left on the readout axis at the end of each shot, in cycles
#: across one voxel.
SPOILING_CYCLES = 4.0

#: Quadratic RF-spoiling increment of the fat saturation and of every
#: gradient-echo excitation (degrees). The readout dephasing alone leaves a
#: slice repeated at a TR near CSF's T2 in a gradient-echo steady state whose
#: coherent pathways brighten CSF over a spoiled gradient echo.
RF_SPOIL_INCREMENT_DEG = 117.0

#: Digital output marking every volume under ``volume_output``, and how
#: long it lasts (s); it never outlasts the excitation block it rides.
OUTPUT_CHANNEL = "ext1"
OUTPUT_DURATION = 1e-3
#: Flip angle of the gradient-echo calibration (degrees), whatever the
#: imaging flip. Its lines follow one another at its shortest TR, from relaxed
#: magnetization: at an imaging flip such as 70 degrees the signal falls
#: within a few lines to a hundredth of the first line's, and each line's RF
#: alone can exceed the SAR limit. Near the Ernst angle of that TR, ten degrees
#: keeps most of the first line's signal across the calibration region and
#: plays a fiftieth of a 70 degree pulse's RF power. The calibration measures
#: coil sensitivities, which do not depend on the contrast.
CALIBRATION_FLIP_DEG = 10.0


class Calibration(str, Enum):
    """Calibrations the scan opens with."""

    FLEET = "fleet"
    GRE = "gre"


#: Non-acquiring shots that open the FLEET calibration of each slice, so its
#: first acquiring shot does not read relaxed magnetization.
FLEET_DUMMY_SHOTS = 1
#: Largest fat-nulling flip (degrees) of the calibration's fat saturation; a
#: calibration shot too short for a null at this flip waits until it allows one.
CALIBRATION_FAT_NULL_FLIP_DEG = 120.0

#: Passband (ppm) of the fat saturation at which its time-bandwidth product is
#: ``FAT_SAT_TIME_BW_PRODUCT``; another band scales the product, which keeps
#: the pulse's length.
FAT_SAT_BANDWIDTH_PPM = 2.0
FAT_SAT_TIME_BW_PRODUCT = 2.0
#: T1 of fat (s), for the wait that nulls it after the calibration's saturation.
FAT_T1_S = 0.37

#: Passes of the search for the wait after a fat inversion, whose null time
#: depends on the shot duration the wait lengthens.
INVERSION_WAIT_ITERATIONS = 20


class _Wait:
    """A delay played as a preparation module: one block, nothing to spoil."""

    def __init__(self, duration: float) -> None:
        self.duration = duration
        self.blocks = [(pp.make_delay(duration),)]


#: ``SET`` of the forward and of the reversed volume of the field pair, apart
#: from those of the scan and its reversed reference.
FIELD_PAIR_SETS = (2, 3)
#: ``SET`` of the single-band reference of a multiband scan.
SBREF_SETS = (4, 5)
#: In-plane voxel size (m) of the field pair, which is fully sampled at its
#: shortest echo time whatever the scan's resolution.
FIELD_PAIR_VOXEL = 2.0e-3


def epi2d(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 220e-3,
    fov_y: float = 220e-3,
    n_x: int = 128,
    n_y: int = 128,
    n_slices: int = 1,
    slice_thickness: float = 5e-3,
    slice_spacing: float = 0.0,
    flip_angle_deg: float = 70.0,
    te: float | None = None,
    tr: float | None = None,
    n_frames: int = 1,
    readout_bandwidth_hz: float = 500e3,
    ry: int = 1,
    partial_fourier_y: float = 1.0,
    n_shots: int = 1,
    multiband: int = 1,
    fat_saturation: bool = False,
    fat_saturation_bandwidth_ppm: float = 2.0,
    fat_inversion: bool = False,
    fat_inversion_shots: int = 2,
    n_dummy: int | None = None,
    readout_oversampling: float = 1.0,
    n_acs_y: int = 24,
    calibration: str = "fleet",
    volume_output: bool = False,
    phase_reference: bool = False,
    navigator_lines: int | None = None,
    spin_echo: bool = False,
    diffusion_directions: int = 0,
    b_value: float = 1.0e9,
    diffusion_b0: int = 1,
    diffusion_reverse_b0: bool = False,
    field_pair: bool = True,
    field_pair_tr: float | None = None,
    field_pair_n_x: int | None = None,
    field_pair_n_y: int | None = None,
    field_pair_spin_echo: bool = True,
    sbref: bool = True,
    ti: float | None = None,
    inversion_slab: float = 2.0,
    fleet_reversed: bool = False,
    fleet_dummy_shots: int = FLEET_DUMMY_SHOTS,
    fleet_flip_angle_deg: float = CALIBRATION_FLIP_DEG,
    external_phase_reference: bool = False,
) -> list[pp.Sequence]:
    """Multi-slice 2D gradient-echo or spin-echo EPI, optionally segmented, multiband or diffusion-weighted.

    With ``spin_echo``, a 90-degree excitation and slice-selective refocusing
    pulse between crushers form a spin echo at ``te``, when the centre line is
    acquired. With ``diffusion_directions``, identical trapezoidal diffusion
    gradients flank the refocusing pulse (Stejskal and Tanner, J Chem Phys 1965,
    doi:10.1063/1.1695690). Their duration is increased at ``system.max_grad``
    until the requested ``b_value`` is reached. The scan acquires
    ``diffusion_b0`` volumes at b = 0, followed by one volume per direction from
    :func:`~pypulseqpp.io.uniform_directions`, in the logical frame. The
    direction table is stored in the sequence file and repeated ``n_frames``
    times. FLEET and gradient-echo calibration use gradient echoes even for
    spin-echo imaging.

    For ``phase_reference``, the final dummy shot of each slice (or its FLEET
    dummy shot) provides the odd/even phase-correction reference. The reference
    uses the corresponding echo train with phase-encoding prewinders, blips and
    rewinders set to zero, and acquires its echoes (``PHASECORR``).
    ``ECHO_COUNTER`` identifies corresponding echoes in imaging and reference
    trains. Without dummy shots, one cycle of dummy shots is added for the
    reference. Optional ``navigator_lines`` are acquired without phase-encoding
    blips (``NAV``) after an initial unsampled readout lobe for settling.
    ``REV`` records readout polarity. The trains use ramp sampling, with
    phase-encoding blips on the readout ramps. Segmented shots occupy
    interleaved phase-encoding lattices, with fractional echo-spacing offsets
    for a smooth variation in echo time across k-space; ``te`` specifies TE at
    the centre line.

    Slices or multiband slice groups are excited once per shot in packets, with
    even groups first. With one frame, slice groups that do not fit within one
    TR are distributed round-robin among packets. A time series requires all
    groups to fit within one packet. Multiband excitation transmits to
    ``multiband`` slices simultaneously, with blipped-CAIPI slice encoding
    labelled ``PAR``.

    The central ``n_acs_y`` calibration lines (``REF``) are acquired at
    ``CALIBRATION_FLIP_DEG`` with single-band excitation before imaging, for a
    single estimate of coil sensitivities for the volume. FLEET calibration
    (Polimeni et al., Magn Reson Med 2016, doi:10.1002/mrm.25628) acquires these
    lines in ``n_shots * ry`` interleaved EPI shots, using the imaging readout
    gradient, navigator and blips. Matching the phase-encoding step per echo
    spacing gives matching distortion, at the minimum achievable echo time. Each
    slice's shots follow ``FLEET_DUMMY_SHOTS`` unsampled shots, using forward
    phase encoding (``SET = 0``). Gradient-echo calibration acquires one line
    per excitation without EPI distortion. A linked reference volume with
    reversed phase encoding (``SET = 1``) follows for distortion correction.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, capped at the module's ``MAX_GRAD`` (80 mT/m) and ``MAX_SLEW``
        (200 T/m/s). ``None`` uses ``pypulseqpp.Opts()``.
    fov_x, fov_y : float, default=0.22
        Field of view along the readout and phase-encoding axes (m).
    n_x : int, default=128
        Readout matrix size.
    n_y : int, default=128
        Phase-encode matrix size.
    n_slices : int, default=1
        Number of slices.
    slice_thickness : float, default=0.005
        Slice thickness (m).
    slice_spacing : float, default=0.0
        Gap between adjacent slices (m); zero is contiguous.
    flip_angle_deg : float, default=70.0
        Excitation flip angle (degrees) of the imaging and the reference; the
        calibration plays ``CALIBRATION_FLIP_DEG``.
    te : float | None, default=None
        Echo time of the centre line (s). ``None`` is as short as the
        train, and its navigator lines when there are any, admit.
    tr : float | None, default=None
        Volume repetition time (s): every shot of every slice. ``None`` selects the minimum TR with all slices in one packet.
    n_frames : int, default=1
        Volumes in the time series, each carrying its ``REP`` counter.
    readout_bandwidth_hz : float, default=500000.0
        Requested receiver bandwidth (Hz).
    ry : int, default=1
        Phase-encode undersampling: one line in every ``ry`` is read, the
        centre line among them.
    partial_fourier_y : float, default=1.0
        Fraction of the phase-encode extent read, in ``[0.5, 1]``.
    n_shots : int, default=1
        Interleaved shots each volume's phase encode is split into.
    multiband : int, default=1
        Slices excited at once. It must divide ``n_slices``.
    fat_saturation : bool, default=False
        Saturate fat before every shot at
        :func:`~pypulseqpp.sequences.fat_null_flip_deg`.
    fat_saturation_bandwidth_ppm : float, default=2.0
        Passband of the fat saturation (ppm).
    fat_inversion : bool, default=False
        Invert fat with SPAIR before every shot and wait for its null; not with
        ``fat_saturation``.
    fat_inversion_shots : int, default=2
        Consecutive shots of a packet that share one fat inversion, their excitations
        centred on the time fat crosses zero.
    n_dummy : int | None, default=None
        Non-acquiring volumes before a time series; with one frame, non-acquiring shots
        per slice before each packet.
    readout_oversampling : float, default=1.0
        Minimum EPI readout oversampling factor, at least one. Additional
        samples preserve the requested dwell under the gradient limits.
    n_acs_y : int, default=24
        Phase-encode lines of the calibration; FLEET rounds them up to a
        whole number of lines per shot.
    calibration : {'fleet', 'gre'}, default='fleet'
        The calibration: FLEET, segmented EPI at the imaging train's echo spacing, or a
        gradient echo per line.
    volume_output : bool, default=False
        Play a digital output on ``OUTPUT_CHANNEL`` at the first
        excitation of every volume, dummy volumes included.
    phase_reference : bool, default=False
        Acquire a blip-free reference train in a dummy shot of each slice, for
        odd/even phase correction.
    navigator_lines : int | None, default=None
        Centre lines read without blips at the start of every shot, for odd/even phase
        correction.
    spin_echo : bool, default=False
        Refocus the echo with a slice-selective 180 degree pulse; the
        excitation is then 90 degrees, whatever ``flip_angle_deg``.
    diffusion_directions : int, default=0
        Count of diffusion-encoding directions; 0 plays no diffusion
        weighting. It needs ``spin_echo``.
    b_value : float, default=1000000000.0
        b-value (s/m^2) of each diffusion-encoding direction.
    diffusion_b0 : int, default=1
        Count of b = 0 volumes played before the directions.
    diffusion_reverse_b0 : bool, default=False
        Append one matched reverse-phase-encode b = 0 volume to each diffusion
        frame, with the same TE, TR, readout and excitation history. Its
        repetition index is recorded in ``ReverseB0Repetitions`` and its data use
        the reversed ``SET``. Use reversed FLEET for its parallel imaging;
        this does not disable a separately requested field pair.
    field_pair : bool, default=True
        Play forward and reversed phase-encode volumes for the field map, as
        ``SET`` 2 and 3.
    field_pair_tr : float or None, default=None
        Repetition time (s) of the field pair; ``None`` plays it at its shortest.
    field_pair_n_x, field_pair_n_y : int or None, default=None
        Matrix of the field pair over the scan's field of view; ``None`` is the even
        size nearest a ``FIELD_PAIR_VOXEL`` voxel, at most the scan's.
    field_pair_spin_echo : bool, default=True
        Refocus the field pair with a slice-selective 180 degree pulse, stated
        as ``FieldPairSpinEcho``.
    sbref : bool, default=True
        Under ``multiband``, play a single-band reference volume for coil maps, as
        ``SET = 4``.

    ti : float or None, default=None
        Slice-selective inversion time (s), from the inversion RF centre to
        the excitation RF centre, for single-band, single-shot gradient echo.
        Inversions of later slices are interleaved with earlier shots.
    inversion_slab : float, default=2.0
        Inverted slab thickness, in units of the excited slice thickness.
    fleet_reversed : bool, default=False
        Acquire an additional, separate FLEET calibration with reversed phase encoding.
    fleet_dummy_shots : int, default=1
        Unacquired shots before each slice's FLEET calibration.
    fleet_flip_angle_deg : float, default=10.0
        FLEET excitation flip angle, in degrees.
    external_phase_reference : bool, default=False
        Label the echo positions for odd/even phase correction using a
        separately acquired matched reference; do not acquire a local
        phase-reference train. The reconstruction must supply that reference.
        Sets the ``ExternalPhaseReference`` sequence definition.

    Returns
    -------
    list of pypulseqpp.Sequence
        The designed sequences in play order: calibration, reference, field pair,
        SBRef, then the scan.

    Raises
    ------
    ValueError
        If ``partial_fourier_y`` is outside ``[0.5, 1]``, ``calibration`` is
        unknown, a count is below one, ``multiband`` does not divide
        ``n_slices``, the shots cannot
        share the lines, the TE is shorter than the train admits, or the TR
        cannot hold one slice, or every slice when ``n_frames`` is above
        one.

    Notes
    -----
    ``partial_fourier_y``: truncates the lines before the centre, which shortens the
    minimum TE.

    ``fat_saturation_bandwidth_ppm``: the pulse keeps the length of the default band, so
    a wider band raises the time-bandwidth product with it and saturates fully over more
    of the band: 3 ppm saturates fat moved 1 ppm either way by the head's field, and
    partly saturates water more than about 1.5 ppm below its peak.

    ``fat_inversion_shots``: one inversion a shot nulls fat at every excitation; two
    halve the inversions and the wait, and leave fat a few percent from zero.

    ``n_dummy``: ``None`` plays as many as bring the steady state within 1 %
    (:func:`~pypulseqpp.sequences.steady_state_dummies`).

    ``navigator_lines``: ``None`` is ``NAVIGATOR_LINES`` without ``phase_reference`` and
    none with it.

    ``field_pair_tr``: a TR longer than the scan's lets its refocusing pulses fit a SAR
    limit the scan meets.

    ``fat_saturation``: that flip leaves fat at zero when the shot's excitation comes.

    ``fat_inversion``: the spectrally selective adiabatic pulse holds the suppression
    where B1+ falls to about half its nominal value, at the cost of the wait and of the
    pulse's RF energy.

    ``field_pair``: the pair is single-band, fully sampled at ``FIELD_PAIR_VOXEL`` in
    plane and at its shortest echo time. The two volumes are displaced in opposite
    directions by the susceptibility field, and the reconstruction estimates the
    displacement field of the scan from them. Their ``ry * n_shots`` interleaved shots
    step as many lines per echo as an imaging shot. Each volume states its geometry to
    the reconstruction (``FieldPairMatrix``, ``FieldPairFOV``, ``FieldPairEchoTime``,
    ``FieldPairEchoSpacing`` and ``FieldPairLineStep``, the lines between successive
    echoes), and the scan states its own (``TrainEchoSpacing`` and ``TrainLineStep``),
    to which the reconstruction rescales the pair's displacement field.

    ``field_pair_spin_echo``: as the HCP reversed-phase-encode pair of Glasser et al.,
    NeuroImage 2013, doi:10.1016/j.neuroimage.2013.04.127: its signal is not lost to
    intravoxel dephasing near air cavities, so the displacement field is fitted there
    too. A spin-echo scan plays a spin-echo pair whatever this says.

    ``sbref``: the SBRef covers every slice with the scan's train, read lobe, sampling
    and echo time; the reconstruction draws each band's coil sensitivities from it.

    Return value: the ``reference`` follows a gradient-echo
    calibration. ``io.write`` writes them as files linked through ``NextSequence``; the
    scan is the main sequence.


    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> *prescans, seq = sequences.epi2D_sequence(n_x=32, n_y=16, n_dummy=0)
    >>> [prescan.definitions["Name"] for prescan in prescans]
    ['epi_2d_calibration', 'epi_2d_field_forward', 'epi_2d_field_reversed']
    >>> seq.check_timing()[0]
    True
    >>> seq.definitions["EPIFactor"], seq.definitions["Name"]
    ([16.0], 'epi_2d')
    """
    protocol = {
        "fov_x": fov_x,
        "fov_y": fov_y,
        "n_x": n_x,
        "n_y": n_y,
        "n_slices": n_slices,
        "slice_thickness": slice_thickness,
        "slice_spacing": slice_spacing,
        "flip_angle_deg": flip_angle_deg,
        "te": te,
        "tr": tr,
        "n_frames": n_frames,
        "readout_bandwidth_hz": readout_bandwidth_hz,
        "ry": ry,
        "partial_fourier_y": partial_fourier_y,
        "n_shots": n_shots,
        "multiband": multiband,
        "fat_saturation": fat_saturation,
        "fat_saturation_bandwidth_ppm": fat_saturation_bandwidth_ppm,
        "fat_inversion": fat_inversion,
        "fat_inversion_shots": fat_inversion_shots,
        "n_dummy": n_dummy,
        "readout_oversampling": readout_oversampling,
        "n_acs_y": n_acs_y,
        "calibration": calibration,
        "volume_output": volume_output,
        "phase_reference": phase_reference,
        "navigator_lines": navigator_lines,
        "spin_echo": spin_echo,
        "diffusion_directions": diffusion_directions,
        "b_value": b_value,
        "diffusion_b0": diffusion_b0,
        "diffusion_reverse_b0": diffusion_reverse_b0,
        "ti": ti,
        "inversion_slab": inversion_slab,
        "fleet_reversed": fleet_reversed,
        "fleet_dummy_shots": fleet_dummy_shots,
        "fleet_flip_angle_deg": fleet_flip_angle_deg,
        "external_phase_reference": external_phase_reference,
    }
    scan_train: dict = {}
    *prescans, seq = _designed(
        system, **protocol, encode_sets=(0, 1), scan_train=scan_train
    )
    epi_te = float(np.atleast_1d(seq.definitions["TE"])[0])
    chain = list(prescans)
    if field_pair:
        pair_n_x = _pair_matrix(n_x, fov_x, field_pair_n_x)
        pair_n_y = _pair_matrix(n_y, fov_y, field_pair_n_y)
        pair_shots = ry * n_shots
        pair_spin_echo = spin_echo or field_pair_spin_echo
        pair_protocol = dict(protocol)
        pair_protocol.update(
            n_x=pair_n_x,
            n_y=pair_n_y,
            ry=1,
            partial_fourier_y=1.0,
            n_shots=pair_shots,
            multiband=1,
            n_acs_y=min(n_acs_y, pair_n_y),
            calibration="gre",
            te=None,
            tr=field_pair_tr,
            spin_echo=pair_spin_echo,
            n_frames=1,
            diffusion_directions=0,
            diffusion_reverse_b0=False,
            volume_output=False,
            ti=None,
            external_phase_reference=False,
            phase_reference=phase_reference or external_phase_reference,
        )
        *_, reversed_volume, forward_volume = _designed(
            system, **pair_protocol, encode_sets=FIELD_PAIR_SETS
        )
        forward_volume.set_definition(key="Name", value=f"{NAME}_field_forward")
        reversed_volume.set_definition(key="Name", value=f"{NAME}_field_reversed")
        navigator = _pair_navigator(forward_volume.definitions)
        for volume in (forward_volume, reversed_volume):
            definitions = volume.definitions
            _state_for_recon(
                volume,
                FieldPairMatrix=list(definitions["Matrix"]),
                FieldPairFOV=list(definitions["FOV"]),
                FieldPairEchoTime=float(np.atleast_1d(definitions["TE"])[0]),
                FieldPairEchoSpacing=float(
                    np.atleast_1d(definitions["EchoSpacing"])[0]
                ),
                FieldPairLineStep=pair_shots,
                FieldPairSpinEcho=int(pair_spin_echo),
                **navigator,
            )
        chain += [forward_volume, reversed_volume]
        _state_for_recon(
            seq,
            TrainEchoSpacing=float(np.atleast_1d(seq.definitions["EchoSpacing"])[0]),
            TrainLineStep=ry * n_shots,
        )
    if sbref and multiband > 1:
        sbref_protocol = dict(protocol)
        sbref_protocol.update(
            te=epi_te,
            multiband=1,
            n_frames=1,
            diffusion_directions=0,
            diffusion_reverse_b0=False,
            volume_output=False,
        )
        *_, reference = _designed(
            system,
            **sbref_protocol,
            encode_sets=SBREF_SETS,
            blip_span=scan_train["blip_span"],
        )
        reference.set_definition(key="Name", value=f"{NAME}_sbref")
        chain.append(reference)
    return [*chain, seq]


def _pair_matrix(n: int, fov: float, prescribed: int | None) -> int:
    """Return the field pair's matrix size along one axis: ``prescribed``, or the even size nearest ``FIELD_PAIR_VOXEL`` over ``fov``, at most the scan's ``n``."""
    if prescribed is not None:
        return int(prescribed)
    return min(n, max(2 * round(fov / FIELD_PAIR_VOXEL / 2), 2))


def _pair_navigator(definitions: dict) -> dict:
    """Return ``FieldPairNavigatorEchoTime`` from the forward field-pair volume's ``NavigatorEchoTime``, which both polarities share; empty without a navigator."""
    if "NavigatorEchoTime" not in definitions:
        return {}
    navigator = float(np.atleast_1d(definitions["NavigatorEchoTime"])[0])
    return {"FieldPairNavigatorEchoTime": navigator}


def _state_for_recon(seq: pp.Sequence, **definitions) -> None:
    """Set ``definitions`` on ``seq`` and list them in its ``ReconParameters``, which the reconstruction reads."""
    names = seq.definitions.get("ReconParameters", [])
    names = names.split() if isinstance(names, str) else [str(n) for n in names]
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="ReconParameters", value=" ".join(dict.fromkeys([*names, *definitions]))
    )


def _designed(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 220e-3,
    fov_y: float = 220e-3,
    n_x: int = 128,
    n_y: int = 128,
    n_slices: int = 1,
    slice_thickness: float = 5e-3,
    slice_spacing: float = 0.0,
    flip_angle_deg: float = 70.0,
    te: float | None = None,
    tr: float | None = None,
    n_frames: int = 1,
    readout_bandwidth_hz: float = 500e3,
    ry: int = 1,
    partial_fourier_y: float = 1.0,
    n_shots: int = 1,
    multiband: int = 1,
    fat_saturation: bool = False,
    fat_saturation_bandwidth_ppm: float = 2.0,
    fat_inversion: bool = False,
    fat_inversion_shots: int = 2,
    n_dummy: int | None = None,
    readout_oversampling: float = 1.0,
    n_acs_y: int = 24,
    calibration: str = "fleet",
    volume_output: bool = False,
    phase_reference: bool = False,
    navigator_lines: int | None = None,
    spin_echo: bool = False,
    diffusion_directions: int = 0,
    b_value: float = 1.0e9,
    diffusion_b0: int = 1,
    diffusion_reverse_b0: bool = False,
    ti: float | None = None,
    inversion_slab: float = 2.0,
    fleet_reversed: bool = False,
    fleet_dummy_shots: int = FLEET_DUMMY_SHOTS,
    fleet_flip_angle_deg: float = CALIBRATION_FLIP_DEG,
    external_phase_reference: bool = False,
    encode_sets: tuple[int, int],
    blip_span: float | None = None,
    scan_train: dict | None = None,
) -> list[pp.Sequence]:
    """Design :func:`epi2d` without its field pair and SBRef, its forward phase encodes labelled ``SET = encode_sets[0]`` and its reversed ones ``SET = encode_sets[1]``.

    ``blip_span`` (s) sets the trains' blip window, and so their read lobe, to
    another train's. ``scan_train``, when given, receives the imaging train's
    ``blip_span``.
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    if phase_reference and external_phase_reference:
        raise ValueError("choose a local or external phase reference, not both")
    echo_counter = phase_reference or external_phase_reference
    if navigator_lines is None:
        navigator_lines = 0 if echo_counter else NAVIGATOR_LINES
    if fleet_dummy_shots < 0:
        raise ValueError("fleet_dummy_shots must be nonnegative")
    if not 0 < fleet_flip_angle_deg <= 90:
        raise ValueError("fleet_flip_angle_deg must lie in (0, 90]")
    if (
        phase_reference
        and fleet_dummy_shots == 0
        and calibration == "fleet"
        and n_acs_y
    ):
        raise ValueError("local FLEET phase reference needs one dummy shot")
    if ti is not None and (
        ti <= 0 or multiband != 1 or n_shots != 1 or spin_echo or fat_inversion
    ):
        raise ValueError(
            "slice inversion needs positive TI, single-band single-shot gradient echo, and no fat inversion"
        )
    if ti is not None and inversion_slab <= 0:
        raise ValueError("inversion_slab must be positive")
    if not 0.5 <= partial_fourier_y <= 1.0:
        raise ValueError(
            f"partial_fourier_y must lie in [0.5, 1], got {partial_fourier_y}"
        )
    if calibration not in tuple(Calibration):
        raise ValueError(
            f"calibration must be one of {[member.value for member in Calibration]}, got {calibration!r}"
        )
    for name, count in (
        ("ry", ry),
        ("n_shots", n_shots),
        ("multiband", multiband),
        ("n_frames", n_frames),
    ):
        if count < 1:
            raise ValueError(f"{name} must be at least 1, got {count}")
    if n_slices % multiband:
        raise ValueError(
            f"the slice count {n_slices} is not a multiple of the multiband "
            f"factor {multiband}"
        )

    if diffusion_directions < 0 or diffusion_b0 < 0:
        raise ValueError(
            "diffusion_directions and diffusion_b0 count volumes and cannot be negative"
        )
    if diffusion_directions and not spin_echo:
        raise ValueError("diffusion weighting needs spin_echo")
    if diffusion_reverse_b0 and (not diffusion_directions or not diffusion_b0):
        raise ValueError("reverse b=0 needs a diffusion series with a forward b=0")
    if spin_echo and multiband > 1:
        raise ValueError("a spin echo is designed single-band; set multiband to 1")
    b_table = g_table = None
    if diffusion_directions:
        g_table = np.concatenate(
            [
                np.zeros((diffusion_b0, 3)),
                pp.io.uniform_directions(diffusion_directions),
            ]
        )
        if diffusion_reverse_b0:
            g_table = np.concatenate([g_table, np.zeros((1, 3))])
        b_table = np.where(np.any(g_table != 0, axis=1), b_value * 1e-6, 0.0)
    volumes = n_frames * (1 if b_table is None else len(b_table))

    fov = (fov_x, fov_y)
    raster = system.block_duration_raster
    slice_step = slice_thickness + slice_spacing
    positions = (np.arange(n_slices) - (n_slices - 1) / 2) * slice_step
    slab_thickness = n_slices * slice_step - slice_spacing

    single = sequences.SpatialSelectiveExcitation(
        system,
        flip_angle_deg,
        slice_thickness,
        duration_s=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
    )
    excited_thickness = single.slice_thickness
    slice_gap = slice_step - excited_thickness

    # Shot s reads lines start + (s + i * n_shots) * ry, and the centre line
    # is the c-th of the lattice: with the echo shifts, it is echoed at the
    # (c / n_shots)-th line of the unshifted train.
    start, etl = train_lines(n_y, ry, n_shots, partial_fourier_y)
    origins = [start + s * ry for s in range(n_shots)]
    train_arguments = {
        "te": te,
        "te_line": (n_y // 2 - start) // ry / n_shots,
        "navigator_lines": navigator_lines,
        "echo_shifts": n_shots,
        "oversampling": readout_oversampling,
        "readout_bandwidth_hz": readout_bandwidth_hz,
        "spoiling_cycles": SPOILING_CYCLES,
    }
    if blip_span is not None:
        train_arguments["blip_span"] = blip_span
    steps = np.arange(etl) * n_shots * ry
    n_groups = n_slices // multiband
    if multiband > 1:
        exc = sequences.SmsExcitation(
            system,
            flip_angle_deg,
            thickness_m=slice_thickness,
            slice_gap_m=n_groups * slice_step,
            n_bands=multiband,
            duration_s=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
        )
        # The rephaser folds onto the selection lobe, since the band phase
        # takes the z channel of the phase-encode prewinder.
        gz = pp.concatenate_gradients(exc.gz, exc.gz_reph, system=system)
        # The band axis is a partition axis of multiband partitions, with
        # its lattice anchored on the centre band like the lines are.
        shift = pp.calc_caipi_shift(ry, multiband)
        trains = {}
        shot_trains = []
        for s in range(n_shots):
            lines = start + (s + np.arange(etl) * n_shots) * ry
            bands = (multiband // 2 + shift * ((lines - n_y // 2) // ry)) % multiband
            key = tuple(bands)
            if key not in trains:
                trains[key] = sequences.EpiReadout3D(
                    system,
                    exc.rf,
                    gz,
                    **train_arguments,
                    order=np.column_stack((steps, bands)),
                    fov=(fov_x, fov_y, multiband * n_groups * slice_step),
                    matrix=(n_x, n_y, multiband),
                    labels=("LIN", "PAR"),
                )
            shot_trains.append(trains[key])
        selection_amplitude = float(exc.gz.amplitude)
        # The pulse places its bands at band_positions_m from the slice its
        # frequency offset selects, which is not their mean for an even band
        # count: the offset aims that mean at the group's centre.
        lead = float(np.mean(exc.band_positions_m))
        centers = [
            (g - (n_slices - 1) / 2 + (multiband - 1) / 2 * n_groups) * slice_step
            - lead
            for g in range(n_groups)
        ]
        group_centres = [c + lead for c in centers]
        partition_fov = multiband * n_groups * slice_step
    elif spin_echo:
        exc = sequences.SpatialSelectiveExcitation(
            system,
            90.0,
            slice_thickness,
            duration_s=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
        )
        refocus = sequences.SpatialSelectiveRefocusing(
            system,
            slice_thickness,
            duration_s=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
            spoiling_cycles=CRUSHER_CYCLES,
        )

        def make_train(half):
            arguments = dict(train_arguments)
            arguments["te"] = half
            return sequences.EpiReadout2D(
                system,
                refocus.rf_ref,
                refocus.gz,
                **arguments,
                order=steps,
                fov=fov,
                matrix=(n_x, n_y),
                labels=("LIN",),
            )

        diffusion_b_value = None if b_table is None else b_value * 1e-6
        echo = spin_echo_timing(system, exc, refocus, make_train, te, diffusion_b_value)
        shot_trains = [echo.train] * n_shots
        selection_amplitude = refocus.selection_amplitude
        centers = list(positions)
        group_centres = [0.0] * len(centers)
        partition_fov = 1.0
    else:
        readout = sequences.EpiReadout2D(
            system,
            single.rf,
            single.gz,
            single.gz_reph,
            **train_arguments,
            order=steps,
            fov=fov,
            matrix=(n_x, n_y),
            labels=("LIN",),
        )
        shot_trains = [readout] * n_shots
        selection_amplitude = single.selection_amplitude
        centers = list(positions)
        group_centres = [0.0] * len(centers)
        partition_fov = 1.0
    epi = shot_trains[0]
    echo_time = echo.echo_time if spin_echo else epi.echo_time
    # The excitation half of a spin echo and its second diffusion lobe play
    # around the train, which opens with the refocusing pulse.
    echo_extra = echo.excitation_half + echo.lobe_duration if spin_echo else 0.0
    excited = exc.rf if spin_echo else epi.rf

    if fat_saturation_bandwidth_ppm <= 0:
        raise ValueError("fat_saturation_bandwidth_ppm must be positive")
    fat_band = {
        "bandwidth_hz": 1e-6 * system.gamma * system.B0 * fat_saturation_bandwidth_ppm,
        "time_bw_product": FAT_SAT_TIME_BW_PRODUCT
        * fat_saturation_bandwidth_ppm
        / FAT_SAT_BANDWIDTH_PPM,
    }
    voxel_size = min(fov_x / n_x, fov_y / n_y, slice_thickness)
    fatsat = None
    if fat_saturation:
        fatsat = sequences.FatSaturation(
            pp.cap_system(system, max_slew=PREPARATION_MAX_SLEW),
            voxel_size_m=voxel_size,
            **fat_band,
        )

    if fat_saturation and fat_inversion:
        raise ValueError("fat is either saturated or inverted, not both")
    if fat_inversion_shots < 1:
        raise ValueError("fat_inversion_shots must be at least one")
    spair = None
    if fat_inversion:
        spair = sequences.FatInversion(
            pp.cap_system(system, max_slew=PREPARATION_MAX_SLEW),
            voxel_size_m=voxel_size,
        )
    share = fat_inversion_shots if spair is not None else 1
    inversion = (
        sequences.InversionPreparation(
            system,
            thickness_m=inversion_slab * slice_thickness,
            voxel_size_m=voxel_size,
        )
        if ti is not None
        else None
    )

    # A shot is the train and a closing delay of at least one raster, the
    # first of every ``share`` shots of a packet preceded by the fat
    # preparation; the last shot of a packet waits out the cycle. A cycle is
    # one shot of every slice of a packet, and a volume is n_shots cycles.
    prep = []
    if fatsat is not None:
        prep = [fatsat]
    elif spair is not None:
        prep = [spair]
    body = echo_extra + epi.duration + raster
    if inversion is not None:
        body += inversion.duration
    cycle = None if tr is None else tr / n_shots

    def span(n: int, prepared: float) -> float:
        return packet_span(n, prepared, body, share)

    inversion_to_excitation = None
    if spair is not None:
        inversion_to_excitation = (
            spair.duration - spair.center + float(excited.delay) + float(excited.center)
        )
    inversion_wait, prep_duration, packets = prepared_packets(
        n_groups,
        cycle,
        body,
        sum(module.duration for module in prep),
        raster,
        share=share,
        inversion_to_excitation=inversion_to_excitation,
    )
    if spair is not None and inversion_wait > 0:
        prep = [spair, _Wait(inversion_wait)]
    # What prepared_packets needs to lay out a volume of any slice count.
    inversion_definition = {}
    if spair is not None:
        inversion_definition = {
            "FatInversion": [spair.duration, inversion_to_excitation, share, body]
        }
    shot_duration = prep_duration + body
    if (volumes > 1 or inversion is not None) and len(packets) > 1:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms cannot hold the "
            f"{n_groups} excitations of a volume, {shot_duration * 1e3:.3f} ms each "
            f"per shot"
        )
    if cycle is None:
        cycle = span(max(map(len, packets)), prep_duration)
    if fatsat is not None:
        # The flip that leaves fat at zero when the train's excitation comes,
        # in the steady state of one saturation every shot. The pulse's
        # duration is its bandwidth's, so the timing stands.
        to_excitation = (
            fatsat.duration
            - fatsat.center
            + float(excited.delay)
            + float(excited.center)
        )
        fatsat = sequences.FatSaturation(
            pp.cap_system(system, max_slew=PREPARATION_MAX_SLEW),
            flip_angle_deg=sequences.fat_null_flip_deg(to_excitation, shot_duration),
            voxel_size_m=voxel_size,
            **fat_band,
        )
        prep = [fatsat]
    pads = {}
    packet_sizes = set()
    for packet in packets:
        packet_sizes.add(len(packet))
    for size in packet_sizes:
        pads[size] = (
            pp.round_to_raster(cycle - span(size, prep_duration), raster) + raster
        )
    if min(pads.values()) < raster:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{n_shots * shot_duration * 1e3:.3f} ms the shots of one slice take"
        )
    packet_time = {n: span(n, prep_duration) - raster + pad for n, pad in pads.items()}
    repetition_time = n_shots * max(packet_time.values())
    slots = {}
    if n_dummy is None:
        # A slice is excited once a cycle; a volume holds n_shots cycles.
        excitations = sequences.steady_state_dummies(
            cycle, 90.0 if spin_echo else flip_angle_deg
        )
        n_dummy = math.ceil(excitations / n_shots) if volumes > 1 else excitations
    dummy_cycles = n_dummy * (n_shots if volumes > 1 else 1)
    if phase_reference:
        # The reference plays in the last dummy cycle, so there is one.
        dummy_cycles = max(dummy_cycles, 1)
    output_pulse = pp.make_digital_output_pulse(
        OUTPUT_CHANNEL,
        duration=min(
            OUTPUT_DURATION,
            pp.calc_duration(excited, exc.gz if spin_echo else epi.gz),
        ),
        system=system,
    )

    # The calibration lines: centred, and a whole number per shot for FLEET.
    acs_shots = n_shots * ry if calibration == "fleet" else 1
    acs_lines = fleet_lines(n_y, n_acs_y, acs_shots)
    weak = None
    if acs_lines:
        # The single-band pulse's samples scaled to the calibration's flip
        # angle, a small-tip pulse's profile being its waveform's: one
        # waveform and one timing for both, with no second design.
        weak = pp.make_arbitrary_rf(
            signal=np.asarray(single.rf.signal)
            * (
                (
                    fleet_flip_angle_deg
                    if calibration == "fleet"
                    else CALIBRATION_FLIP_DEG
                )
                / flip_angle_deg
            ),
            flip_angle=0.0,
            no_signal_scaling=True,
            delay=single.rf.delay,
            dwell=float(single.rf.t[1] - single.rf.t[0]),
            system=system,
            use=single.rf.use,
            center=single.rf.center,
        )
    gre = acs = None
    if weak is not None and calibration == "gre":
        gre = sequences.LineReadout2D(
            system,
            weak,
            single.gz,
            single.gz_reph,
            fov=fov,
            matrix=(n_x, n_y),
            oversampling=readout_oversampling,
            readout_bandwidth_hz=readout_bandwidth_hz,
            spoiling_cycles=SPOILING_CYCLES,
            labels=("LIN",),
        )
    elif weak is not None:
        fleet_arguments = {}
        for key, value in train_arguments.items():
            if key not in ("te", "te_line", "echo_shifts"):
                fleet_arguments[key] = value
        acs = fleet_train(
            system,
            weak,
            single.gz,
            single.gz_reph,
            epi,
            acs_lines,
            acs_shots,
            **fleet_arguments,
            fov=fov,
            matrix=(n_x, n_y),
            labels=("LIN",),
        )

    saturations = itertools.count()

    def spoil_saturation(module) -> None:
        """Advance the RF-spoiling phase of a fat saturation before it plays.

        Identical saturations with identical spoilers every shot refocus their
        own stimulated echoes, which carry fat into the image; the quadratic
        phase keeps those pathways incoherent.
        """
        pulse = getattr(module, "rf_prep", None)
        if pulse is not None:
            n = next(saturations)
            pulse.phase_offset = math.radians(
                RF_SPOIL_INCREMENT_DEG * n * (n + 1) / 2 % 360.0
            )

    def calibration_prep(probe) -> tuple[list, float]:
        """Return the fat preparation of a calibration shot and the wait (s) that closes the shot.

        The calibration suppresses fat as the imaging does: coil maps fitted to
        a calibration whose scalp fat is displaced along the phase encode do
        not hold for water-only imaging data. ``probe`` adds one calibration
        shot to a sequence. The saturation nulls fat at the calibration's
        excitation; a shot too short for a null at
        ``CALIBRATION_FAT_NULL_FLIP_DEG`` waits until it allows one. A fat
        inversion waits after the pulse until fat crosses zero instead.
        """
        if spair is not None:
            shot = pp.Sequence(system)
            probe(shot)
            to_excitation = (
                spair.duration - spair.center + float(weak.delay) + float(weak.center)
            )
            wait = 0.0
            for _ in range(INVERSION_WAIT_ITERATIONS):
                period = spair.duration + wait + float(shot.duration()[0])
                settled = pp.round_to_raster(
                    max(sequences.fat_null_inversion_time(period) - to_excitation, 0.0),
                    raster,
                )
                if settled == wait:
                    break
                wait = settled
            return ([spair, _Wait(wait)] if wait > 0 else [spair]), 0.0
        if fatsat is None:
            return [], 0.0
        shot = pp.Sequence(system)
        probe(shot)
        delay = fatsat.duration - fatsat.center + float(weak.delay) + float(weak.center)
        period = fatsat.duration + float(shot.duration()[0])
        cosine = np.cos(np.deg2rad(CALIBRATION_FAT_NULL_FLIP_DEG))
        shortest = delay - FAT_T1_S * np.log(
            1.0 - (1.0 - np.exp(delay / FAT_T1_S)) / cosine
        )
        wait = pp.round_to_raster(max(shortest - period, 0.0), raster)
        flip = sequences.fat_null_flip_deg(delay, period + wait)
        prep = [
            sequences.FatSaturation(
                pp.cap_system(system, max_slew=PREPARATION_MAX_SLEW),
                flip_angle_deg=flip,
                voxel_size_m=voxel_size,
                **fat_band,
            )
        ]
        return prep, wait

    def define(seq: pp.Sequence, **definitions) -> None:
        # Every file of the chain places its slices, so a reconstruction reads
        # a prescan's geometry from the prescan, and each acquiring file states
        # the k-space centre line: one that did not was centred on the lines it
        # read, which partial Fourier leaves off centre.
        for key, value in {
            "FOV": [*fov, slab_thickness],
            "Matrix": [n_x, n_y, n_slices],
            "SlicePositions": positions.tolist(),
            "SliceThickness": excited_thickness,
            "SliceGap": slice_gap,
            **definitions,
        }.items():
            seq.set_definition(key=key, value=value)
        seq.set_definition(
            key="NumGainCalibrationReadouts",
            value=sequences.gain_calibration_readouts(seq),
        )

    def calibration_kernel(
        seq: pp.Sequence,
        labels: sequences.Labels,
        s: int,
        line: int,
        prep: list = (),
        wait: float = 0.0,
        phase: float = 0.0,
    ) -> None:
        """Add one single-band gradient echo of slice ``s`` at ``line``, between ``prep`` and a ``wait`` (s), excited and read at RF phase ``phase``."""
        gre.rf.freq_offset = single.selection_amplitude * positions[s]
        gre.rf.phase_offset = phase - 2 * np.pi * gre.rf.freq_offset * gre.rf.center
        gre.adc.phase_offset = phase
        gre.adc_labels.value = line
        ky = (line - n_y // 2) / (n_y / 2)
        for module in prep:
            spoil_saturation(module)
            for block in module.blocks:
                seq.add_block(*block)
        seq.add_block(gre.rf, gre.gz, *labels(REF=1, SLC=s))
        wait_te = getattr(gre, "wait_te", None)
        if wait_te is not None:
            seq.add_block(wait_te, gre.gz_reph)
            seq.add_block(gre.gx_pre, pp.scale_grad(gre.gy_pre, ky))
        else:
            seq.add_block(gre.gx_pre, pp.scale_grad(gre.gy_pre, ky), gre.gz_reph)
        seq.add_block(gre.gx, gre.adc, gre.adc_labels)
        seq.add_block(gre.gx_spoil, pp.scale_grad(gre.gy_rew, ky))
        if wait > 0:
            seq.add_block(pp.make_delay(wait))

    def calibrate() -> pp.Sequence:
        """Design the gradient-echo calibration: every line of every slice."""
        seq, labels = pp.Sequence(system), sequences.Labels()
        order = pp.make_slice_packets(n_slices, n_slices)[0]

        def probe_calibration(probe):
            calibration_kernel(probe, sequences.Labels(), 0, acs_lines[0])

        prep, wait = calibration_prep(probe_calibration)
        for s in order:
            for count, line in enumerate(acs_lines):
                calibration_kernel(
                    seq, labels, s, line, prep, wait, _spoiling_phase(count)
                )
        define(
            seq,
            Name=f"{NAME}_calibration",
            kSpaceCenterLine=n_y // 2,
        )
        return seq

    def fleet(polarity: int = 0) -> pp.Sequence:
        """Design the FLEET calibration: every shot of a slice, then the next slice."""
        seq, labels = pp.Sequence(system), sequences.Labels()
        order = pp.make_slice_packets(n_slices, n_slices)[0]
        starts = [acs_lines[0] + s for s in range(acs_shots)]

        def probe_fleet(probe):
            shot_blocks(probe, sequences.Labels(), acs, starts[0], 0, 0.0, [], raster)

        prep, wait = calibration_prep(probe_fleet)
        for s in order:
            offset = single.selection_amplitude * positions[s]
            n_played = 0
            for dummy in range(fleet_dummy_shots):
                reference = phase_reference and dummy == fleet_dummy_shots - 1
                shot_blocks(
                    seq,
                    labels,
                    acs,
                    starts[0],
                    0,
                    offset,
                    labels(SLC=s, SEG=0, SET=0, PHASECORR=1) if reference else [],
                    raster + wait,
                    reference=reference,
                    prep=prep,
                    phase=_spoiling_phase(n_played),
                )
                n_played += 1
            for shot, origin in enumerate(starts):
                corrections = {}
                if phase_reference:
                    corrections["PHASECORR"] = 0
                flags = labels(REF=1, SLC=s, SEG=shot, SET=polarity, **corrections)
                shot_blocks(
                    seq,
                    labels,
                    acs,
                    origin,
                    shot,
                    offset,
                    flags,
                    raster + wait,
                    acquire=True,
                    reversed_encode=bool(polarity),
                    prep=prep,
                    phase=_spoiling_phase(n_played),
                )
                n_played += 1
        define(
            seq,
            Name=f"{NAME}_calibration_reversed" if polarity else f"{NAME}_calibration",
            TE=acs.echo_time,
            EchoSpacing=acs.esp,
            kSpaceCenterLine=n_y // 2,
        )
        if external_phase_reference:
            seq.set_definition("ExternalPhaseReference", 1)
        return seq

    def kernel(
        seq: pp.Sequence,
        labels: sequences.Labels,
        g: int,
        shot: int,
        frame: int | None,
        pad: float,
        output: bool = False,
        reversed_encode: bool = False,
        reference: bool = False,
        phase: float = 0.0,
        prepared: bool = True,
    ) -> None:
        """Add one shot of slice (multiband group) ``g``; ``frame=None`` is a dummy.

        A gradient-echo shot is excited and read at RF phase ``phase``, and
        opens with the fat preparation when ``prepared``.

        ``pad`` is the closing delay the shot would have without echo shift,
        in s. A ``reference`` dummy acquires the blip-free reference train.
        """
        acquire = frame is not None
        if not acquire:
            flags = {"ONCE": 1}
            if reference:
                flags |= {"SLC": g, "SEG": shot, "PHASECORR": 1}
                if encode_sets[reversed_encode]:
                    flags["SET"] = encode_sets[reversed_encode]
        else:
            flags = {"SLC": g, "REP": frame, "SEG": shot, "ONCE": 0}
            if multiband > 1:
                flags["SMS"] = 1
            if encode_sets[reversed_encode] or diffusion_reverse_b0:
                flags["SET"] = encode_sets[reversed_encode]
            if phase_reference:
                flags["PHASECORR"] = 0
            if not dummy_cycles:
                del flags["ONCE"]
        half, lobe = (), None
        if spin_echo:
            exc.rf.freq_offset = exc.selection_amplitude * centers[g]
            exc.rf.phase_offset = -2 * np.pi * exc.rf.freq_offset * exc.rf.center
            half = [(exc.rf, exc.gz), (exc.gz_reph,)]
            if echo.lobes is not None:
                lobe = lobes(None if frame is None else frame % len(b_table))
                half.append(lobe)
            if echo.wait_half is not None:
                half.append((echo.wait_half,))
        shot_labels = list(labels(**flags))
        if output:
            shot_labels.append(output_pulse)
        shot_blocks(
            seq,
            labels,
            shot_trains[shot],
            origins[shot],
            shot,
            selection_amplitude * centers[g],
            shot_labels,
            pad,
            group_centre=group_centres[g],
            acquire=acquire,
            reversed_encode=reversed_encode and not reference,
            prep=prep if prepared else (),
            reference=reference,
            half=half,
            lobe=lobe,
            phase=0.0 if spin_echo else phase,
        )

    made_lobes: dict = {}

    def lobes(row: int | None) -> tuple:
        """Return the diffusion lobe of table row ``row`` on the three channels; ``None`` and b = 0 are a delay."""
        if row not in made_lobes:
            if row is None or b_table[row] <= 0:
                made_lobes[row] = (pp.make_delay(echo.lobe_duration),)
            else:
                scale = math.sqrt(b_table[row] / echo.b_value)
                encoded = []
                for event, component in zip(echo.lobes, g_table[row], strict=True):
                    if component != 0.0:
                        encoded.append(pp.scale_grad(event, scale * float(component)))
                if not encoded:
                    encoded = [pp.make_delay(echo.lobe_duration)]
                made_lobes[row] = tuple(encoded)
        return made_lobes[row]

    def shot_blocks(
        seq: pp.Sequence,
        labels: sequences.Labels,
        train,
        origin: int,
        shot: int,
        offset: float,
        first_events: list,
        pad: float,
        group_centre: float = 0.0,
        acquire: bool = False,
        reversed_encode: bool = False,
        prep: list = (),
        reference: bool = False,
        half: list = (),
        lobe: tuple | None = None,
        phase: float = 0.0,
    ) -> None:
        """Add one shot of ``train`` from line ``origin``, its pulse ``offset`` Hz off resonance.

        The pulse and every readout of the shot play at RF phase ``phase``.

        A spin echo's ``half`` (its excitation, rephaser, first diffusion lobe
        and wait) plays before the train, whose pulse refocuses, and ``lobe``,
        the second diffusion lobe, after that pulse.

        A multiband line is received at the phase its partition encode gives
        a spin at ``group_centre`` (m), so its bands carry the phases of a
        partition volume centred on their group.

        ``first_events`` ride the first block, and ``shot`` sets the echo
        shift. ``reversed_encode`` negates every phase-encode event, so each
        line L of the forward shot is read at its mirror, ``LIN = n_y - L``;
        the mirror of line 0 lies outside the matrix and is played unsampled.
        ``reference`` scales every phase-encode event to zero and acquires the
        train lines, its navigator unsampled: the blip-free reference train.
        """
        train.rf.freq_offset = offset
        train.rf.phase_offset = (
            phase - 2 * np.pi * train.rf.freq_offset * train.rf.center
        )
        if half:
            train.rf.phase_offset += np.pi / 2
        sign = -1.0 if reversed_encode else 1.0
        train.shot_labels[0].value = n_y - origin if reversed_encode else origin
        # The prewinder and the rewinder closing the shot are scaled alike.
        ky = sign * (origin - n_y // 2) / (n_y / 2)
        swap = {
            id(train.gy_pre): pp.scale_grad(train.gy_pre, ky),
            id(train.gy_rew): pp.scale_grad(train.gy_rew, ky),
        }
        if len(train.shot_labels) > 1:
            band = int(train.order[0, 1])
            train.shot_labels[1].value = band
            kz = (band - multiband // 2) / (multiband / 2)
            swap[id(train.gz_pre)] = pp.scale_grad(train.gz_pre, kz)
            swap[id(train.gz_rew)] = pp.scale_grad(train.gz_rew, kz)
        if reversed_encode:
            for blip in train.gy_blips:
                if blip is not None:
                    swap[id(blip)] = pp.scale_grad(blip, -1.0)
            for line_step in train.line_labels:
                if line_step:
                    swap[id(line_step[0])] = pp.make_label(
                        type="INC", label="LIN", value=-line_step[0].value
                    )
        if reference:
            # The same events at zero amplitude, so the reference plays the
            # imaging shot's blocks.
            encodes = [train.gy_pre, train.gy_rew, *train.gy_blips]
            if len(train.shot_labels) > 1:
                encodes += [train.gz_pre, train.gz_rew, *train.gz_blips]
            for event in encodes:
                if event is not None:
                    swap[id(event)] = pp.scale_grad(event, 0.0)
        lines = origin + np.asarray(train.order).reshape(train.etl, -1)[:, 0]
        step = shot * train.echo_shift_step
        wait_shift = getattr(train, "wait_shift", None)
        if wait_shift is not None:
            swap[id(wait_shift)] = pp.make_delay(wait_shift.delay + step)
        wait_tr = getattr(train, "wait_tr", None)
        closing = pad + (0.0 if wait_tr is None else wait_tr.delay) - step

        label_events = list(first_events)
        for module in prep:
            spoil_saturation(module)
            for block in module.blocks:
                seq.add_block(*block, *label_events)
                label_events = []
        for block in half:
            seq.add_block(*block, *label_events)
            label_events = []
        navigator = {id(event) for event in getattr(train, "gx_navigator", ())}
        readouts = {id(event) for event in train.gx}
        polarity, line = 0, 0
        for index, block in enumerate(train.blocks):
            head = block[0]
            if head is wait_tr:
                continue
            reading = id(head) in readouts and id(head) not in navigator
            echo = line
            sampled = acquire or (reference and reading)
            if reversed_encode and reading and lines[line] == 0:
                sampled = False
            line += reading
            events = []
            for event in block:
                if sampled or event.type != "adc":
                    events.append(swap.get(id(event), event))
            received = phase
            if reading and sampled and not reference and len(train.shot_labels) > 1:
                kz = (int(train.order[echo, 1]) - multiband // 2) / partition_fov
                received += 2 * np.pi * kz * group_centre
            if index == 0:
                events += label_events
            elif id(head) in navigator or id(head) in readouts:
                if acquire or sampled:
                    flags = {"NAV": int(id(head) in navigator), "REV": polarity}
                    if reading and echo_counter:
                        flags[ECHO_COUNTER] = echo
                    events += labels(**flags)
                polarity ^= 1
            _add_received(seq, events, received)
            if index == 0 and lobe is not None:
                seq.add_block(*lobe)
        seq.add_block(pp.make_delay(closing))

    if inversion is not None:
        # Measure the actual shot after the fat preparation is finalized.
        probe = pp.Sequence(system)
        kernel(probe, sequences.Labels(), 0, 0, None, raster)
        elapsed, excitation = 0.0, None
        for index in range(1, probe.num_blocks + 1):
            block = probe.get_block(index)
            if block.rf is not None and block.rf.use == "excitation":
                excitation = elapsed + float(block.rf.delay) + float(block.rf.center)
                break
            elapsed += float(block.block_duration)
        if excitation is None:
            raise RuntimeError("could not measure EPI excitation centre")
        shot_length = float(probe.duration()[0]) - raster
        for size in packet_time:
            slot = math.floor(packet_time[size] / size / raster + 1e-9) * raster
            if tr is None:
                slot = sequences.shortest_inversion_slot(
                    ti, slot, shot_length, excitation, inversion, raster
                )
            slots[size] = sequences.inversion_slots(
                ti, slot, shot_length, excitation, inversion, raster
            )
        repetition_time = max(size * plan.slot for size, plan in slots.items())
        dummy_cycles = max(
            dummy_cycles, *(-(-plan.lag // size) for size, plan in slots.items())
        )

    def invert(seq, group, plan, needed):
        if needed:
            rf = inversion.rf_prep
            rf.freq_offset = float(inversion.g_select.amplitude) * positions[group]
            rf.phase_offset = -2 * np.pi * rf.freq_offset * rf.center
            for block in inversion.blocks:
                seq.add_block(*block)
        else:
            # Keep the cycle timing without inverting slices after their last shot.
            seq.add_block(pp.make_delay(inversion.duration))
        if plan.tail > 0:
            seq.add_block(pp.make_delay(plan.tail))

    def play(frames, reversed_encode: bool = False):
        """Design the dummies and then ``frames``, packet by packet.

        Returns the sequence, and the first block and the number of blocks of
        its first acquiring shot.
        """
        seq, labels = pp.Sequence(system), sequences.Labels()
        first_image_shot = None
        excitations = dict.fromkeys(range(n_groups), 0)
        for packet in packets:
            cycles = [(None, c % n_shots) for c in range(dummy_cycles)]
            for frame in frames:
                for shot in range(n_shots):
                    cycles.append((frame, shot))
            pad = pads[len(packet)]
            plan = slots.get(len(packet))
            for c, (frame, shot) in enumerate(cycles):
                # The last dummy cycle plays the reference of every slice.
                reference = phase_reference and c == dummy_cycles - 1
                reverse_frame = reversed_encode or (
                    diffusion_reverse_b0
                    and frame is not None
                    and frame % len(b_table) == len(b_table) - 1
                )
                for i, g in enumerate(packet):
                    last = i == len(packet) - 1
                    before = seq.num_blocks
                    phase = _spoiling_phase(excitations[g])
                    excitations[g] += 1
                    marks_volume = (
                        volume_output and not reverse_frame and i == 0 and shot == 0
                    )
                    kernel(
                        seq,
                        labels,
                        g,
                        shot,
                        frame,
                        plan.closing if plan else pad if last else raster,
                        output=marks_volume,
                        reversed_encode=reverse_frame,
                        reference=reference,
                        phase=phase,
                        prepared=i % share == 0,
                    )
                    if plan:
                        needed = c * len(packet) + i + plan.lag < len(cycles) * len(
                            packet
                        )
                        invert(seq, packet[(i + plan.lag) % len(packet)], plan, needed)
                    if frame is not None and first_image_shot is None:
                        first_image_shot = (before + 1, seq.num_blocks - before)
        return seq, first_image_shot

    def reference() -> pp.Sequence:
        """Design one volume with the phase encode reversed, after its dummies."""
        seq, _ = play(frames=[0], reversed_encode=True)
        extra = {}
        if multiband > 1:
            extra["MultibandFactor"] = multiband
        extra.update(inversion_definition)
        if slots:
            extra["TI"] = slots[len(packets[0])].ti
        define(
            seq,
            Name=f"{NAME}_reference",
            TE=echo_time,
            TR=repetition_time,
            EchoSpacing=epi.esp,
            kSpaceCenterLine=n_y // 2,
            **extra,
        )
        return seq

    prescans = [calibrate()] if gre is not None else []
    if acs is not None:
        prescans.append(fleet())
        if fleet_reversed:
            prescans.append(fleet(1))
    else:
        prescans.append(reference())
    seq, (plot_tr_start, plot_tr_size) = play(frames=range(volumes))

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV (compat=False: the lines are sampled on the ramps).
    definitions = {
        "FOV": [*fov, slab_thickness],
        "Matrix": [n_x, n_y, n_slices],
        "Name": NAME,
        "TE": echo_time,
        "TR": repetition_time,
        "EchoSpacing": epi.esp,
        "EPIFactor": epi.etl,
        "PlotTRsize": plot_tr_size,
        "PlotTRstart": plot_tr_start,
        "kSpaceCenterLine": n_y // 2,
        "SlicePositions": positions.tolist(),
        "SliceThickness": excited_thickness,
        "SliceGap": slice_gap,
    }
    if multiband > 1:
        definitions["MultibandFactor"] = multiband
    definitions.update(inversion_definition)
    if len(epi.navigator_times):
        # The forward navigator lines are the even ones.
        definitions["NavigatorEchoTime"] = float(np.mean(epi.navigator_times[::2]))
    if len(packets) == 1:
        # Excitation time of each slice from the start of its volume.
        (packet,) = packets
        when = {
            g: (
                i * slots[len(packet)].slot
                if slots
                else (i // share + 1) * prep_duration + i * body - prep_duration
            )
            for i, g in enumerate(packet)
        }
        definitions["SliceTiming"] = [when[s % n_groups] for s in range(n_slices)]
    if slots:
        definitions["TI"] = slots[len(packets[0])].ti
    if external_phase_reference:
        definitions["ExternalPhaseReference"] = 1
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    if b_table is not None:
        pp.io.record_diffusion_table(seq, b_table, g_table)
    if diffusion_reverse_b0:
        _state_for_recon(
            seq,
            ReverseB0Repetitions=list(range(len(b_table) - 1, volumes, len(b_table))),
        )
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    if scan_train is not None:
        scan_train["blip_span"] = epi.blip_span
    return [*prescans, seq]


main = epi2d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="epi_2d.seq"))
