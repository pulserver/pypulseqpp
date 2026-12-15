"""Balanced SSFP 2D Cartesian, multi-slice, with optional cardiac cine gating."""

from __future__ import annotations

import math
import sys
from enum import Enum

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

#: The cardiac gating modes ``gating`` selects from.
GATINGS = ("none", "retrospective", "prospective")


class Ordering(str, Enum):
    """The phase-encode orders of a free-running series ``ordering`` selects from."""

    SEQUENTIAL = "sequential"
    GOLDEN = "golden"
    INTERLEAVED = "interleaved"


#: The golden ratio, whose fractional multiples order the lines of a
#: ``golden`` free-running series.
GOLDEN_RATIO = (1.0 + 5.0**0.5) / 2.0

NAME = "bssfp_2d"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
#: Default SLR design of the selective pulse: short, at a time-bandwidth
#: product of 2, as product balanced SSFP excites. At the same flip angle it
#: deposits about half the energy of a pulse at a time-bandwidth product of 4,
#: and a slice played on its own has no neighbour for a softer profile to
#: excite. The selection amplitude, which slice offsets are converted against,
#: is the pulse's measured bandwidth over the thickness.
PULSE_DURATION = 0.48e-3
TIME_BW_PRODUCT = 2.0
#: Excitations over which a slice's flip angle ramps linearly up to its own,
#: the first of its dummies: a catalyst that damps the oscillating transient
#: off resonance better than a half flip half a repetition ahead, and leaves
#: the repetition free of the half flip's timing.
CATALYST_RAMP = 20
#: Distance from the balanced steady state the default dummies leave.
STEADY_STATE_TOLERANCE = 0.05
#: T2 (s) of the tissue whose balanced steady state the default dummies reach.
BALANCED_T2_S = 0.1
#: Physiological signal a prospective heartbeat waits for unless
#: ``trigger_channel`` names another.
TRIGGER_CHANNEL = "physio1"
#: Dummies a prospective slice opens with when ``n_dummy`` is None: its first
#: heartbeat has to hold them with its cardiac phases, so they are its
#: catalyst ramp alone.
PROSPECTIVE_DUMMIES = CATALYST_RAMP
#: Nominal heartbeats each segment of a retrospective cine is cycled for:
#: more than one, so that every line spans a whole beat up to a fifth longer
#: than the nominal one, the longest an arrhythmia rejection keeps.
RETROSPECTIVE_WINDOW = 1.2


def prospective_starts(
    segments: list[int],
    n_phases: int,
    n_dummy: int,
    rr: float,
    tr: float,
    trigger_delay: float = 0.0,
) -> list[int]:
    """Return the repetition at which each heartbeat's cardiac phases start under ``prospective`` gating.

    Repetitions are counted from the slice's first excitation, which its one
    trigger starts. The slice then runs free: the first
    heartbeat's phases follow the dummies and ``trigger_delay`` to the nearest
    repetition, and those of heartbeat ``s`` start ``s`` nominal heartbeats
    and ``trigger_delay`` after the trigger, to the nearest repetition, with
    repetitions that do not acquire between.

    Parameters
    ----------
    segments : list of int
        Phase-encode lines of each heartbeat's segment.
    n_phases : int
        Cardiac phases each heartbeat acquires.
    n_dummy : int
        Repetitions played without acquiring at the start of the slice.
    rr : float
        Nominal heartbeat (s).
    tr : float
        Repetition time (s).
    trigger_delay : float, default=0.0
        Time from the trigger to the first excitation's place in the first
        heartbeat, played as repetitions that do not acquire (s).

    Examples
    --------
    >>> prospective_starts([12, 12, 4], n_phases=10, n_dummy=10, rr=1.0, tr=5e-3)
    [10, 200, 400]
    """
    lead = n_dummy + round(trigger_delay / tr)
    starts = []
    taken = lead
    for s, views in enumerate(segments):
        start = lead
        if s:
            start = max(taken, round((s * rr + trigger_delay) / tr))
        starts.append(start)
        taken = start + n_phases * views
    return starts


def golden_order(n_lines: int) -> list[int]:
    """Return the order in which a ``golden`` free-running frame visits its ``n_lines`` lines.

    Readout ``k`` of a frame acquires the line whose rank among the
    fractional parts of ``k / GOLDEN_RATIO``, ``k = 0 .. n_lines - 1``, is
    the fractional part of its own. Every line is acquired once a frame, and
    any run of consecutive readouts, across frames as well, covers the
    phase-encode extent close to uniformly, so a real-time reconstruction may
    take a window of any length from anywhere in the series.

    Parameters
    ----------
    n_lines : int
        Lines of a frame.

    Returns
    -------
    list of int
        For each readout of a frame, the index of its line among the
        frame's lines in k-space order.

    Examples
    --------
    >>> golden_order(8)
    [0, 5, 2, 7, 4, 1, 6, 3]
    """
    positions = (np.arange(n_lines) / GOLDEN_RATIO) % 1.0
    return np.argsort(np.argsort(positions, kind="stable"), kind="stable").tolist()


def triggered_starts(
    segments: list[int],
    n_phases: int,
    n_dummy: int,
    tr: float,
    trigger_delay: float = 0.0,
) -> list[int]:
    """Return the repetition at which each heartbeat's cardiac phases start when every heartbeat waits for its own trigger.

    Repetitions are counted from the slice's first excitation. Each heartbeat
    opens on its trigger with ``n_dummy`` repetitions and ``trigger_delay``,
    to the nearest repetition, that do not acquire, then plays its segment
    once per cardiac phase.

    Parameters
    ----------
    segments : list of int
        Phase-encode lines of each heartbeat's segment.
    n_phases : int
        Cardiac phases each heartbeat acquires.
    n_dummy : int
        Repetitions played without acquiring after each trigger.
    tr : float
        Repetition time (s).
    trigger_delay : float, default=0.0
        Time from each trigger to its heartbeat's first excitation's place,
        played as repetitions that do not acquire (s).

    Examples
    --------
    >>> triggered_starts([12, 12, 4], n_phases=10, n_dummy=10, tr=5e-3)
    [10, 140, 270]
    """
    lead = n_dummy + round(trigger_delay / tr)
    starts = []
    taken = 0
    for views in segments:
        starts.append(taken + lead)
        taken += lead + n_phases * views
    return starts


def bssfp2d(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 300e-3,
    fov_y: float = 300e-3,
    n_x: int = 192,
    n_y: int = 192,
    n_slices: int = 1,
    slice_thickness: float = 6e-3,
    slice_spacing: float = 0.0,
    flip_angle_deg: float = 45.0,
    tr: float | None = None,
    readout_bandwidth_hz: float = 250e3,
    pulse_duration: float = PULSE_DURATION,
    time_bw_product: float = TIME_BW_PRODUCT,
    ry: int = 1,
    partial_fourier_y: float = 1.0,
    n_phases: int = 25,
    n_dummy: int | None = None,
    readout_oversampling: float = 1.0,
    n_acs_y: int = 24,
    gating: str = "none",
    heart_rate_bpm: float = 60.0,
    views_per_segment: int = 12,
    trigger_delay: float = 0.0,
    trigger_window: float = 0.0,
    trigger_channel: str = TRIGGER_CHANNEL,
    ordering: str = "sequential",
    phase_resolution: float = 1.0,
) -> pp.Sequence | list[pp.Sequence]:
    """Balanced SSFP 2D Cartesian: one complete train per slice, optionally cardiac-gated.

    Every axis returns to k = 0 between pulse centres and TE is TR/2
    (:class:`BssfpReadout2D`). Excitations alternate between phase pi and 0,
    the ADC following, and the first ``min(CATALYST_RAMP, n_dummy)`` of a
    slice ramp the flip angle linearly up to ``flip_angle_deg``, a catalyst
    that damps the oscillating transient. ``ONCE`` marks the slice's first
    excitation (1), the train (0) and the closing rewind (2), so the whole
    slice is one repetition of the scan. Slices play one after another, since
    a steady state does not survive interleaving.

    Without gating, each slice's lines are played ``n_phases`` times in a
    row, the steady state carried from one frame into the next with no
    dummies between them, the frame counted in ``PHS``. With gating, the
    phase-encode lines are played ``views_per_segment`` at a time. Under
    ``retrospective`` gating each segment is cycled for
    ``RETROSPECTIVE_WINDOW`` nominal heartbeats, the same number of cycles
    for every segment, so each line spans a whole beat even when it runs
    longer than the nominal one; the interpreter's ECG log bins the cycles
    into cardiac phases. Under ``prospective`` gating each slice's first excitation waits
    for one trigger event on ``trigger_channel``, and the slice then runs free
    at the nominal heart rate: every heartbeat plays its segment once per
    cardiac phase, and repetitions that do not acquire fill the rest of it
    and the trigger delay (:func:`prospective_starts`), so the steady state
    is kept from one heartbeat into the next and a heart rate away from the
    nominal one drifts against the phases. With a ``trigger_window``, every
    heartbeat instead waits for a trigger of its own and opens with the
    catalyst ramp and dummies again (:func:`triggered_starts`), the
    acquisition held within the heartbeat less the window, so a heartbeat
    shorter than the nominal one by up to the window still finds its next
    trigger and the phases stay locked to the trigger at any heart rate; a
    respiratory trigger is used this way, one segment per breath. A slice
    held in one heartbeat is a triggered single shot. Under ``golden``
    ordering, a free-running series visits every line of the full grid once
    a frame in the order of :func:`golden_order`, so any window of
    consecutive readouts is an undersampled frame with no calibration lines,
    for a real-time reconstruction or a binning by a recorded physiological
    signal. Under ``interleaved`` ordering, the real-time cine of the
    scanner, a free-running series acquires the central ``phase_resolution``
    of the lines, frame ``f`` every ``ry``-th of them from the ``f mod ry``-th,
    so ``ry`` consecutive frames sample each line once and a reconstruction
    unfolds each frame by the coil sensitivities those frames calibrate. A gated slice's blocks join on the slice axis
    (``bridge``), so the gated train has no rest in it and its timing against
    the heartbeat is the designed one. Without gating, every repetition
    opens from rest and closes to it, so a scanner that prepares a segment
    between blocks at rest plays one repetition per segment and adds the same
    preparation time to every repetition time. With dummies, each such slice
    is two files, its catalyst and dummies and then its frames, each
    repeating one repetition. Acquisitions carry ``LIN``, ``SLC``, the segment as
    ``SEG`` and the frame, the cardiac phase or the cycle within the
    heartbeat as ``PHS``; calibration lines are marked ``IMA``.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under the module's ``MAX_GRAD`` (80 mT/m) and
        ``MAX_SLEW`` (200 T/m/s). ``None`` is ``pypulseqpp.Opts()``.
    fov_x, fov_y : float, default=0.3
        Field of view along the readout and the phase encode (m).
    n_x : int, default=192
        Readout matrix size.
    n_y : int, default=192
        Phase-encode matrix size.
    n_slices : int, default=1
        Number of slices, each acquired as its own complete train.
    slice_thickness : float, default=0.006
        Slice thickness (m).
    slice_spacing : float, default=0.0
        Gap between adjacent slices (m); zero is contiguous.
    flip_angle_deg : float, default=45.0
        Excitation flip angle (degrees).
    tr : float | None, default=None
        Repetition time (s); TE is TR/2. ``None`` is as short as possible.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    pulse_duration : float, default=0.00048
        Duration of the selective pulse (s); a longer pulse deposits less RF
        energy at the same flip angle and lengthens the repetition.
    time_bw_product : float, default=2.0
        Time-bandwidth product of the selective pulse; a higher value gives a
        squarer slice profile at more RF energy.
    ry : int, default=1
        Phase-encode undersampling: one line in every ``ry`` is acquired,
        the centre line among them.
    partial_fourier_y : float, default=1.0
        Fraction of the phase-encode extent acquired, in ``[0.75, 1]``.
    n_phases : int, default=25
        Frames. Without gating, the times each slice's k-space is acquired
        back to back, a free-running dynamic series; under ``prospective``
        gating, the cardiac phases each heartbeat acquires. Unused under
        ``retrospective`` gating, where the heartbeat sets the cycles.
    n_dummy : int | None, default=None
        Repetitions played without acquiring at the start of each slice, the
        first ``CATALYST_RAMP`` of them its catalyst ramp. ``None`` is as many
        as bring the balanced steady state within ``STEADY_STATE_TOLERANCE``
        (:func:`~pypulseqpp.sequences.steady_state_dummies` at
        ``BALANCED_T2_S``), at most one
        heartbeat under ``retrospective`` gating, or
        :data:`PROSPECTIVE_DUMMIES` under ``prospective`` gating.
    readout_oversampling : float, default=1.0
        Readout oversampling factor, at least one.
    n_acs_y : int, default=24
        Fully sampled calibration lines at the centre of k-space, acquired
        ahead of the rest when ``ry > 1``.
    gating : {'none', 'retrospective', 'prospective'}, default='none'
        No gating; each segment cycled over one heartbeat; or each slice
        triggered once and every nominal heartbeat acquired once per cardiac
        phase.
    heart_rate_bpm : float, default=60.0
        Nominal heart rate (beats per minute) the segments are timed to.
    views_per_segment : int, default=12
        Phase-encode lines per segment, one segment per heartbeat. Unused
        without gating.
    trigger_delay : float, default=0.0
        Time from a slice's prospective trigger to its first excitation's
        place in its first heartbeat, played as repetitions that do not
        acquire, to the nearest repetition (s).
    trigger_window : float, default=0.0
        Time at the end of each nominal heartbeat left free for the next
        trigger under ``prospective`` gating (s). Zero triggers each slice
        once; more triggers every heartbeat.
    trigger_channel : {'physio1', 'physio2'}, default='physio1'
        Physiological signal a prospective trigger waits for.
    ordering : {'sequential', 'golden'}, default='sequential'
        Phase-encode order of a free-running series: the lines in k-space
        order, calibration first, once a frame; or every line of the grid in
        the order of :func:`golden_order`, ``ry`` and ``n_acs_y`` then
        unused; or the central ``phase_resolution`` of the lines, every
        ``ry``-th of them a frame, interleaved across ``ry`` frames,
        ``n_acs_y`` then unused. Unused with gating.
    phase_resolution : float, default=1.0
        Fraction of the phase-encode lines, about the centre, an
        ``interleaved`` series acquires; the rest of k-space is left
        empty. Unused with other orderings.

    Returns
    -------
    pypulseqpp.Sequence or list of pypulseqpp.Sequence
        The designed sequence; without gating and with dummies, the chain of
        each slice's dummies and frames, in play order, slice by slice.

    Raises
    ------
    ValueError
        If ``gating`` or ``ordering`` is unknown, ``trigger_window`` is
        negative or not shorter than the heartbeat, ``partial_fourier_y`` is outside
        ``[0.75, 1]``, a count is below one, a prospective heartbeat cannot
        hold its phases, or the TR is shorter than the balanced repetition.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.bssfp2D_sequence(
    ...     n_x=64, n_y=16, readout_bandwidth_hz=50e3, n_dummy=0
    ... )
    >>> seq.check_timing()[0]
    True
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    if gating not in GATINGS:
        raise ValueError(f"gating must be one of {GATINGS}, got {gating!r}")
    if ordering not in tuple(Ordering):
        raise ValueError(
            f"ordering must be one of {[member.value for member in Ordering]}, got {ordering!r}"
        )
    rr = 60.0 / heart_rate_bpm
    if not 0.0 <= trigger_window < rr:
        raise ValueError(
            f"trigger_window must lie in [0, {rr * 1e3:.0f} ms), got "
            f"{trigger_window * 1e3:.0f} ms"
        )
    golden = gating == "none" and ordering == "golden"
    interleaved = gating == "none" and ordering == "interleaved"
    if not 0.0 < phase_resolution <= 1.0:
        raise ValueError(f"phase_resolution must lie in (0, 1], got {phase_resolution}")
    retriggered = gating == "prospective" and trigger_window > 0.0
    if not 0.75 <= partial_fourier_y <= 1.0:
        raise ValueError(
            f"partial_fourier_y must lie in [0.75, 1], got {partial_fourier_y}"
        )
    for name, count in (
        ("ry", ry),
        ("n_phases", n_phases),
        ("views_per_segment", views_per_segment),
    ):
        if count < 1:
            raise ValueError(f"{name} must be at least 1, got {count}")

    fov = (fov_x, fov_y)
    exc = sequences.SpatialSelectiveExcitation(
        system,
        flip_angle_deg,
        slice_thickness,
        duration_s=pulse_duration,
        rephase=False,
        time_bw_product=time_bw_product,
    )
    # Solving the balance and TE = TR/2 is the feasibility check: an
    # unreachable TR raises ValueError here.
    ro = sequences.BssfpReadout2D(
        system,
        exc.rf,
        exc.gz,
        fov=fov,
        matrix=(n_x, n_y),
        tr=tr,
        oversampling=readout_oversampling,
        readout_bandwidth_hz=readout_bandwidth_hz,
        half_flip_prep=False,
        bridge=gating != "none",
    )
    # A gated slice is bridged: its blocks join on the slice axis, so that a
    # scanner preparing segments between blocks at rest plays nothing between
    # its repetitions and the train keeps its designed timing against the
    # heartbeat. It opens from rest, on its trigger under prospective gating,
    # and its last rewind closes to rest. A free-running slice is not: every
    # repetition rests at its ends, so each plays as a segment of its own and
    # every repetition time carries the same preparation, where a segment
    # holding a frame or more would lengthen only the repetition at its end and
    # set off a transient in the steady state there.
    nominal = ro.rf.amplitude
    if n_dummy is None:
        if gating == "prospective":
            n_dummy = PROSPECTIVE_DUMMIES
        else:
            n_dummy = sequences.steady_state_dummies(
                ro.tr,
                flip_angle_deg,
                t2_s=BALANCED_T2_S,
                tolerance=STEADY_STATE_TOLERANCE,
            )
        if gating == "retrospective":
            # One heartbeat: the residual approach spreads over every
            # segment and cardiac phase, as in product cine.
            one_heartbeat = max(1, round(rr / ro.tr))
            n_dummy = min(n_dummy, one_heartbeat)
    trigger_event = pp.make_trigger(trigger_channel, system=system)

    undersampling = ry
    n_acs = n_acs_y
    if golden or interleaved:
        undersampling = 1
        n_acs = 0
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        n_y, undersampling, n_acs, partial_fourier=partial_fourier_y
    )
    # The calibration block leads, so a reconstruction can estimate
    # coil sensitivities while the rest is still arriving.
    lines = [*calibrating, *imaging]
    calibration = set(calibrating)
    if golden:
        lines = sorted(lines)
        lines = [lines[rank] for rank in golden_order(len(lines))]
    if interleaved:
        kept = max(ry, round(n_y * phase_resolution))
        first = n_y // 2 - kept // 2
        central = []
        for line in sorted(lines):
            if first <= line < first + kept:
                central.append(line)
        lines = central
    # A train is a list of (line, segment, phase) repetitions, line None for
    # one that does not acquire.
    segments = [lines]
    if gating != "none":
        segments = []
        for i in range(0, len(lines), views_per_segment):
            segments.append(lines[i : i + views_per_segment])
    train = [(None, 0, 0)] * n_dummy
    cycles = max(1, round(rr / (views_per_segment * ro.tr)))
    if gating == "retrospective":
        cycles = math.ceil(RETROSPECTIVE_WINDOW * rr / (views_per_segment * ro.tr))
    sizes = [len(segment) for segment in segments]
    if retriggered:
        starts = triggered_starts(sizes, n_phases, n_dummy, ro.tr, trigger_delay)
    elif gating == "prospective":
        starts = prospective_starts(sizes, n_phases, n_dummy, rr, ro.tr, trigger_delay)
    else:
        starts = []
    # The repetitions that open from rest on a trigger of their own, after
    # the slice's first, and each one's place in its catalyst ramp.
    openings = set()
    lead = n_dummy + round(trigger_delay / ro.tr)
    if retriggered:
        for start in starts[1:]:
            openings.add(start - lead)
    for s, segment in enumerate(segments):
        if interleaved:
            for f in range(n_phases):
                for line in segment[f % ry :: ry]:
                    train.append((line, 0, f))
        elif gating == "none":
            # A free-running series: the frames follow one another with the
            # steady state kept, so no dummies between them.
            for f in range(n_phases):
                for line in segment:
                    train.append((line, 0, f))
        elif gating == "retrospective":
            for c in range(cycles):
                for line in segment:
                    train.append((line, s, c))
        else:
            acquired = n_phases * len(segment) * ro.tr + trigger_delay
            if s == 0 or retriggered:
                acquired += n_dummy * ro.tr
            if acquired > rr - trigger_window + 1e-9:
                window = ""
                if retriggered:
                    window = f" less its {trigger_window * 1e3:.0f} ms trigger window"
                raise ValueError(
                    f"{n_phases} cardiac phases of {len(segment)} lines take "
                    f"{acquired * 1e3:.0f} ms, longer than the "
                    f"{rr * 1e3:.0f} ms heartbeat{window}"
                )
            # The heartbeat is filled to its nominal length, and the first
            # one to the trigger delay, with repetitions that do not acquire:
            # the slice has one trigger, at its first excitation.
            fill = starts[s] - len(train)
            filler_segment = 0
            if retriggered:
                filler_segment = s
            train += [(None, filler_segment, 0)] * fill
            for f in range(n_phases):
                for line in segment:
                    train.append((line, s, f))
    n_segments = len(segments)
    # A free-running series with dummies is a chain of two files per slice:
    # the catalyst and dummies, then the frames.
    chained = gating == "none" and n_dummy > 0

    slice_step = slice_thickness + slice_spacing
    positions = (np.arange(n_slices) - (n_slices - 1) / 2) * slice_step
    slab_thickness = n_slices * slice_step - slice_spacing
    slice_gap = slice_step - exc.slice_thickness

    def ky_of(line: int | None) -> float:
        if line is None:
            return 0.0
        return (line - n_y // 2) / (n_y / 2)

    n_ramp = min(CATALYST_RAMP, n_dummy)

    def rewind(target: pp.Sequence, ky: float, closes: bool, ends: bool) -> None:
        """Rewind the encode ``ky``; ``closes`` brings the slice axis to rest, ``ends`` marks the train's end."""
        gz_rewind = ro.gz_rew
        if closes and ro.bridged:
            gz_rewind = ro.gz_close
        events = [ro.gx_rew, pp.scale_grad(ro.gy_rew, ky), gz_rewind]
        if ends:
            events.extend(ro.end_labels)
        target.add_block(*events)

    def repetition(
        target: pp.Sequence,
        s: int,
        shot: int,
        line: int | None,
        segment: int,
        phase: int,
        opens: bool,
        ramp: int,
    ) -> None:
        """Excite slice ``s`` and read ``line``, opening from rest with ``opens``; ``line=None`` plays a dummy.

        The slice's first repetition carries ``ONCE``. It and, with a trigger
        window, the first of every heartbeat carry the trigger under
        prospective gating; the ``ramp``-th repetition of a catalyst ramps
        the flip angle.
        """
        rf = ro.rf
        rf.freq_offset = exc.selection_amplitude * positions[s]
        alternation = np.pi * ((shot + 1) % 2)
        rf.phase_offset = alternation - 2 * np.pi * rf.freq_offset * rf.center
        ro.adc.phase_offset = alternation
        rf.amplitude = nominal
        if ramp < n_ramp:
            rf.amplitude = nominal * (ramp + 1) / n_ramp
        first = shot == 0
        triggered = gating == "prospective" and (first or shot in openings)
        opening = []
        if first:
            opening.extend(ro.prep_labels)
        if triggered:
            opening.append(trigger_event)
        gz_excite = ro.gz
        if opens and ro.bridged:
            gz_excite = ro.gz_open
        target.add_block(rf, gz_excite, *opening)
        rf.amplitude = nominal
        ky = ky_of(line)
        once = []
        if first:
            once = ro.train_labels
        if line is None:
            target.add_block(ro.gx, pp.scale_grad(ro.gy_pre, ky), ro.gz_pre, *once)
            return
        label_events = labels(
            LIN=line,
            SLC=s,
            SEG=segment,
            PHS=phase,
            IMA=line in calibration and not (golden or interleaved),
        )
        target.add_block(
            ro.gx,
            ro.adc,
            pp.scale_grad(ro.gy_pre, ky),
            ro.gz_pre,
            *label_events,
            *once,
        )

    # Each slice's whole train is played before the next slice's.
    seq = pp.Sequence(system)
    labels = sequences.Labels()
    chain = []
    for s in range(n_slices):
        target = seq
        if chained:
            target = pp.Sequence(system)
        first = target.num_blocks
        # The slice's labels restart, as a ONCE through labels() would.
        labels.restart()
        previous = None
        opened = 0
        for shot in range(len(train)):
            line, segment, phase = train[shot]
            # The slice opens from rest, chained it rests ahead of every
            # frame as well, and retriggered ahead of every heartbeat.
            opens = shot == 0 or shot in openings
            if chained and shot >= n_dummy and (shot - n_dummy) % len(lines) == 0:
                opens = True
            if shot in openings:
                opened = shot
            if previous is not None:
                rewind(target, previous, closes=opens, ends=False)
            if chained and shot == n_dummy:
                chain.append(target)
                target = pp.Sequence(system)
                labels.restart()
            repetition(
                target, s, shot, line, segment, phase, opens=opens, ramp=shot - opened
            )
            previous = ky_of(line)
        rewind(target, previous, closes=True, ends=not chained)
        if chained:
            chain.append(target)
        if s == 0:
            plot_tr_start = first + 1
            plot_tr_size = target.num_blocks - first
    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    ordering_name = ordering
    if gating != "none":
        ordering_name = "sequential"
    definitions = {
        "FOV": [*fov, slab_thickness],
        "Matrix": [n_x, n_y, n_slices],
        "Name": NAME,
        "TE": ro.te,
        "TR": ro.tr,
        "Gating": gating,
        "Ordering": ordering_name,
        "PlotTRsize": plot_tr_size,
        "PlotTRstart": plot_tr_start,
        "kSpaceCenterLine": n_y // 2,
        "kSpaceCenterSample": ro.center_sample,
        "SlicePositions": positions.tolist(),
        "SliceThickness": exc.slice_thickness,
        "SliceGap": slice_gap,
    }
    if gating != "none":
        definitions.update(
            HeartRate=heart_rate_bpm,
            ViewsPerSegment=views_per_segment,
            NumSegments=n_segments,
        )
    if gating == "prospective":
        definitions.update(
            CardiacPhases=n_phases,
            TriggerDelay=trigger_delay,
            TriggerWindow=trigger_window,
            TriggerChannel=trigger_channel,
        )
    if chained:
        # Each file repeats one repetition, so a scanner that segments a
        # repetition plays every repetition as the same segment; a frame is
        # what the frames file plots.
        frame = 3 * len(lines)
        for index, part in enumerate(chain):
            catalyst = index % 2 == 0
            size = frame
            if catalyst:
                size = part.num_blocks
            stated = dict(definitions)
            stated["PlotTRstart"] = 1
            stated["PlotTRsize"] = size
            if catalyst:
                stated["Name"] = f"{NAME}_catalyst"
            for key, value in stated.items():
                part.set_definition(key=key, value=value)
            if not catalyst:
                part.set_definition(
                    key="NumGainCalibrationReadouts",
                    value=sequences.gain_calibration_readouts(part),
                )
        return chain
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


main = bssfp2d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="bssfp_2d.seq"))
