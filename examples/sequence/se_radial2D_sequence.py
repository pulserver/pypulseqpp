"""2D radial spin echo, multi-slice."""

from __future__ import annotations

import math
import sys

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

NAME = "se_radial_2d"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
#: SLR design shared by the excitation and the refocusing pulse.
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
#: Dephasing each crusher beside the refocusing pulse winds, in cycles
#: across one voxel.
CRUSHER_CYCLES = 4.0


def se_radial2d(
    system: pp.Opts | None = None,
    *,
    fov: float = 220e-3,
    n: int = 128,
    n_slices: int = 1,
    slice_thickness: float = 5e-3,
    slice_spacing: float = 0.0,
    te: float | None = None,
    tr: float | None = 500e-3,
    readout_bandwidth_hz: float = 250e3,
    ry: int = 1,
    n_dummy: int | None = None,
    readout_oversampling: float = 2.0,
) -> pp.Sequence:
    """Multi-slice 2D radial spin echo: one full spoke per excitation.

    A slice-selective SLR 90, one slice-selective SLR 180 between crushers half
    a TE later, and one spoke through the centre of k-space at the echo, turned
    per shot by a rotation extension. The spokes are chosen as
    :mod:`gre_radial2D_sequence` chooses them, and the slices dealt into
    packets as :mod:`gre2D_sequence` deals them. Every acquisition carries its
    spoke as ``LIN`` and its slice as ``SLC``.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under the module's ``MAX_GRAD`` (80 mT/m) and
        ``MAX_SLEW`` (200 T/m/s). ``None`` is ``pypulseqpp.Opts()``.
    fov : float, default=0.22
        Isotropic in-plane field of view (m).
    n : int, default=128
        In-plane matrix size; a spoke reads it edge to edge.
    n_slices : int, default=1
        Number of slices.
    slice_thickness : float, default=0.005
        Slice thickness (m).
    slice_spacing : float, default=0.0
        Gap between adjacent slices (m); zero is contiguous.
    te : float | None, default=None
        Echo time (s), excitation centre to the spoke's centre crossing,
        with the refocusing pulse at its midpoint. ``None`` is as short as
        possible.
    tr : float | None, default=0.5
        Repetition time between successive excitations of one slice (s).
        ``None`` is as short as possible, and puts every slice in one
        packet.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    ry : int, default=1
        Angular undersampling: one spoke in every ``ry`` of the Nyquist set
        is played.
    n_dummy : int | None, default=None
        Non-acquiring repetitions, at the first spoke's angle, before each
        packet.
        ``None`` plays as many as bring the steady state within 1 % (:func:`~pypulseqpp.sequences.steady_state_dummies`).
    readout_oversampling : float, default=2.0
        Readout oversampling factor, at least one.

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``ry`` is below one, or the TE or TR is shorter than the pulses
        and the readout take.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.se_radial2D_sequence(n=32, tr=None)
    >>> seq.check_timing()[0]
    True
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    if ry < 1:
        raise ValueError(f"ry must be at least 1, got {ry}")

    exc = sequences.SpatialSelectiveExcitation(
        system,
        90.0,
        slice_thickness,
        duration_s=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
    )
    # A nonselective 180 would invert every slice of the packet whichever
    # one it refocuses, so the refocusing pulse selects the slice too.
    ref = sequences.SpatialSelectiveRefocusing(
        system,
        slice_thickness,
        duration_s=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        spoiling_cycles=CRUSHER_CYCLES,
    )
    ref_phase = float(ref.rf_ref.phase_offset)

    # TE is solved in two halves about the 180. The readout owns the second,
    # from the 180's centre to the echo; a delay before the 180 sets the
    # first, which is never shorter than the excitation's blocks allow.
    half_floor = exc.duration - exc.center + ref.center

    def readout(half_te: float | None):
        return sequences.RadialReadout2D(
            system,
            ref.rf_ref,
            ref.gz,
            fov=fov,
            matrix=n,
            te=half_te,
            oversampling=readout_oversampling,
            readout_bandwidth_hz=readout_bandwidth_hz,
        )

    te_min = 2 * max(readout(None).echo_time, half_floor)
    if te is not None and te < te_min - 1e-9:
        raise ValueError(
            f"TE {te * 1e3:.2f} ms is shorter than the {te_min * 1e3:.2f} ms "
            "the excitation and the readout admit"
        )
    # The 180 must sit midway, so both halves are solved on the block raster:
    # the excitation half waits a whole number of rasters, and the readout
    # is asked for the same span.
    raster = system.block_duration_raster
    echo_time_target = te_min
    if te is not None:
        echo_time_target = te
    target = echo_time_target / 2 - half_floor
    wait = pp.ceil_to_raster(max(target, 0.0) - 1e-9, raster)
    ro = readout(half_floor + wait)
    wait_half_te = None
    if wait > 0:
        wait_half_te = pp.make_delay(wait)
    echo_time = 2 * (half_floor + wait)

    # A full spoke covers half a turn, which the Nyquist set divides evenly.
    n_nyquist = math.ceil(np.pi / 2 * n)
    angles = np.pi * np.arange(0, n_nyquist, ry) / n_nyquist
    rotations = [pp.make_rotation(float(angle)) for angle in angles]

    # Slices one TR cannot hold are dealt round-robin into packets, even
    # slices of a packet first. Every shot closes with a pure delay: one
    # raster, and on the last slice of a packet whatever is left of the TR.
    shot = exc.duration + wait + ro.duration + raster
    per_packet = n_slices
    if tr is not None:
        per_packet = max(1, int(tr / shot + 1e-9))
    n_packets = math.ceil(n_slices / per_packet)
    packets = []
    for start in range(n_packets):
        dealt = list(range(start, n_slices, n_packets))
        packets.append(dealt[::2] + dealt[1::2])
    packet_sizes = [len(packet) for packet in packets]
    cycle = max(packet_sizes) * shot
    if tr is not None:
        cycle = tr
    pads = {}
    for size in set(packet_sizes):
        pads[size] = pp.round_to_raster(cycle - size * shot, raster) + raster
    if min(pads.values()) < raster:
        raise ValueError(
            f"TR {cycle * 1e3:.1f} ms is shorter than one repetition takes "
            f"({shot * 1e3:.1f} ms)"
        )
    packet_time = {}
    for size, pad in pads.items():
        packet_time[size] = size * shot - raster + pad
    repetition_time = max(packet_time.values())
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(repetition_time, 90.0)

    positions = (np.arange(n_slices) - (n_slices - 1) / 2) * (
        slice_thickness + slice_spacing
    )
    slab_thickness = n_slices * (slice_thickness + slice_spacing) - slice_spacing
    slice_gap = slice_thickness + slice_spacing - exc.slice_thickness

    seq = pp.Sequence(system)
    labels = sequences.Labels()

    def kernel(s: int, spoke: int | None, pad: float) -> None:
        """Add one spin echo of slice ``s`` reading ``spoke``; ``None`` is a dummy.

        The readout's blocks, from the refocusing pulse on, are played as it
        laid them out, each turned to the spoke's angle where it drives an
        in-plane gradient.
        """
        position = positions[s]
        # Each pulse selects at its own plateau; a crushed refocusing
        # gradient's amplitude is its crusher peak.
        exc.rf.freq_offset = exc.selection_amplitude * position
        exc.rf.phase_offset = -2 * np.pi * exc.rf.freq_offset * exc.rf.center
        ref.rf_ref.freq_offset = ref.selection_amplitude * position
        ref.rf_ref.phase_offset = (
            ref_phase - 2 * np.pi * ref.rf_ref.freq_offset * ref.rf_ref.center
        )

        acquire = spoke is not None
        if acquire:
            label_events = labels(SLC=s, LIN=spoke, ONCE=0)
        else:
            label_events = labels(SLC=s, ONCE=1)
        rotation = rotations[0]
        if acquire:
            rotation = rotations[spoke]

        seq.add_block(exc.rf, exc.gz, *label_events)
        seq.add_block(exc.gz_reph)
        if wait_half_te is not None:
            seq.add_block(wait_half_te)
        for block in ro.blocks:
            events = []
            for event in block:
                if acquire or event is not ro.adc:
                    events.append(event)
            in_plane = False
            for event in events:
                if getattr(event, "channel", None) in ("x", "y"):
                    in_plane = True
            if in_plane:
                events.append(rotation)
            seq.add_block(*events)
        seq.add_block(pp.make_delay(pad))

    spokes = [None] * n_dummy + list(range(len(angles)))
    for packet in packets:
        for spoke in spokes:
            for i, s in enumerate(packet):
                last = i == len(packet) - 1
                pad = raster
                if last:
                    pad = pads[len(packet)]
                kernel(s, spoke, pad)

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    definitions = {
        "FOV": [fov, fov, slab_thickness],
        "Matrix": [n, n, n_slices],
        "Name": NAME,
        "TE": echo_time,
        "TR": repetition_time,
        "Trajectory": "radial",
        "NumSpokes": len(angles),
        "kSpaceCenterSample": ro.center_sample,
        "SlicePositions": positions.tolist(),
        "SliceThickness": exc.slice_thickness,
        "SliceGap": slice_gap,
    }
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


main = se_radial2d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="se_radial_2d.seq"))
