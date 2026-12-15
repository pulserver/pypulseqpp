"""3D MPRAGE on a stack of spirals: one partition of spiral interleaves per inversion."""

from __future__ import annotations

import math
import sys

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

#: The sampling densities ``density`` selects from.
DENSITIES = ("constant", "variable", "dual")

#: How far each partition turns its interleaves, as a fraction of the full turn
#: an interleaf covers: not at all, by the golden ratio ``1 / phi``, or by the tiny
#: golden angle ``1 / (phi + 1)``.
PARTITION_SHIFTS = {
    "none": 0.0,
    "golden": 2 / (1 + math.sqrt(5)),
    "tiny_golden": 2 / (3 + math.sqrt(5)),
}

NAME = "mprage_stack_of_spirals_3d"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
#: SLR design of the slab-selective pulse.
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
#: Duration of the nonselective hard pulse (s).
HARD_PULSE_DURATION = 0.5e-3
#: Fat methylene shift from water (ppm), converted against ``system.B0``
#: when the spectral-spatial pulse is built.
FAT_SHIFT_PPM = -3.4
#: Quadratic RF spoiling phase increment (degrees).
RF_SPOILING_INCREMENT_DEG = 117.0
#: Dephasing left on the partition axis at the end of each repetition, in
#: cycles across one voxel.
SPOILING_CYCLES = 4.0
#: Pacing of one three-plane navigator (s), and the most one recovery
#: carries: each takes a little longitudinal magnetisation from the volume
#: the recovery is restoring.
NAVIGATOR_TR = 100e-3
NAVIGATOR_COUNT = 5
#: Exponent of the normalised radius, for variable density.
VARIABLE_DENSITY_POWER = 2.0
#: Normalised radius of the dual-density transition.
TRANSITION_RADIUS = 0.5


def golden_order(n: int) -> list[int]:
    """Return a play order of ``n`` evenly spread angles whose every prefix is spread too.

    The ``t``-th angle played is the rank of ``t / phi`` (mod 1) among the
    first ``n`` such values, so the angles played by any time lie close to a
    golden-angle set and a train binned in time still covers the full turn.

    Parameters
    ----------
    n : int
        Angles to order.

    Returns
    -------
    list of int
        The angle played at each time, as an index into the evenly spread
        set.
    """
    positions = (np.arange(n) * (math.sqrt(5) - 1) / 2) % 1.0
    return np.argsort(np.argsort(positions, kind="stable"), kind="stable").tolist()


def mprage_stack_of_spirals3d(
    system: pp.Opts | None = None,
    *,
    fov: float = 256e-3,
    n: int = 256,
    fov_z: float = 176e-3,
    n_z: int = 176,
    flip_angle_deg: float = 9.0,
    te: float | None = None,
    esp: float | None = None,
    ti: float | None = 900e-3,
    tr: float | None = 2300e-3,
    readout_bandwidth_hz: float = 250e3,
    ry: int = 1,
    rz: int = 1,
    partial_fourier_z: float = 1.0,
    n_dummy: int = 1,
    excitation: str = "slab",
    partition_angle_shift: str = "golden",
    n_acs_z: int = 16,
    n_shots: int = 16,
    density: str = "constant",
    periphery_undersampling: float = 2.0,
    transition_speed: float = 12.0,
    navigator: bool = False,
) -> pp.Sequence:
    """3D MPRAGE on a stack of spirals: one inversion per partition, then its interleaves.

    Each shot is the inversion, a wait that puts the first interleaf's
    excitation centre at TI, one :class:`SpiralStackReadout` repetition per
    interleaf of one partition, and a recovery that makes every
    inversion-to-inversion interval the TR. Partitions are played in order.
    ``n_shots`` interleaves, spread evenly over a full turn, sample the centre
    of each plane at Nyquist, and every ``ry``-th of them is played in a golden
    order (:func:`golden_order`), so a train binned in time still covers the
    full turn; one solved interleaf serves every repetition, turned by a
    rotation extension. Acquisitions carry the interleaf as ``LIN`` and the
    partition as ``PAR``; under partition undersampling the central ``n_acs_z``
    partitions are acquired too, marked ``IMA``.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under the module's ``MAX_GRAD`` (80 mT/m) and
        ``MAX_SLEW`` (200 T/m/s). ``None`` is ``pypulseqpp.Opts()``.
    fov : float, default=0.256
        Isotropic in-plane field of view (m).
    n : int, default=256
        In-plane matrix size.
    fov_z : float, default=0.176
        Field of view along the partitions (m). The slab excited is
        ``fov_z`` thick.
    n_z : int, default=176
        Number of partitions.
    flip_angle_deg : float, default=9.0
        Readout excitation flip angle (degrees).
    te : float | None, default=None
        Echo time to the start of the outward path (s). ``None`` is as
        short as possible.
    esp : float | None, default=None
        Spacing of successive interleaf excitations (s). ``None`` is as
        short as the readout admits.
    ti : float | None, default=0.9
        Inversion time (s), from the inversion pulse's centre to the first
        interleaf's excitation. ``None`` is as short as the inversion module
        admits.
    tr : float | None, default=2.3
        Inversion-to-inversion interval (s). ``None`` leaves one raster of
        recovery after the train.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    ry : int, default=1
        Angular undersampling: one interleaf in every ``ry`` of the
        ``n_shots`` is played.
    rz : int, default=1
        Partition undersampling: one partition in every ``rz`` is
        acquired, the centre one among them.
    partial_fourier_z : float, default=1.0
        Fraction of the partition extent acquired, in ``[0.75, 1]``.
    n_dummy : int, default=1
        Whole shots played without acquiring before the first.
    excitation : {'slab', 'nonselective', 'spsp'}, default='slab'
        A slab-selective SLR pulse, a hard pulse, or a slab- and
        water-selective spectral-spatial pulse.
    partition_angle_shift : {'none', 'golden', 'tiny_golden'}, default='golden'
        How far each partition turns the interleaves past the previous
        one, as :data:`PARTITION_SHIFTS` names the fractions of a full
        turn.
    n_acs_z : int, default=16
        Fully sampled calibration partitions at the centre, acquired when
        ``rz > 1``.
    n_shots : int, default=16
        Interleaves that sample the centre of each plane at Nyquist.
    density : {'constant', 'variable', 'dual'}, default='constant'
        Constant pitch, a radial power-law transition to the periphery, or
        a logistic one.
    periphery_undersampling : float, default=2.0
        How much sparser the periphery is sampled than the centre, at
        least one. Unused at constant density.
    transition_speed : float, default=12.0
        Steepness of the dual-density transition.
    navigator : bool, default=False
        Play three-plane spiral navigators in the recovery after each
        shot, as many as it holds up to ``NAVIGATOR_COUNT`` and at least
        one, which the shortest TR holds.

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``excitation``, ``partition_angle_shift`` or ``density`` is
        unknown, an undersampling factor or ``periphery_undersampling`` is
        below one, ``partial_fourier_z`` is outside ``[0.75, 1]``, or the
        TE, the spacing, the TI or the TR is shorter than the shot takes.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.mprage_stack_of_spirals3D_sequence(
    ...     n=32, n_z=4, n_shots=4, ti=100e-3, tr=300e-3
    ... )
    >>> seq.check_timing()[0]
    True
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    if excitation not in tuple(sequences.Excitation):
        raise ValueError(
            f"excitation must be one of {[member.value for member in sequences.Excitation]}, got {excitation!r}"
        )
    if partition_angle_shift not in PARTITION_SHIFTS:
        raise ValueError(
            f"partition_angle_shift must be one of {tuple(PARTITION_SHIFTS)}, "
            f"got {partition_angle_shift!r}"
        )
    if density not in DENSITIES:
        raise ValueError(f"density must be one of {DENSITIES}, got {density!r}")
    if ry < 1 or rz < 1:
        raise ValueError(f"ry and rz must be at least 1, got {ry} and {rz}")
    if periphery_undersampling < 1:
        raise ValueError(
            f"periphery_undersampling must be at least 1, got {periphery_undersampling}"
        )
    if not 0.75 <= partial_fourier_z <= 1.0:
        raise ValueError(
            f"partial_fourier_z must lie in [0.75, 1], got {partial_fourier_z}"
        )

    inv = sequences.InversionPreparation(system, voxel_size_m=min(fov / n, fov_z / n_z))
    exc = sequences.make_excitation(
        system,
        excitation,
        flip_angle_deg,
        fov_z,
        duration_s=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        hard_duration_s=HARD_PULSE_DURATION,
        fat_shift_ppm=FAT_SHIFT_PPM,
    )
    gz = getattr(exc, "gz", None)
    # The centre is designed for n_shots interleaves and the periphery for
    # proportionally more, which is what spreads an interleaf's turns there.
    shaped = {}
    if density != "constant":
        shaped = {
            "inner_design_interleaves": n_shots,
            "outer_design_interleaves": n_shots * periphery_undersampling,
            "variable_density_power": VARIABLE_DENSITY_POWER,
            "transition_radius": TRANSITION_RADIUS,
            "transition_speed": transition_speed,
        }
    ro = sequences.SpiralStackReadout(
        system,
        exc.rf,
        gz,
        fov=fov,
        matrix=n,
        fov_z=fov_z,
        matrix_z=n_z,
        design_interleaves=n_shots,
        density=density,
        te=te,
        tr=esp,
        readout_bandwidth_hz=readout_bandwidth_hz,
        spoiling_cycles=SPOILING_CYCLES,
        **shaped,
    )
    spacing = ro.duration

    # An interleaf covers a full turn, which the n_shots divide evenly.
    span = 2 * np.pi
    angles = span * np.arange(0, n_shots, ry) / n_shots
    arms = golden_order(len(angles))
    shift = PARTITION_SHIFTS[partition_angle_shift] * span
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        n_z, rz, n_acs_z, partial_fourier=partial_fourier_z
    )
    sampled = set(calibrating)
    sampled.update(imaging)
    partitions = sorted(sampled)
    calibration = set(calibrating)
    rotations: dict[float, object] = {}

    raster = system.block_duration_raster
    inversion_tail = inv.duration - (inv.rf_prep.delay + inv.rf_prep.center)
    ti_floor = inversion_tail + ro.rf.delay + ro.rf.center
    if ti is None:
        ti = ti_floor + raster
    elif ti < ti_floor + raster - 1e-9:
        raise ValueError(
            f"the requested TI of {ti * 1e3:.3f} ms is shorter than the "
            f"{(ti_floor + raster) * 1e3:.3f} ms the inversion takes"
        )
    wait_ti = pp.make_delay(pp.round_to_raster(ti - ti_floor, raster))
    inversion_time = ti_floor + wait_ti.delay
    body = inv.duration + wait_ti.delay + len(arms) * spacing
    spiral_navigator = None
    if navigator:
        spiral_navigator = sequences.SpiralNavigator(system, navigator_tr=NAVIGATOR_TR)
    if tr is None:
        # The shortest TR holds the shot and, where asked, one navigator.
        navigator_duration = 0.0
        if navigator:
            navigator_duration = spiral_navigator.duration
        tr = body + navigator_duration + raster
    recovery = tr - body
    if recovery < raster - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{(body + raster) * 1e3:.3f} ms one shot takes"
        )
    # Navigators ride in the recovery, where they cost no scan time.
    n_navigators, navigating = 0, 0.0
    if navigator:
        n_navigators = spiral_navigator.fit(
            recovery - raster + 1e-9, "auto", limit=NAVIGATOR_COUNT
        )
        if n_navigators == 0:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms leaves no room after "
                f"the {body * 1e3:.3f} ms shot for the "
                f"{spiral_navigator.duration * 1e3:.3f} ms navigator"
            )
        navigating = n_navigators * spiral_navigator.duration
    wait_recovery = pp.make_delay(pp.round_to_raster(recovery - navigating, raster))
    repetition_time = body + navigating + wait_recovery.delay
    # After the navigators, the recovery lengthens the delay that ends them,
    # so a shot ends on one pure delay.
    ending = [(wait_recovery,)]
    if n_navigators:
        ending = spiral_navigator.train(n_navigators, wait_recovery.delay)

    seq = pp.Sequence(system)
    labels = sequences.Labels()

    def rotation(arm: int, partition: int):
        """Return the rotation extension turning ``arm`` at ``partition``.

        The extension is shared between shots at the same angle.
        """
        angle = float((angles[arm] + partition * shift) % span)
        key = round(angle, 12)
        if key not in rotations:
            rotations[key] = pp.make_rotation(angle)
        return rotations[key]

    def kernel(partition: int | None, phases) -> None:
        """Add one inversion-prepared shot of every interleaf at ``partition``.

        ``partition=None`` plays a dummy at the centre partition. ``phases``
        are the RF-spoiling phases (rad) of its repetitions. The readout's
        blocks after the pulse are played as it laid them out, with the
        partition encode scaled and every block that drives an in-plane
        gradient turned to the interleaf's angle.
        """
        acquire = partition is not None
        z = n_z // 2
        if partition is not None:
            z = partition
        kz = (z - n_z // 2) / (n_z / 2)
        encoded = {id(ro.gz_enc): pp.scale_grad(ro.gz_enc, kz)}
        if acquire:
            flags = {}
            if n_dummy:
                flags["ONCE"] = 0
            flags.update(PAR=z, IMA=z in calibration)
        else:
            flags = {"ONCE": 1}

        seq.add_block(inv.rf_prep, *labels(**flags))
        seq.add_block(inv.gz_spoil)
        seq.add_block(wait_ti)
        for arm, phase in zip(arms, phases, strict=True):
            exc.rf.phase_offset = phase
            ro.adc.phase_offset = phase
            turn = rotation(arm, z)
            events = [exc.rf]
            if gz is not None:
                events.append(gz)
            seq.add_block(*events)
            for block in ro.blocks[1:]:
                events = []
                has_adc = False
                for event in block:
                    if event is ro.adc:
                        has_adc = True
                    if acquire or event is not ro.adc:
                        events.append(encoded.get(id(event), event))
                if acquire and has_adc:
                    events += labels(LIN=arm)
                in_plane = False
                for event in events:
                    if getattr(event, "channel", None) in ("x", "y"):
                        in_plane = True
                if in_plane:
                    events.append(turn)
                seq.add_block(*events)
        for block in ending:
            seq.add_block(*block)

    # The dummy shots, then every acquired partition in order.
    played = [None] * n_dummy + partitions
    schedule = pp.make_rf_spoiling_schedule(
        len(played) * len(arms), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
    ).reshape(len(played), len(arms))
    for partition, phases in zip(played, schedule, strict=True):
        kernel(partition, phases)

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    definitions = {
        "FOV": [fov, fov, fov_z],
        "Matrix": [n, n, n_z],
        "Name": NAME,
        "TE": ro.echo_time,
        "TR": repetition_time,
        "TI": inversion_time,
        "EchoSpacing": spacing,
        "EchoTrainLength": len(arms),
        "Trajectory": "stack_of_spirals",
        "Excitation": excitation,
        "NumArms": len(angles),
        "PartitionAngleShift": partition_angle_shift,
        "kSpaceCenterPartition": n_z // 2,
        "kSpaceCenterSample": ro.center_sample,
        "SliceThickness": fov_z,
    }
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


main = mprage_stack_of_spirals3d

if __name__ == "__main__":
    raise SystemExit(
        cli.run(main, sys.argv[1:], default_output="mprage_stack_of_spirals_3d.seq")
    )
