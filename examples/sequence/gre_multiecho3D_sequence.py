"""RF-spoiled multi-echo 3D Cartesian gradient echo."""

from __future__ import annotations

import sys

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

NAME = "gre_multiecho_3d"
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
#: Dephasing left on the readout axis at the end of each repetition, in
#: cycles across one voxel.
SPOILING_CYCLES = 4.0
#: The view supports ``sampling`` selects from
#: (:func:`~pypulseqpp.make_cartesian_plane_sampling`).
SAMPLINGS = ("lattice", "poisson")


def gre_multiecho3d(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 220e-3,
    fov_y: float = 220e-3,
    fov_z: float = 128e-3,
    n_x: int = 128,
    n_y: int = 128,
    n_z: int = 64,
    flip_angle_deg: float = 12.0,
    te: float | None = None,
    tr: float | None = None,
    n_echoes: int = 4,
    readout_bandwidth_hz: float = 250e3,
    ry: int = 1,
    rz: int = 1,
    caipi_shift: int = 0,
    partial_fourier_x: float = 1.0,
    partial_fourier_y: float = 1.0,
    partial_fourier_z: float = 1.0,
    n_dummy: int | None = None,
    excitation: str = "slab",
    readout_oversampling: float = 2.0,
    n_acs_y: int = 24,
    n_acs_z: int = 16,
    elliptical_sampling: bool = True,
    elliptical_acs: bool = False,
    sampling: str = "lattice",
    wave: str = "both",
    wave_cycles: int = 8,
    wave_amplitude: float = 0.0,
    echo_spacing: float | None = None,
    flyback: bool = True,
    echo_shift: int = 0,
) -> pp.Sequence:
    """RF-spoiled multi-echo 3D Cartesian gradient echo.

    One line per repetition, read at ``n_echoes`` echo times: monopolar, with a
    flyback rewinder after every echo but the last, or bipolar, with even
    echoes read backwards. Each acquisition carries its echo index as ``ECO``,
    and every echo but the first ``NOPRESCAN``: the receive-gain prescan
    calibrates on the first, the strongest.
    Lines are phase-encoded along y and z over a CAIPIRINHA lattice that always
    holds the centre of k-space, or a Poisson-disc draw, optionally cropped to
    an ellipse. Under
    undersampling the fully sampled calibration region, a rectangle or an
    ellipse, leads, marked ``IMA``; under wave-CAIPI it is first acquired
    wave-free and marked ``REF``. Lines are played in order, each line's
    partitions one after another.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under the module's ``MAX_GRAD`` (80 mT/m) and
        ``MAX_SLEW`` (200 T/m/s). ``None`` is ``pypulseqpp.Opts()``.
    fov_x : float, default=0.22
        Field of view along the readout (m).
    fov_y : float, default=0.22
        Field of view along the phase encode (m).
    fov_z : float, default=0.128
        Field of view along the partition encode (m). The slab excited is
        ``fov_z`` thick.
    n_x : int, default=128
        Matrix size along the readout.
    n_y : int, default=128
        Matrix size along the phase encode.
    n_z : int, default=64
        Matrix size along the partition encode.
    flip_angle_deg : float, default=12.0
        Excitation flip angle (degrees).
    te : float | None, default=None
        First echo time (s). ``None`` is as short as the readout admits.
    tr : float | None, default=None
        Repetition time (s), one per excitation. ``None`` is as short as
        possible.
    n_echoes : int, default=4
        Echoes per excitation.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    ry, rz : int, default=1
        Undersampling along the phase and the partition encode.
    caipi_shift : int, default=0
        CAIPIRINHA shift: partitions by which the lattice is displaced per
        acquired line, in ``[0, rz)``.
    partial_fourier_x : float, default=1.0
        Fraction of the echo acquired, in ``[0.75, 1]``. A bipolar train
        needs a full echo.
    partial_fourier_y, partial_fourier_z : float, default=1.0
        Fraction of the phase- and partition-encode extent acquired, in
        ``[0.75, 1]``.
    n_dummy : int | None, default=None
        Non-acquiring repetitions before the first view.
        ``None`` plays as many as bring the steady state within 1 % (:func:`~pypulseqpp.sequences.steady_state_dummies`).
    excitation : {'slab', 'nonselective', 'spsp'}, default='slab'
        A slab-selective SLR pulse, a hard pulse, or a slab- and
        water-selective spectral-spatial pulse.
    readout_oversampling : float, default=2.0
        Readout oversampling factor, at least one.
    n_acs_y : int, default=24
        Extent of the fully sampled calibration region along the phase encode,
        acquired ahead of the rest when undersampled.
    n_acs_z : int, default=16
        Extent of the fully sampled calibration region along the partition
        encode, acquired ahead of the rest when undersampled.
    elliptical_sampling : bool, default=True
        Acquire only the views inside the ellipse inscribed in the
        ``n_y x n_z`` grid; off, the whole grid. The calibration region is
        acquired whole either way.
    elliptical_acs : bool, default=False
        Make the calibration region the ellipse inscribed in the
        ``n_acs_y x n_acs_z`` rectangle rather than the rectangle.
    sampling : {'lattice', 'poisson'}, default='lattice'
        Views outside the calibration region: the CAIPIRINHA lattice, or a
        variable-density Poisson-disc draw at the undersampling ``ry * rz``,
        for a compressed-sensing reconstruction. The draw is seeded with 0, so
        a protocol always plays the same views. ``caipi_shift`` applies to the
        lattice only.
    wave : {'phase', 'partition', 'both'}, default='both'
        Wave-CAIPI channels: a sine on y, a cosine on z, or both. With
        wave-encoding gradients the calibration region is acquired again
        first without them, marked ``REF``, and no wave-encoded view is
        marked ``IMA``.
    wave_cycles : int, default=8
        Wave periods across the sampling window; zero plays no wave.
    wave_amplitude : float, default=0.0
        Requested peak wave-encoding gradient amplitude (T/m); zero, the
        default, plays no wave. The slew rate may lower it.
    echo_spacing : float | None, default=None
        Echo spacing (s). ``None`` is as short as the readout admits; a
        longer one adds a delay after every echo but the last, following
        the flyback rewinder of a monopolar train.
    flyback : bool, default=True
        Monopolar echo train, rewound after every echo but the last so
        every echo is read the same way; off, a bipolar train. A bipolar
        train has a shorter echo spacing and reads even echoes backwards.
    echo_shift : int, default=0
        Partitions, in ``[0, rz)``, by which each echo's lattice is displaced
        from the previous echo's, so that the echoes of an undersampled view
        read different partitions and together fill the lattice's holes. Echo
        ``e`` of a view outside the calibration region reads partition
        ``p + (e * echo_shift) % rz``, less ``rz`` past the last partition;
        a blip under each flyback steps between them and the rewinder unwinds
        the last. Calibration views, and the wave-free reference views, read
        one partition throughout. Needs a monopolar train.

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``excitation`` is unknown, a partial Fourier fraction is outside
        ``[0.75, 1]``, an undersampling factor is below one,
        ``caipi_shift`` or ``echo_shift`` is outside ``[0, rz)``, ``echo_shift``
        is given a bipolar train, ``sampling`` or ``wave``
        names no scheme, the TE, TR or echo spacing is shorter than the
        readout takes, or a bipolar train is given a partial echo or an odd
        sample count.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.gre_multiecho3D_sequence(n_x=32, n_y=16, n_z=4, n_echoes=3)
    >>> seq.check_timing()[0]
    True
    >>> len(seq.definitions["TE"]), seq.definitions["Name"]
    (3, 'gre_multiecho_3d')
    """
    system = pp.cap_system(
        pp.Opts() if system is None else system,
        max_grad=MAX_GRAD,
        max_slew=MAX_SLEW,
    )
    if excitation not in sequences.EXCITATIONS:
        raise ValueError(
            f"excitation must be one of {sequences.EXCITATIONS}, got {excitation!r}"
        )
    for name, fraction in (
        ("partial_fourier_x", partial_fourier_x),
        ("partial_fourier_y", partial_fourier_y),
        ("partial_fourier_z", partial_fourier_z),
    ):
        if not 0.75 <= fraction <= 1.0:
            raise ValueError(f"{name} must lie in [0.75, 1], got {fraction}")
    if ry < 1 or rz < 1:
        raise ValueError(f"ry and rz must be at least 1, got {ry} and {rz}")
    if not 0 <= caipi_shift < rz:
        raise ValueError(f"caipi_shift must lie in [0, {rz}), got {caipi_shift}")
    if not 0 <= echo_shift < rz:
        raise ValueError(f"echo_shift must lie in [0, {rz}), got {echo_shift}")
    # Echoes that would all read one partition need no blip.
    shifting = bool(echo_shift) and n_echoes > 1
    if shifting and not flyback:
        raise ValueError(
            "echo_shift steps the partition under the flyback between echoes; "
            "a bipolar train has no flyback to carry it"
        )
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {SAMPLINGS}, got {sampling!r}")

    fov = (fov_x, fov_y, fov_z)
    matrix = (n_x, n_y, n_z)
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
    ro = sequences.LineReadout3D(
        system,
        exc.rf,
        gz,
        fov=fov,
        matrix=matrix,
        te=te,
        tr=tr,
        partial_echo=partial_fourier_x,
        oversampling=readout_oversampling,
        readout_bandwidth_hz=readout_bandwidth_hz,
        spoiling_cycles=SPOILING_CYCLES,
        wave=wave,
        wave_cycles=wave_cycles,
        wave_amplitude=wave_amplitude,
        n_echoes=n_echoes,
        flyback=flyback,
        echo_spacing=echo_spacing,
        # Successive echoes step by echo_shift, or by echo_shift - rz where
        # the later one wraps back below the last partition.
        echo_blip=max(echo_shift, rz - echo_shift) if shifting else 0,
    )
    echo_times = [ro.echo_time + i * ro.echo_spacing for i in range(n_echoes)]
    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        caipi_shift=caipi_shift,
        partial_fourier=(partial_fourier_y, partial_fourier_z),
        elliptical=elliptical_sampling,
        elliptical_acs=elliptical_acs,
        sampling=sampling,
    )
    # The calibration rectangle leads, so a reconstruction can
    # estimate coil sensitivities while the rest is still arriving.
    views = [*calibrating, *imaging]
    calibration = set(calibrating)
    # A wave-encoded view calibrates nothing, so with the wave on the
    # calibration region is acquired again wave-free ahead of the scan.
    waves = [
        gradient
        for gradient in (
            getattr(ro, "gy_wave", None),
            getattr(ro, "gz_wave", None),
        )
        if gradient is not None
    ]
    no_waves = [pp.scale_grad(g, 0.0) for g in waves]
    reference_views = views[: len(calibration)] if waves else []
    repetition_time = ro.duration
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(repetition_time, flip_angle_deg)

    seq, labels = pp.Sequence(system), sequences.Labels()

    def echo_partitions(view: tuple[int, int]) -> list[int]:
        """Partition each echo of an imaging view reads."""
        partition = view[1]
        if not shifting or view in calibration:
            return [partition] * n_echoes
        out = []
        for echo in range(n_echoes):
            shifted = partition + (echo * echo_shift) % rz
            out.append(shifted - rz if shifted >= n_z else shifted)
        return out

    def kernel(
        view: tuple[int, int] | None, phase: float, reference: bool = False
    ) -> None:
        """Add one excitation and its echo train.

        ``view=None`` plays a dummy; ``reference`` plays the view wave-free.
        """
        rf = exc.rf
        rf.phase_offset = phase
        ro.adc.phase_offset = phase

        if view is None:
            ky = kz = 0.0
            label_events = labels(ONCE=1)
            partitions = None
        else:
            line, partition = view
            ky = (line - n_y // 2) / (n_y / 2)
            kz = (partition - n_z // 2) / (n_z / 2)
            if waves:
                flags = {"REF": reference, "IMA": False, "SEG": not reference}
            else:
                is_calibration = view in calibration
                flags = {"IMA": is_calibration, "SEG": not is_calibration}
            label_events = labels(LIN=line, PAR=partition, **flags, ONCE=0)
            partitions = [partition] * n_echoes if reference else echo_partitions(view)
        played_waves = no_waves if reference else waves

        seq.add_block(rf, *([] if gz is None else [gz]), *label_events)
        wait_te = getattr(ro, "wait_te", None)
        if wait_te is not None:
            seq.add_block(wait_te)
        seq.add_block(
            ro.gx_pre, pp.scale_grad(ro.gy_pre, ky), pp.scale_grad(ro.gz_pre, kz)
        )
        for echo in range(n_echoes):
            step = (
                0
                if partitions is None or not echo
                else (partitions[echo] - partitions[echo - 1])
            )
            if echo and flyback and shifting:
                blip = pp.scale_grad(
                    ro.gz_blip, step / max(echo_shift, rz - echo_shift)
                )
                seq.add_block(ro.gx_flyback, blip)
            elif echo and flyback:
                seq.add_block(ro.gx_flyback)
            if echo and hasattr(ro, "wait_esp"):
                seq.add_block(ro.wait_esp)
            lobe = ro.gx if flyback or echo % 2 == 0 else ro.gx_rev
            if view is None:
                seq.add_block(lobe, *played_waves)
            else:
                seq.add_block(
                    lobe,
                    *played_waves,
                    ro.adc,
                    *labels(PAR=partitions[echo], ECO=echo, NOPRESCAN=int(echo > 0)),
                )
        if partitions is not None:
            kz = (partitions[-1] - n_z // 2) / (n_z / 2)
        seq.add_block(
            ro.gx_spoil, pp.scale_grad(ro.gy_rew, ky), pp.scale_grad(ro.gz_rew, kz)
        )
        wait_tr = getattr(ro, "wait_tr", None)
        if wait_tr is not None:
            seq.add_block(wait_tr)

    played = [None] * n_dummy + reference_views + list(views)
    is_reference = [False] * len(played)
    is_reference[n_dummy : n_dummy + len(reference_views)] = [True] * len(
        reference_views
    )
    phases = pp.make_rf_spoiling_schedule(
        len(played), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
    )
    for view, reference, phase in zip(played, is_reference, phases, strict=True):
        kernel(view, phase, reference)

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    definitions = {
        "FOV": list(fov),
        "Matrix": [n_x, n_y, n_z],
        "Name": NAME,
        "TE": echo_times,
        "TR": repetition_time,
        "Excitation": excitation,
        "kSpaceCenterLine": n_y // 2,
        "kSpaceCenterPartition": n_z // 2,
        "kSpaceCenterSample": ro.center_sample,
        "SliceThickness": fov[2],
    }
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


main = gre_multiecho3d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="gre_multiecho_3d.seq"))
