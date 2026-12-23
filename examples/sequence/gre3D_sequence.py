"""RF-spoiled 3D Cartesian gradient echo."""

from __future__ import annotations

import sys
from enum import Enum

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

NAME = "gre_3d"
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


class Sampling(str, Enum):
    """The view supports ``sampling`` selects from (:func:`~pypulseqpp.make_cartesian_plane_sampling`)."""

    LATTICE = "lattice"
    POISSON = "poisson"


def gre3d(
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
) -> pp.Sequence:
    """RF-spoiled 3D Cartesian gradient echo.

    One line is acquired per repetition. Lines are phase-encoded along y and z
    using a CAIPIRINHA lattice containing the centre of k-space or a
    Poisson-disc sampling pattern, optionally restricted to an elliptical
    support. For undersampled acquisitions, the fully sampled rectangular or
    elliptical calibration region is acquired first and marked ``IMA``. In
    wave-CAIPI acquisitions, calibration is acquired without wave encoding and
    marked ``REF``. For each line, its selected partitions are acquired
    consecutively.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, capped at the module's ``MAX_GRAD`` (80 mT/m) and ``MAX_SLEW``
        (200 T/m/s). ``None`` uses ``pypulseqpp.Opts()``.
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
        Echo time (s). ``None`` selects the minimum achievable TE.
    tr : float | None, default=None
        Repetition time (s), one per excitation. ``None`` is as short as
        possible.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    ry, rz : int, default=1
        Undersampling along the phase and the partition encode.
    caipi_shift : int, default=0
        CAIPIRINHA shift: partitions by which the lattice is displaced per
        acquired line, in ``[0, rz)``.
    partial_fourier_x : float, default=1.0
        Fraction of the echo acquired, in ``[0.75, 1]``. Truncates the samples
        before the echo, which shortens the minimum TE.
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
        Acquire only the views inside the ellipse inscribed in the ``n_y x n_z`` grid;
        off, the whole grid.
    elliptical_acs : bool, default=False
        Fully sample the ellipse inscribed in the ``n_acs_y x n_acs_z``
        calibration rectangle instead of the full rectangle.
    sampling : {'lattice', 'poisson'}, default='lattice'
        Views outside the calibration region: CAIPIRINHA lattice or Poisson disc at ``ry
        * rz``.
    wave : {'phase', 'partition', 'both'}, default='both'
        Wave-CAIPI channels: a sine on y, a cosine on z, or both.
    wave_cycles : int, default=8
        Wave periods across the sampling window; zero plays no wave.
    wave_amplitude : float, default=0.0
        Requested peak wave-encoding gradient amplitude (T/m); zero, the
        default, plays no wave. The slew rate may lower it.

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``excitation`` is unknown, a partial Fourier fraction is outside
        ``[0.75, 1]``, an undersampling factor is below one,
        ``caipi_shift`` is outside ``[0, rz)``, ``sampling`` or ``wave``
        names no scheme, or the TE or TR is shorter than the readout takes.

    Notes
    -----
    ``elliptical_sampling``: the calibration region is acquired whole either way.

    ``wave``: with wave-encoding gradients the calibration region is acquired again
    first without them, marked ``REF``, and no wave-encoded view is marked ``IMA``.

    ``sampling``: the variable-density Poisson-disc draw serves compressed sensing and
    is seeded with 0, so a protocol always plays the same views. ``caipi_shift`` applies
    to the lattice only.


    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.gre3D_sequence(n_x=32, n_y=16, n_z=4)
    >>> seq.check_timing()[0]
    True
    >>> seq.definitions["Matrix"], seq.definitions["Name"]
    ([32.0, 16.0, 4.0], 'gre_3d')
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    if excitation not in tuple(sequences.Excitation):
        raise ValueError(
            f"excitation must be one of {[member.value for member in sequences.Excitation]}, got {excitation!r}"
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
    if sampling not in tuple(Sampling):
        raise ValueError(
            f"sampling must be one of {[member.value for member in Sampling]}, got {sampling!r}"
        )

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
    )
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
    waves = []
    for name in ("gy_wave", "gz_wave"):
        gradient = getattr(ro, name, None)
        if gradient is not None:
            waves.append(gradient)
    no_waves = [pp.scale_grad(g, 0.0) for g in waves]
    reference_views = views[: len(calibration)] if waves else []
    repetition_time = ro.duration
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(repetition_time, flip_angle_deg)

    seq, labels = pp.Sequence(system), sequences.Labels()

    def kernel(
        view: tuple[int, int] | None, phase: float, reference: bool = False
    ) -> None:
        """Add one excitation at ``(line, partition)``.

        ``view=None`` plays a dummy; ``reference`` plays the view wave-free.
        """
        rf = exc.rf
        rf.phase_offset = phase
        ro.adc.phase_offset = phase

        if view is None:
            ky = kz = 0.0
            label_events = labels(ONCE=1)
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
        played_waves = no_waves if reference else waves

        excitation_events = [rf]
        if gz is not None:
            excitation_events.append(gz)
        seq.add_block(*excitation_events, *label_events)
        wait_te = getattr(ro, "wait_te", None)
        if wait_te is not None:
            seq.add_block(wait_te)
        seq.add_block(
            ro.gx_pre, pp.scale_grad(ro.gy_pre, ky), pp.scale_grad(ro.gz_pre, kz)
        )
        readout_events = [ro.gx, *played_waves]
        if view is not None:
            readout_events.append(ro.adc)
        seq.add_block(*readout_events)
        seq.add_block(
            ro.gx_spoil, pp.scale_grad(ro.gy_rew, ky), pp.scale_grad(ro.gz_rew, kz)
        )
        wait_tr = getattr(ro, "wait_tr", None)
        if wait_tr is not None:
            seq.add_block(wait_tr)

    played = [None] * n_dummy + reference_views + list(views)
    is_reference = [False] * len(played)
    for i in range(n_dummy, n_dummy + len(reference_views)):
        is_reference[i] = True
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
        "TE": ro.echo_time,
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


main = gre3d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="gre_3d.seq"))
