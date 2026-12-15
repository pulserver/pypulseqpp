"""3D Cartesian spin echo."""

from __future__ import annotations

import sys

import pypulseqpp as pp
from pypulseqpp import cli, sequences

NAME = "se_3d"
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
#: Dephasing each crusher beside the refocusing pulse winds, in cycles
#: across one voxel.
CRUSHER_CYCLES = 4.0


def se3d(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 220e-3,
    fov_y: float = 220e-3,
    fov_z: float = 128e-3,
    n_x: int = 128,
    n_y: int = 128,
    n_z: int = 64,
    te: float | None = None,
    tr: float | None = 100e-3,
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
    wave: str = "both",
    wave_cycles: int = 8,
    wave_amplitude: float = 0.0,
) -> pp.Sequence:
    """3D Cartesian spin echo: one ``(line, partition)`` view per excitation.

    A 90 from the selected excitation, a nonselective 180 between crushers
    half a TE later, and one line phase-encoded along y and z at the echo. The
    views are chosen and ordered as :mod:`gre3D_sequence` chooses them.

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
    te : float | None, default=None
        Echo time (s), excitation centre to echo, with the refocusing
        pulse at its midpoint. ``None`` is as short as possible.
    tr : float | None, default=0.1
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
        before the echo.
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

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``excitation`` is unknown, a partial Fourier fraction is outside
        ``[0.75, 1]``, an undersampling factor is below one,
        ``caipi_shift`` is outside ``[0, rz)``, ``wave`` names no wave
        mode, or the TE or TR is shorter than the pulses and the readout
        take.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.se3D_sequence(n_x=32, n_y=8, n_z=4, tr=None)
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

    fov = (fov_x, fov_y, fov_z)
    matrix = (n_x, n_y, n_z)
    exc = sequences.make_excitation(
        system,
        excitation,
        90.0,
        fov_z,
        duration_s=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        hard_duration_s=HARD_PULSE_DURATION,
        fat_shift_ppm=FAT_SHIFT_PPM,
    )
    gz = getattr(exc, "gz", None)
    ref = sequences.NonSelectiveRefocusing(system, spoiling_cycles=CRUSHER_CYCLES)

    # TE is solved in two halves about the 180. The readout owns the second
    # but counts it through a block holding the 180 alone, where the
    # refocusing module plays the 180 and then its crusher: the readout's
    # half is shortened by what that crusher adds.
    raster = system.block_duration_raster
    rf = ref.rf_ref
    rf_tail = pp.ceil_to_raster(pp.calc_duration(rf), raster) - rf.delay - rf.center
    crusher = ref.duration - ref.center - rf_tail
    half_floor = exc.duration - exc.center + ref.center

    def readout(half_te: float | None):
        readout_te = None
        if half_te is not None:
            readout_te = half_te - crusher
        return sequences.LineReadout3D(
            system,
            rf,
            None,
            fov=fov,
            matrix=matrix,
            te=readout_te,
            partial_echo=partial_fourier_x,
            oversampling=readout_oversampling,
            readout_bandwidth_hz=readout_bandwidth_hz,
            wave=wave,
            wave_cycles=wave_cycles,
            wave_amplitude=wave_amplitude,
        )

    te_min = 2 * max(readout(None).echo_time + crusher, half_floor)
    if te is not None and te < te_min - 1e-9:
        raise ValueError(
            f"TE {te * 1e3:.2f} ms is shorter than the {te_min * 1e3:.2f} ms "
            "the excitation and the readout admit"
        )
    # The 180 must sit midway, so both halves are solved on the block raster:
    # the excitation half waits a whole number of rasters, and the readout
    # is asked for the same span.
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

    # The readout's first block, the 180 alone, is not played.
    length = (
        exc.duration
        + wait
        + ref.duration
        + ro.duration
        - pp.ceil_to_raster(pp.calc_duration(rf), raster)
    )
    # The readout holds the silence it ends a repetition on
    # (``Opts.segment_dead_time`` plus ``segment_ringdown_time``) in its duration; each shot plays it in the delay
    # that closes it.
    quiet = 0.0
    if hasattr(ro, "wait_tr"):
        quiet = pp.calc_duration(ro.wait_tr)
    wait_tr = None
    if quiet:
        wait_tr = pp.make_delay(quiet)
    if tr is not None:
        if tr < length - 1e-9:
            raise ValueError(
                f"TR {tr * 1e3:.1f} ms is shorter than one repetition takes "
                f"({length * 1e3:.1f} ms)"
            )
        pad = pp.round_to_raster(tr - length, raster)
        if pad > 0:
            wait_tr = pp.make_delay(quiet + pad)
            length += pad
    repetition_time = length
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(repetition_time, 90.0)

    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        caipi_shift=caipi_shift,
        partial_fourier=(partial_fourier_y, partial_fourier_z),
        elliptical=elliptical_sampling,
        elliptical_acs=elliptical_acs,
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
    reference_views = []
    if waves:
        reference_views = views[: len(calibration)]

    seq = pp.Sequence(system)
    labels = sequences.Labels()

    def kernel(view: tuple[int, int] | None, reference: bool = False) -> None:
        """Add one spin echo encoding ``(line, partition)``.

        ``None`` plays a dummy; ``reference`` plays the view wave-free.
        """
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
        played_waves = waves
        if reference:
            played_waves = no_waves

        events = [exc.rf]
        if gz is not None:
            events.append(gz)
        seq.add_block(*events, *label_events)
        if wait_half_te is not None:
            seq.add_block(wait_half_te)
        for block in ref.blocks:
            seq.add_block(*block)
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
        if wait_tr is not None:
            seq.add_block(wait_tr)

    for _ in range(n_dummy):
        kernel(None)
    for view in reference_views:
        kernel(view, reference=True)
    for view in views:
        kernel(view)

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    definitions = {
        "FOV": list(fov),
        "Matrix": [n_x, n_y, n_z],
        "Name": NAME,
        "TE": echo_time,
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


main = se3d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="se_3d.seq"))
