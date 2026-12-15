"""3D Cartesian fast spin echo with constant or Busse refocusing trains."""

from __future__ import annotations

import math
import sys
from enum import Enum

import numpy as np

import pypulseqpp as pp
from pypulseqpp import cli, sequences

EXCITATIONS = (sequences.Excitation.NONSELECTIVE, sequences.Excitation.SLAB)


class Ordering(str, Enum):
    """The view orders ``ordering`` selects from."""

    RADIAL = "radial"
    SHUFFLING = "shuffling"
    BUSSE_RADIAL = "busse_radial"


class Modulation(str, Enum):
    """The refocusing trains ``flip_modulation`` selects from."""

    CONSTANT = "constant"
    BUSSE = "busse"


NAME = "fse_3d"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
#: SLR design of the slab-selective excitation.
PULSE_DURATION = 1e-3
TIME_BW_PRODUCT = 4.0
#: Duration of the nonselective hard pulses (s): every refocusing pulse, and
#: the excitation of a nonselective train.
HARD_PULSE_DURATION = 0.5e-3
#: Dephasing each crusher beside a refocusing pulse winds on the readout
#: axis, in cycles across one voxel.
CRUSHER_CYCLES = 1.0
#: Seed of the shuffled order and of its Poisson-disc views.
SHUFFLE_SEED = 0
#: Pacing of one three-plane navigator (s), and the most one TR wait
#: carries: each takes a little longitudinal magnetisation from the volume
#: the wait is restoring.
NAVIGATOR_TR = 100e-3
NAVIGATOR_COUNT = 5
#: Tissues ``busse_optimize`` fits the train for (ms): cartilage,
#: muscle and synovial fluid.
DESIGN_T1_MS = (1200.0, 1420.0, 3600.0)
DESIGN_T2_MS = (35.0, 30.0, 250.0)
#: The two tissues, brighter first, whose difference at the TE echo is the
#: contrast the design keeps, and how much it weighs against sharpness.
DESIGN_CONTRAST = (2, 0)
DESIGN_B1_SCALES = (0.8, 1.0, 1.2)


def fse3d(
    system: pp.Opts | None = None,
    *,
    fov_x: float = 160e-3,
    fov_y: float = 160e-3,
    fov_z: float = 160e-3,
    n_x: int = 320,
    n_y: int = 240,
    n_z: int = 240,
    te: float | None = 28e-3,
    tr: float = 1800e-3,
    etl: int = 45,
    refocusing_angle_deg: float = 180.0,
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
    esp: float | None = None,
    crusher_cycles: float = 1.0,
    n_acs_y: int = 24,
    n_acs_z: int = 16,
    elliptical_acs: bool = False,
    ordering: str = "radial",
    flip_modulation: str = "constant",
    busse_minimum_angle_deg: float = 25.0,
    busse_centre_angle_deg: float = 70.0,
    busse_maximum_angle_deg: float = 120.0,
    busse_startup_echoes: int = 6,
    busse_centre_echo: int | None = None,
    busse_effective_te: float | None = None,
    busse_initial_decay: float = 1.3,
    busse_optimize: bool = False,
    wave: str = "both",
    wave_cycles: int = 8,
    wave_amplitude: float = 0.0,
    navigator: bool = False,
) -> pp.Sequence:
    """3D Cartesian fast spin echo: one CPMG train per excitation over a (ky, kz) grid.

    Only views inside the inscribed ky-kz ellipse are sampled. ``radial``
    reads the views in PCLO order, the centre of k-space at the TE echo.
    ``shuffling`` selects a variable-density Poisson-disc support and
    assigns its views to echoes with
    :func:`~pypulseqpp.make_complementary_order`, so that each echo is a
    Poisson-disc pattern of its own and neighbouring echoes complement each
    other (T2 Shuffling, Tamir et al., Magn Reson Med 2017;77:180-195, with
    complementary Poisson-disc sampling, Levine et al., Magn Reson Med
    2017;77:1774-1785), for an echo-resolved reconstruction. Every
    acquisition carries its line and partition as ``LIN`` and ``PAR``, and,
    shuffled, its echo, the contrast an echo-resolved reconstruction
    resolves, as ``ECO``; calibration views are marked ``IMA``; under
    wave-CAIPI the calibration region is first acquired wave-free in trains
    of its own, marked ``REF``.

    The refocusing angle is constant, or, under ``busse``, the train of
    :func:`~pypulseqpp.make_busse_schedule`: prescribed PSS coherence and
    inverse EPG, with six unacquired startup echoes by default. Its centre is
    halfway through the acquired train unless explicitly prescribed. All
    trains have ``etl`` echoes: the unsampled views nearest the k-space
    centre are added until the views fill a whole number of trains.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under the module's ``MAX_GRAD`` (80 mT/m) and
        ``MAX_SLEW`` (200 T/m/s). ``None`` is ``pypulseqpp.Opts()``.
    fov_x, fov_y, fov_z : float, default=0.16
        Fields of view along the readout, the phase encode and the partition
        encode, in that order (m). The slab excited is ``fov_z`` thick.
    n_x : int, default=320
        Matrix size along the readout.
    n_y : int, default=240
        Matrix size along the phase encode.
    n_z : int, default=240
        Matrix size along the partition encode.
    te : float | None, default=0.028
        Effective echo time (s): the echo the centre of k-space is read
        at, rounded onto the echo grid. ``None`` is the first echo.
        Meaningless under ``shuffling``. Under ``busse``, pass ``None`` and
        prescribe the centre with ``busse_centre_echo`` instead.
    tr : float, default=1.8
        Repetition time (s), one per train.
    etl : int, default=45
        Echo train length. Under ``busse`` this counts acquired echoes;
        startup pulses are additional.
    refocusing_angle_deg : float, default=180.0
        Refocusing flip angle (degrees) of every pulse under ``constant``.
        Unused under ``busse``.
    readout_bandwidth_hz : float, default=250000.0
        Requested receiver bandwidth (Hz).
    ry, rz : int, default=1
        Undersampling along the phase and the partition encode.
    caipi_shift : int, default=0
        CAIPIRINHA shift: partitions by which the lattice is displaced per
        acquired line, in ``[0, rz)``.
        Unused by ``shuffling``.
    partial_fourier_x : float, default=1.0
        Fraction of the echo acquired, in ``[0.75, 1]``. Truncates the samples
        before the echo.
    partial_fourier_y, partial_fourier_z : float, default=1.0
        Fraction of the phase- and partition-encode extent acquired, in
        ``[0.75, 1]``.
    n_dummy : int | None, default=None
        Trains played without acquiring before the first. ``None`` is as many
        as bring the longitudinal magnetisation to its steady state
        (:func:`~pypulseqpp.sequences.steady_state_dummies`): the radial
        order reads the centre of k-space in the first train acquired.
    excitation : {'slab', 'nonselective'}, default='slab'
        Slab-selective or hard excitation. The refocusing pulses are hard
        either way, crushed on the readout axis: spins outside the slab are
        never excited, and hard pulses keep the echo spacing short.
    readout_oversampling : float, default=2.0
        Readout oversampling factor, at least one.
    esp : float | None, default=None
        Echo spacing (s). ``None`` is as short as the train admits.
    crusher_cycles : float, default=1.0
        Read-axis crusher area in cycles across one native readout voxel.
    n_acs_y : int, default=24
        Extent of the fully sampled calibration region along the phase encode,
        acquired ahead of the rest when undersampled.
    n_acs_z : int, default=16
        Extent of the fully sampled calibration region along the partition
        encode, acquired ahead of the rest when undersampled.
    elliptical_acs : bool, default=False
        Make the calibration region the ellipse inscribed in the
        ``n_acs_y x n_acs_z`` rectangle rather than the rectangle.
    ordering : {'radial', 'shuffling', 'busse_radial'}, default='radial'
        ``'radial'`` reads the views in PCLO order after Ryden, the centre of k-space at
        the TE echo; ``'busse_radial'`` is the basic Busse radius-then-angle order
        with centre echo 0, so under ``busse`` set ``busse_centre_echo=0``;
        ``'shuffling'`` uses complementary Poisson-disc echo assignment.
    flip_modulation : {'constant', 'busse'}, default='constant'
        Constant refocusing angles, or the prescribed-PSS Busse train. The
        Busse train is designed with blochsim, which the ``design`` extra
        installs.
    busse_minimum_angle_deg : float, default=25.0
        Minimum actual refocusing angle (degrees), under ``busse``.
    busse_centre_angle_deg : float, default=70.0
        Actual refocusing angle at the centre echo (degrees), under ``busse``.
    busse_maximum_angle_deg : float, default=120.0
        Actual first and final angle (degrees), under ``busse``.
    busse_startup_echoes : int, default=6
        Leading unacquired refocusing pulses, additional to ``etl``, under
        ``busse``. They play in imaging, calibration and dummy trains.
    busse_centre_echo : int | None, default=None
        Zero-based acquired echo index under ``busse``. ``None`` selects
        ``(etl - 1) // 2``, or the nearest feasible echo to
        ``busse_effective_te``. Startup precedes this index.
    busse_effective_te : float | None, default=None
        Requested contrast-equivalent TE (s). Selects the nearest feasible
        acquired centre echo
        (:func:`~pypulseqpp.select_busse_centre_echo`); the centre-angle
        constraint follows the selected echo. ``None`` retains the midpoint
        prescription; an explicit ``busse_centre_echo`` takes precedence.
        The ``TE`` definition remains physical centre time; the achieved
        reference contrast time is ``EffectiveEchoTime``. Requires ``busse``.
    busse_initial_decay : float, default=1.3
        Initial exponential time constant, measured in echoes, under ``busse``.
    busse_optimize : bool, default=False
        Fit the minimum, centre and maximum angle for low RF energy and a
        narrow point-spread function of the actual view order
        by :func:`~pypulseqpp.fit_busse_schedule` over ``DESIGN_T1_MS``,
        ``DESIGN_T2_MS`` and ``DESIGN_B1_SCALES``. Each control moves at most
        20 degrees, the maximum only down; the fit holds the effective TE of
        the prescribed train within min(0.1 ms, 5 % ESP), its RF energy at
        most the prescribed train's, and each B1 case's signed contrast
        within 4.5 % of the prescribed. Requires ``busse`` and the ``design``
        extra.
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
    navigator : bool, default=False
        Play three-plane spiral navigators after each train, as many as
        the shortest TR holds up to ``NAVIGATOR_COUNT`` and at least one,
        which the shortest TR holds. Under a system with a quiet time the
        train ends on it before the navigators, and the closing delay
        lengthens the one that ends them
        (:meth:`~pypulseqpp.sequences.SpiralNavigator.train`).

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If ``excitation``, ``ordering`` or ``flip_modulation`` is unknown, a
        partial Fourier fraction is outside ``[0.75, 1]``, a count is below
        one, ``caipi_shift`` is outside ``[0, rz)``, ``wave`` names no wave
        mode, a train ends before the TE echo, or a TR is shorter than the
        train.
    ImportError
        If the Busse train is asked for without blochsim.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.fse3D_sequence(
    ...     n_x=32, n_y=16, n_z=8, etl=8, te=20e-3, tr=300e-3
    ... )
    >>> seq.check_timing()[0]
    True
    >>> busse = sequences.fse3D_sequence(
    ...     n_x=32, n_y=16, n_z=8, etl=20, te=None, tr=0.5, n_dummy=0,
    ...     flip_modulation="busse", busse_optimize=False
    ... )
    >>> busse.check_timing()[0]
    True
    """
    busse = flip_modulation == "busse"
    if busse and te is not None:
        raise ValueError(
            "The Busse train requires te=None; prescribe busse_effective_te or busse_centre_echo instead"
        )
    if busse_effective_te is not None and not busse:
        raise ValueError("busse_effective_te requires flip_modulation='busse'")
    if busse_optimize and not busse:
        raise ValueError("busse_optimize requires flip_modulation='busse'")
    startup = 0
    if busse:
        startup = busse_startup_echoes
    if crusher_cycles < 0:
        raise ValueError("crusher_cycles must be nonnegative")
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    for name, value, allowed in (
        ("excitation", excitation, EXCITATIONS),
        ("ordering", ordering, tuple(Ordering)),
        ("flip_modulation", flip_modulation, tuple(Modulation)),
    ):
        if value not in allowed:
            choices = []
            for member in allowed:
                if hasattr(member, "value"):
                    choices.append(str(member.value))
                else:
                    choices.append(member)
            raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    for name, fraction in (
        ("partial_fourier_x", partial_fourier_x),
        ("partial_fourier_y", partial_fourier_y),
        ("partial_fourier_z", partial_fourier_z),
    ):
        if not 0.75 <= fraction <= 1.0:
            raise ValueError(f"{name} must lie in [0.75, 1], got {fraction}")
    for name, count in (("ry", ry), ("rz", rz), ("etl", etl)):
        if count < 1:
            raise ValueError(f"{name} must be at least 1, got {count}")
    if not 0 <= caipi_shift < rz:
        raise ValueError(f"caipi_shift must lie in [0, {rz}), got {caipi_shift}")
    fov = (fov_x, fov_y, fov_z)
    matrix = (n_x, n_y, n_z)
    if busse:
        if busse_centre_echo is not None:
            is_integer = isinstance(busse_centre_echo, (int, np.integer))
            is_boolean = isinstance(busse_centre_echo, (bool, np.bool_))
            if not is_integer or is_boolean or not 0 <= busse_centre_echo < etl:
                raise ValueError(
                    "busse_centre_echo must be an acquired echo index in [0, etl)"
                )
        busse_centre = busse_centre_echo
        if busse_centre_echo is None:
            busse_centre = (etl - 1) // 2
        busse_controls = np.array(
            [busse_minimum_angle_deg, busse_centre_angle_deg, busse_maximum_angle_deg]
        )
        busse_protocol = {
            "minimum_flip_angle": np.deg2rad(busse_minimum_angle_deg),
            "centre_flip_angle": np.deg2rad(busse_centre_angle_deg),
            "maximum_flip_angle": np.deg2rad(busse_maximum_angle_deg),
            "centre_echo": startup + busse_centre,
            "startup_echoes": startup,
            "initial_decay": busse_initial_decay,
        }

    # An even number of block rasters puts each hard pulse centre on the raster.
    raster = system.block_duration_raster
    hard = 2 * raster * math.ceil(HARD_PULSE_DURATION / (2 * raster) - 1e-9)
    if excitation == "slab":
        exc = sequences.SpatialSelectiveExcitation(
            system,
            90.0,
            fov_z,
            duration_s=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
            is_slab=True,
        )
    else:
        exc = sequences.NonSelectiveExcitation(system, 90.0, duration_s=hard)
    rf_ref = sequences.NonSelectiveRefocusing(system, duration_s=hard).rf_ref
    gz_ref = None
    read_crushing = crusher_cycles
    gz = getattr(exc, "gz", None)
    fse = sequences.FseReadout3D(
        system,
        exc.rf,
        gz,
        rf_ref=rf_ref,
        gz_ref=gz_ref,
        fov=fov,
        matrix=matrix,
        etl=etl + startup,
        esp=esp,
        partial_echo=partial_fourier_x,
        oversampling=readout_oversampling,
        readout_bandwidth_hz=readout_bandwidth_hz,
        spoiling_cycles=read_crushing,
        wave=wave,
        wave_cycles=wave_cycles,
        wave_amplitude=wave_amplitude,
    )
    first_echo = float(fse.echo_times[0])
    if busse:
        if busse_effective_te is not None and busse_centre_echo is None:
            busse_centre = pp.select_busse_centre_echo(
                etl + startup,
                busse_effective_te,
                fse.esp,
                first_echo,
                minimum_flip_angle=busse_protocol["minimum_flip_angle"],
                centre_flip_angle=busse_protocol["centre_flip_angle"],
                maximum_flip_angle=busse_protocol["maximum_flip_angle"],
                startup_echoes=startup,
                initial_decay=busse_initial_decay,
            )
            busse_protocol["centre_echo"] = startup + busse_centre
        if etl <= busse_centre + 1:
            raise ValueError(
                "busse_centre_echo must precede the final acquired echo of every train"
            )
        busse_angles = pp.make_busse_schedule(etl + startup, **busse_protocol)
        prescribed_effective_te = float(
            pp.calc_fse_effective_te(
                busse_angles[: startup + busse_centre + 1],
                fse.esp,
                first_echo_time=first_echo,
            )[-1]
        )

    nominal = fse.rf_ref.amplitude
    waves = []
    for name in ("gy_wave", "gz_wave"):
        gradient = getattr(fse, name, None)
        if gradient is not None:
            waves.append(gradient)
    no_waves = [pp.scale_grad(g, 0.0) for g in waves]
    te_echo = 0
    if busse:
        te_echo = busse_centre
    elif te is not None:
        te_echo = int(np.argmin(np.abs(fse.echo_times - te)))
    if ordering == "busse_radial" and te_echo != 0:
        raise ValueError(
            "busse_radial requires centre echo 0; set te=None and busse_centre_echo=0 for Busse trains"
        )
    if etl <= te_echo:
        raise ValueError(
            f"a train of {etl} echoes ends before echo {te_echo + 1}, which the TE falls on"
        )

    spiral_navigator = None
    if navigator:
        spiral_navigator = sequences.SpiralNavigator(system, navigator_tr=NAVIGATOR_TR)
    # The train holds the silence it ends a repetition on
    # (``Opts.segment_dead_time`` plus ``segment_ringdown_time``) in its duration; the closing delay plays it.
    # A playout cuts its segments where the train's packed section ends and
    # where ``NAV`` changes, so the train ends on that silence before the
    # navigators as well.
    quiet = 0.0
    if hasattr(fse, "wait_tr"):
        quiet = pp.calc_duration(fse.wait_tr)
    settle = 0.0
    navigator_span = 0.0
    if navigator:
        settle = quiet
        navigator_span = settle + spiral_navigator.duration
    # The shortest TR holds the train and, where asked, one navigator.
    if tr is None:
        tr = fse.duration + navigator_span + raster
    longest = fse.duration + raster
    if pp.round_to_raster(tr, raster) < longest - 1e-9:
        raise ValueError(
            f"the TR of {tr * 1e3:.1f} ms is shorter than the "
            f"{longest * 1e3:.1f} ms the train takes"
        )
    repetition_time = pp.round_to_raster(tr, raster)
    if n_dummy is None:
        n_dummy = sequences.steady_state_dummies(repetition_time, 90.0)

    sampling = "lattice"
    if ordering == "shuffling":
        sampling = "poisson"
    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (ry, rz),
        (n_acs_y, n_acs_z),
        caipi_shift=caipi_shift,
        partial_fourier=(partial_fourier_y, partial_fourier_z),
        elliptical=True,
        elliptical_acs=elliptical_acs,
        sampling=sampling,
        seed=SHUFFLE_SEED,
        train_length=etl,
    )
    calibration = set(calibrating)
    sampled_set = set(calibrating)
    sampled_set.update(imaging)
    sampled = sorted(sampled_set)
    coords = (np.asarray(sampled, dtype=float) - [n_y // 2, n_z // 2]) / [n_y, n_z]
    if ordering == "shuffling":
        views = np.asarray(sampled) - [n_y // 2, n_z // 2]
        order = pp.make_complementary_order(views, etl, seed=SHUFFLE_SEED, pad=True)
    elif ordering == "busse_radial":
        order = pp.make_centric_order(coords, etl, pad=True)
    else:
        order = pp.make_pclo_order(coords, etl, center_echo=te_echo, pad=True)
    trains = []
    for train in order:
        views_in_train = []
        for i in train:
            if i is None:
                views_in_train.append(None)
            else:
                views_in_train.append(sampled[i])
        trains.append(views_in_train)

    # Refocusing angles, one row per shot.
    if busse:
        endpoint_controls = busse_controls
        if busse_optimize:
            t1_s = tuple(1e-3 * value for value in DESIGN_T1_MS)
            t2_s = tuple(1e-3 * value for value in DESIGN_T2_MS)
            echo_map = np.full((n_y, n_z), -1, dtype=np.int32)
            for train in order:
                for echo, index in enumerate(train):
                    if index is not None:
                        echo_map[sampled[index]] = echo
            fitted = pp.fit_busse_schedule(
                etl + startup,
                echo_map=echo_map,
                echo_spacing=fse.esp,
                first_echo_time=first_echo,
                repetition_time=repetition_time,
                t1=t1_s,
                t2=t2_s,
                b1_scales=DESIGN_B1_SCALES,
                contrast_pair=DESIGN_CONTRAST,
                effective_te=prescribed_effective_te,
                **busse_protocol,
            )
            endpoint_controls = np.rad2deg(
                fitted[[np.argmin(fitted), startup + te_echo, -1]]
            )
            busse_angles = fitted
        shot_flips = np.tile(np.rad2deg(busse_angles), (len(trains), 1))
        trains = [[None] * startup + train for train in trains]
    else:
        shot_flips = np.full((len(trains), etl), refocusing_angle_deg)
        shot_flips[:, 0] = 180.0

    # A wave-encoded view calibrates nothing, so with the wave on the
    # calibration region is acquired again wave-free, in trains of its own
    # played as the first shot is. The last reference train is filled with
    # the views nearest the centre outside the region.
    reference = []
    if waves:
        region = []
        outside = []
        for view in sampled:
            if view in calibration:
                region.append(view)
            else:
                outside.append(view)

        def distance_from_centre(view):
            offset_y = (view[0] - n_y // 2) / n_y
            offset_z = (view[1] - n_z // 2) / n_z
            return offset_y**2 + offset_z**2, view

        nearest = sorted(outside, key=distance_from_centre)
        n_missing = -len(region) % etl
        region += nearest[:n_missing]
        for start in range(0, len(region), etl):
            chunk = region[start : start + etl]
            reference.append([None] * startup + chunk + [None] * (etl - len(chunk)))

    # Navigators ride after the train, where they cost no scan time; the
    # closing delay makes the TR.
    n_navigators, navigating = 0, 0.0
    if navigator:
        n_navigators = spiral_navigator.fit(
            repetition_time - fse.duration - settle - raster + 1e-9,
            "auto",
            limit=NAVIGATOR_COUNT,
        )
        if n_navigators == 0:
            raise ValueError(
                f"the TR of {repetition_time * 1e3:.1f} ms leaves no room after the "
                f"{(fse.duration + settle) * 1e3:.1f} ms train for the "
                f"{spiral_navigator.duration * 1e3:.1f} ms navigator"
            )
        navigating = n_navigators * spiral_navigator.duration
    closing = (
        pp.round_to_raster(repetition_time - fse.duration - settle - navigating, raster)
        + quiet
    )
    # After the navigators, the closing delay lengthens the one that ends
    # them, so a repetition ends on one pure delay.
    settling = None
    if n_navigators and settle:
        settling = pp.make_delay(settle)
    ending = [(pp.make_delay(closing),)]
    if n_navigators:
        ending = spiral_navigator.train(n_navigators, closing)

    seq = pp.Sequence(system)
    labels = sequences.Labels()

    def kernel(views, flips, kind: str = "image") -> None:
        """Add one echo train over ``views`` at refocusing angles ``flips`` (degrees).

        ``None`` plays an echo unencoded and unacquired. A ``dummy`` train
        acquires nothing and a ``reference`` train plays without the wave.
        """
        wave_events = waves
        if kind == "reference":
            wave_events = no_waves
        if kind == "dummy":
            flags = {"ONCE": 1}
        else:
            flags = {}
            if n_dummy:
                flags["ONCE"] = 0
            if waves:
                flags["REF"] = int(kind == "reference")

        fse.layout.excitation(seq, list(labels(**flags)))
        previous_ky = previous_kz = 0.0
        for echo, (view, flip) in enumerate(zip(views, flips, strict=True)):
            fse.rf_ref.amplitude = nominal * float(flip) / 180.0
            fse.layout.refocusing(seq, echo == 0, previous_ky, previous_kz)
            if echo == 0 and fse.esp_first > fse.esp:
                seq.add_block(pp.make_delay((fse.esp_first - fse.esp) / 2))
            line, partition = n_y // 2, n_z // 2
            if view is not None:
                line, partition = view
            ky = (line - n_y // 2) / (n_y / 2)
            kz = (partition - n_z // 2) / (n_z / 2)
            fse.layout.encoding(seq, ky, kz)
            if kind != "dummy" and view is not None:
                is_calibration = not waves and view in calibration
                counters = {"LIN": line, "PAR": partition, "IMA": is_calibration}
                if ordering == "shuffling":
                    counters["ECO"] = echo - startup
                label_events = labels(**counters)
                seq.add_block(fse.gx, *wave_events, fse.adc, *label_events)
            else:
                seq.add_block(fse.gx, *wave_events)
            fse.layout.rewinding(seq, ky, kz, echo == fse.etl - 1)
            previous_ky = ky
            previous_kz = kz
        fse.rf_ref.amplitude = nominal
        if settling is not None:
            seq.add_block(settling)
        for block in ending:
            seq.add_block(*block)

    # The dummy trains, the wave-free reference trains, then every shot.
    blank = [None] * fse.etl
    for _ in range(n_dummy):
        kernel(blank, shot_flips[0], "dummy")
    for views in reference:
        kernel(views, shot_flips[0], "reference")
    for views, flips in zip(trains, shot_flips, strict=True):
        kernel(views, flips)

    # The volume's offset is applied to the finished sequence with
    # pp.TransformFOV.
    definitions = {
        "FOV": list(fov),
        "Matrix": [n_x, n_y, n_z],
        "Name": NAME,
        "TE": float(fse.echo_times[te_echo + startup]),
        "TR": repetition_time,
        "EchoSpacing": fse.esp,
        "FirstEchoSpacing": fse.esp_first,
        "EchoTrainLength": etl,
        "Excitation": excitation,
        "ViewOrdering": ordering,
        "FlipModulation": flip_modulation,
        "RefocusingFlipAngles": [float(f) for f in shot_flips[0][: etl + startup]],
        "NumShots": len(trains),
        "kSpaceCenterLine": n_y // 2,
        "kSpaceCenterPartition": n_z // 2,
        "kSpaceCenterSample": fse.center_sample,
        "SliceThickness": fov[2],
    }
    if busse:
        definitions.update(
            EffectiveEchoTime=float(
                pp.calc_fse_effective_te(
                    np.deg2rad(shot_flips[0][: startup + te_echo + 1]),
                    fse.esp,
                    first_echo_time=first_echo,
                )[-1]
            ),
            EffectiveEchoTimeReferenceT1=1.0,
            EffectiveEchoTimeReferenceT2=0.1,
            StartupEchoes=startup,
            BusseControlAngles=busse_controls.tolist(),
            BusseCentreEcho=te_echo,
            BusseInitialDecay=busse_initial_decay,
            BusseOptimized=int(busse_optimize),
            BusseEndpointControlAngles=np.tile(endpoint_controls, 2).tolist(),
        )
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    seq.set_definition(
        key="NumGainCalibrationReadouts",
        value=sequences.gain_calibration_readouts(seq),
    )
    return seq


main = fse3d

if __name__ == "__main__":
    raise SystemExit(cli.run(main, sys.argv[1:], default_output="fse_3d.seq"))
