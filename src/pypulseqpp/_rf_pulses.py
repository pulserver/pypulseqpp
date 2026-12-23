"""RF pulse factories returning events.

Slice-selective factories follow :func:`pypulseq.make_sinc_pulse`: the pulse
alone by default, ``(rf, gz, gz_reph)`` under ``return_gz=True``.
"""

from __future__ import annotations

__all__ = [
    "make_2d_selective_pulse",
    "make_half_passages",
    "make_recursive_slr_pulses",
    "make_sigpy_pulse",
    "make_slr_pulse",
    "make_sms_pulse",
    "make_spsp_pulse",
]

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pypulseq as _pp

from . import _events
from ._adiabatic import HYPSEC_BETA, HYPSEC_MU
from ._angles import calc_uniform_angles
from ._band_phases import band_phases
from ._opts import default_system
from ._slr import NOMINAL_FLIP, _resampled, design_recursive_slr, design_slr

PulseType = Literal["st", "ex", "se", "inv", "sat"]
FilterType = Literal["ls", "pm", "min", "max", "ms"]

DEFAULT_DURATION = 4e-3
DEFAULT_TIME_BANDWIDTH_PRODUCT = 4.0


def _slr_sample_count(duration: float, dwell: float) -> int:
    if duration <= 0:
        raise ValueError("duration must be > 0")
    if dwell <= 0:
        raise ValueError("dwell must be > 0")
    count = round(duration / dwell)
    if count < 4:
        raise ValueError("duration must span at least four RF samples")
    return count


def make_slr_pulse(
    flip_angle: float,
    *,
    duration: float = DEFAULT_DURATION,
    delay: float = 0.0,
    dwell: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    center_pos: float | None = None,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    time_bw_product: float = DEFAULT_TIME_BANDWIDTH_PRODUCT,
    pulse_type: PulseType = "st",
    filter_type: FilterType = "ls",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = False,
    root_flip: bool = False,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "undefined",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design an RF pulse using the Shinnar-Le Roux algorithm.

    Parameters
    ----------
    flip_angle : float
        Nominal flip angle (rad).
    duration : float, default=DEFAULT_DURATION
        Pulse duration (s).
    delay : float, default=0.0
        Delay before the pulse (s).
    dwell : float, default=0.0
        RF sample spacing (s); ``0`` uses ``system.rf_raster_time``.
    freq_offset, phase_offset : float, default=0.0
        Frequency (Hz) and phase (rad) offsets.
    center_pos : float, default=None
        Effective RF centre as a fraction of duration in ``[0, 1]``;
        ``None`` selects the magnitude peak.
    slice_thickness : float, default=0.0
        Slice thickness (m); required when ``return_gz``.
    return_gz : bool, default=False
        Also return the selection gradient and its rephaser.
    time_bw_product : float, default=DEFAULT_TIME_BANDWIDTH_PRODUCT
        Time-bandwidth product.
    pulse_type : {'st', 'ex', 'se', 'inv', 'sat'}, default='st'
        Small-tip, excitation, spin-echo, inversion or saturation.
    filter_type : {'ls', 'pm', 'min', 'max', 'ms'}, default='ls'
        FIR design method.
    passband_ripple, stopband_ripple : float, default=0.01
        Fractional ripple allowed in the passband and the stopband.
    cancel_alpha_phase : bool, default=False
        Remove the SLR alpha polynomial's phase.
    root_flip : bool, default=False
        Flip SLR beta-polynomial roots to minimise peak B1; the profile phase becomes
        nonlinear.
    max_grad, max_slew : float, default=0.0
        Override the system limits for the selection gradient.
    system : pypulseqpp.Opts, default=None
        System limits.
    use : str, default='undefined'
        Pulseq ``use`` tag.
    freq_ppm, phase_ppm : float, default=0.0
        Frequency offset in ppm and phase offset in rad/MHz, scaled by the
        Larmor frequency at ``B0``, as in PyPulseq.

    Returns
    -------
    RfEvent, or tuple
        The pulse, or ``(rf, gz, gz_reph)`` when ``return_gz``.

    Raises
    ------
    ValueError
        If ``duration`` spans fewer than four RF samples, ``center_pos`` is
        outside ``[0, 1]``, or ``return_gz=True`` is specified without a positive
        ``slice_thickness``. Root flipping also requires a large-tip design,
        ``cancel_alpha_phase=False`` and a passband root count within the
        exhaustive search limit.

    Notes
    -----
    ``center_pos`` sets the RF centre stored in the event and the reference
    for slice rephasing. The default magnitude peak is determined by
    :func:`calc_rf_center`.

    Root flipping (Sharma, Lustig and Grissom, 2016) requires a ``pulse_type``
    with a nominal flip angle and searches all subsets of the passband roots.
    The waveform amplitude is scaled from the nominal design angle by
    ``flip_angle / nominal_flip`` rather than normalizing the waveform area.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> rf, gz, gz_reph = pp.make_slr_pulse(
    ...     np.deg2rad(90), slice_thickness=5e-3, return_gz=True, system=system
    ... )
    >>> rf.type, gz.channel
    ('rf', 'z')

    See Also
    --------
    make_sinc_pulse : the windowed-sinc alternative.
    sim_rf : simulate the profile the design actually produces.
    """
    system = default_system(system)
    dwell = system.rf_raster_time if dwell == 0 else dwell
    if center_pos is not None and not 0.0 <= center_pos <= 1.0:
        raise ValueError("center_pos must lie in [0, 1]")
    if return_gz and slice_thickness <= 0:
        raise ValueError("slice_thickness must be > 0 when return_gz=True")

    n = _slr_sample_count(duration, dwell)
    waveform = design_slr(
        n,
        time_bw_product,
        pulse_type=pulse_type,
        filter_type=filter_type,
        passband_ripple=passband_ripple,
        stopband_ripple=stopband_ripple,
        cancel_alpha_phase=cancel_alpha_phase,
        root_flip=root_flip,
    )
    if root_flip:
        # A root-flipped pulse's phase winds through it, so its area is no
        # measure of its flip: it plays at the amplitude it was designed at,
        # scaled from the flip it was designed for.
        waveform = waveform * (flip_angle / NOMINAL_FLIP[pulse_type])
    return _play_slr(
        waveform,
        flip_angle,
        designed=root_flip,
        dwell=dwell,
        time_bw_product=time_bw_product,
        center_pos=center_pos,
        return_gz=return_gz,
        slice_thickness=slice_thickness,
        system=system,
        delay=delay,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        max_grad=max_grad,
        max_slew=max_slew,
        use=use,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
    )


def _play_slr(
    waveform,
    flip_angle,
    *,
    designed,
    dwell,
    time_bw_product,
    center_pos,
    return_gz,
    slice_thickness,
    system,
    bandwidth=None,
    **event,
):
    """Build the RF event for an SLR waveform, and under ``return_gz`` its gradient and rephaser.

    A ``designed`` waveform is in radians per sample and plays as it is; any
    other is scaled until its area is ``flip_angle``. A ``center_pos`` of
    ``None`` is the waveform's magnitude peak.
    """
    duration = waveform.size * dwell
    if center_pos is None:
        times = (np.arange(waveform.size) + 0.5) * dwell
        peak, _ = _pp.calc_rf_center(SimpleNamespace(signal=waveform, t=times))
        center_pos = float(peak) / duration
    result = _events.make_arbitrary_rf(
        signal=waveform / (2.0 * np.pi * dwell) if designed else waveform,
        flip_angle=flip_angle,
        no_signal_scaling=designed,
        dwell=dwell,
        return_gz=return_gz,
        slice_thickness=slice_thickness,
        bandwidth=time_bw_product / duration if bandwidth is None else bandwidth,
        time_bw_product=time_bw_product,
        system=system,
        center=center_pos * duration,
        **event,
    )
    if not return_gz:
        return result

    rf, gz = result
    flat_area = gz.amplitude * gz.flat_time
    ramp_area = gz.area - flat_area
    rephase_area = -flat_area * (1.0 - center_pos) - 0.5 * ramp_area
    return rf, gz, _events.make_trapezoid(channel="z", area=rephase_area, system=system)


#: Alias under PyPulseq's name for its SigPy-backed SLR factory; SigPy is not used.
make_sigpy_pulse = make_slr_pulse


def make_sms_pulse(
    rf,
    num_bands: int,
    band_offset: float,
    *,
    sideband_power: float | Sequence[float] = 1.0,
    phases: str | Sequence[float] | None = None,
):
    """Modulate one RF pulse into equispaced spectral bands.

    The envelope is multiplied by ``sum(weights * exp(2j*pi*offsets*rf.t))``,
    so band phases are referenced to the start of the shape, not its centre.
    The offsets include 0 Hz. For an even band count, the unpaired band
    is placed at positive frequency.

    Parameters
    ----------
    rf : RfEvent or SimpleNamespace
        Base pulse to modulate.
    num_bands : int
        Number of bands, counting the on-resonance one.
    band_offset : float
        Spacing between adjacent bands (Hz).
    sideband_power : float or sequence of float, default=1.0
        Power relative to the on-resonance band: a scalar for every sideband, or one per
        band.
    phases : {'quadratic', 'wong', 'malik'} or sequence of float, default=None
        Per-band phase (rad), lowest frequency first, or a peak-reducing schedule;
        ``None`` is in phase.

    Returns
    -------
    rf : RfEvent
        The modulated pulse.
    offsets : numpy.ndarray
        Band offsets applied (Hz).
    weights : numpy.ndarray
        Complex weight applied to each band.

    Notes
    -----
    Band amplitude weights are the square roots of ``sideband_power``.
    A sequence of powers must also include the on-resonance band.

    ``phases``: the schedules are Grissom's quadratic one, Wong's optimised table (3 to
    16 bands) and Malik's Hermitian one (4 to 12 bands).

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> base = pp.make_sinc_pulse(flip_angle=np.deg2rad(30), duration=2e-3, system=system)
    >>> rf, offsets, weights = pp.make_sms_pulse(base, 3, 1000.0)
    >>> offsets.tolist()
    [-1000.0, 0.0, 1000.0]

    See Also
    --------
    sim_rf : check where the bands actually land.
    """
    offsets = _band_offsets(num_bands, band_offset)
    weights = _band_weights(len(offsets), sideband_power, phases)

    source = _events.as_namespace(rf)
    time = np.asarray(source.t, dtype=float)
    modulation = np.sum(
        weights[:, None] * np.exp(2j * np.pi * offsets[:, None] * time[None, :]), axis=0
    )

    banded = _events.convert(source)
    banded.signal = np.asarray(source.signal) * modulation
    return banded, offsets, weights


def _band_offsets(num_bands: int, band_offset: float) -> np.ndarray:
    num_bands = int(num_bands)
    if num_bands < 1:
        raise ValueError("num_bands must be >= 1")
    if band_offset <= 0 and num_bands > 1:
        raise ValueError("band_offset must be > 0 when num_bands > 1")
    # An even count cannot be both symmetric and include zero; keep the nearest
    # symmetric pairs and put the unmatched band on the positive side.
    indices = np.arange(-((num_bands - 1) // 2), num_bands // 2 + 1)
    return indices.astype(float) * float(band_offset)


def _band_weights(num_bands: int, sideband_power, phases) -> np.ndarray:
    if np.isscalar(sideband_power):
        powers = np.full(num_bands, float(sideband_power))
        powers[(num_bands - 1) // 2] = 1.0
    else:
        powers = np.asarray(sideband_power, dtype=float)
        if powers.shape != (num_bands,):
            raise ValueError("sideband_power must be a scalar or one value per band")
    if np.any(~np.isfinite(powers)) or np.any(powers < 0):
        raise ValueError("band powers must be finite and >= 0")
    if phases is None:
        phase = np.zeros(num_bands)
    elif isinstance(phases, str):
        phase = band_phases(num_bands, phases)
    else:
        phase = np.asarray(phases, dtype=float)
        if phase.shape != (num_bands,):
            raise ValueError("phases must be a schedule name or one value per band")
    return np.sqrt(powers) * np.exp(1j * phase)


def make_spsp_pulse(
    flip_angle: float,
    slice_thickness: float,
    spectral_bandwidth: float,
    *,
    freq_offset: float = 0.0,
    spatial_time_bandwidth_product: float = 4.0,
    spectral_time_bandwidth_product: float = 3.0,
    n_subpulses: int = 10,
    timing_thickness: float | None = None,
    system=None,
    use: str = "excitation",
):
    """Design a spectral-spatial pulse on an alternating slice gradient.

    The spatial subpulses and spectral envelope use SLR designs. Each
    spatial subpulse is VERSE-modulated over an entire trapezoid lobe,
    including the ramps. RF amplitude is normalized by waveform area to
    the nominal flip angle.

    Parameters
    ----------
    flip_angle : float
        Nominal flip angle (rad).
    slice_thickness : float
        Slice thickness (m).
    spectral_bandwidth : float
        Spectral passband (Hz).
    freq_offset : float, default=0.0
        Centre of the spectral passband (Hz).
    spatial_time_bandwidth_product : float, default=4.0
        Time-bandwidth product of each spatial subpulse.
    spectral_time_bandwidth_product : float, default=3.0
        Time-bandwidth product of the spectral envelope; sets the total
        duration as ``spectral_time_bandwidth_product / spectral_bandwidth``.
    n_subpulses : int, default=10
        Number of subpulses (>= 4, rounded up to even).
    timing_thickness : float, default=None
        Slice thickness (m) used to design the gradient ramps; if None,
        uses ``slice_thickness``.
    system : pypulseqpp.Opts, default=None
        System limits.
    use : str, default='excitation'
        Pulseq ``use`` tag.

    Returns
    -------
    rf : RfEvent
        The spectral-spatial pulse.
    gz : GradEvent
        The alternating selection gradient, with the same delay as ``rf``.
    gz_reph : TrapEvent or None
        A trapezoid of one lobe's area when an odd number of lobes follows
        the pulse's centre, otherwise ``None``.

    Raises
    ------
    ValueError
        If the requested selectivity exceeds the gradient or slew limit, or the
        spectral bandwidth is too wide for the subpulse count.

    Notes
    -----
    For ``slice_thickness`` greater than or equal to ``timing_thickness``,
    RF waveform and gradient timing are unchanged; only the gradient amplitude
    is rescaled. Thinner slices require new gradient ramp timing.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=180, slew_unit="T/m/s")
    >>> rf, gz, gz_reph = pp.make_spsp_pulse(
    ...     np.deg2rad(30), slice_thickness=10e-3,
    ...     spectral_bandwidth=300.0, n_subpulses=12, system=system,
    ... )
    >>> rf.type, gz.channel
    ('rf', 'z')

    See Also
    --------
    make_slr_pulse : the design underneath both of its envelopes.
    sim_rf : check the spectral profile the design produces.
    """
    system = default_system(system)
    if slice_thickness <= 0 or spectral_bandwidth <= 0:
        raise ValueError("slice_thickness and spectral_bandwidth must be > 0")
    if n_subpulses < 4:
        raise ValueError("n_subpulses must be >= 4")
    if n_subpulses % 2:
        n_subpulses += 1

    grad_raster = system.grad_raster_time
    rf_raster = system.rf_raster_time
    total_duration = spectral_time_bandwidth_product / spectral_bandwidth
    lobe_duration = round(total_duration / (n_subpulses * grad_raster)) * grad_raster
    if lobe_duration < 8 * grad_raster:
        raise ValueError(
            "spectral bandwidth is too large for the requested subpulse count"
        )

    # The subpulse is VERSEd over the whole lobe, ramps included, so the slab
    # it selects is tbw over the lobe's area, amplitude times (lobe - r) for
    # ramps r. Each ramp takes a tenth of the lobe, or as much more as the
    # slew needs: the amplitude tbw / ((lobe - r) th) is reached at the slew
    # limit S when r (lobe - r) is tbw / (th S), and the shorter root keeps the
    # flat top longest.
    designed = (
        slice_thickness
        if timing_thickness is None
        else min(timing_thickness, slice_thickness)
    )
    selectivity = spatial_time_bandwidth_product / (designed * system.max_slew)
    discriminant = lobe_duration**2 - 4.0 * selectivity
    if discriminant < 0.0:
        raise ValueError(
            "SPSP slice-selection ramps exceed system.max_slew: the slab is too "
            "thin for subpulses this short at this slew rate"
        )
    shortest = (lobe_duration - math.sqrt(discriminant)) / 2.0
    ramp_time = grad_raster * max(
        1,
        round(0.1 * lobe_duration / grad_raster),
        math.ceil(shortest / grad_raster - 1e-9),
    )
    flat_time = lobe_duration - 2.0 * ramp_time
    if flat_time < 8 * rf_raster:
        raise ValueError("SPSP sublobes leave fewer than 8 RF samples")
    amplitude_hz_per_m = spatial_time_bandwidth_product / (
        (flat_time + ramp_time) * slice_thickness
    )
    if amplitude_hz_per_m > system.max_grad:
        raise ValueError("SPSP slice-selection amplitude exceeds system.max_grad")
    if amplitude_hz_per_m / ramp_time > system.max_slew * (1.0 + 1e-9):
        raise ValueError("SPSP slice-selection ramps exceed system.max_slew")

    # Design the spatial SLR pulse on the flat top, build one trapezoid, then
    # VERSE the RF onto its ramps: the time-bandwidth product survives and the
    # RF overlaps the gradient for the whole lobe.
    spatial_rf = make_slr_pulse(
        1.0,
        duration=flat_time,
        dwell=rf_raster,
        time_bw_product=spatial_time_bandwidth_product,
        pulse_type="st",
        delay=system.rf_dead_time,
        system=system,
        use=use,
    )
    positive_lobe = _events.make_trapezoid(
        channel="z",
        amplitude=amplitude_hz_per_m,
        flat_time=flat_time,
        rise_time=ramp_time,
        fall_time=ramp_time,
        system=system,
    )
    spatial = _verse_to_trapezoid(spatial_rf.signal, positive_lobe, rf_raster)
    spectral = design_slr(
        n_subpulses, spectral_time_bandwidth_product, pulse_type="st", filter_type="ls"
    )

    shape = np.empty(n_subpulses * spatial.size, dtype=np.complex128)
    for index in range(n_subpulses):
        start = index * spatial.size
        subpulse = spatial if index % 2 == 0 else spatial[::-1]
        shape[start : start + spatial.size] = spectral[index] * subpulse

    rf = _events.make_arbitrary_rf(
        signal=shape,
        flip_angle=flip_angle,
        dwell=rf_raster,
        freq_offset=freq_offset,
        delay=system.rf_dead_time,
        system=system,
        use=use,
    )
    gz = _alternating_extended_trapezoid(positive_lobe, n_subpulses, system)
    # The train and the pulse start together: each subpulse is played under the
    # lobe it was designed for, and a dead time that moved only one of them
    # would slide every subpulse off its own lobe.
    gz.delay = rf.delay
    # What has to be undone is the moment the train accrues after the pulse's
    # centre. Half the lobes fall there and they alternate, so an even number
    # of them cancels outright and an odd number leaves exactly one.
    lobes_after_centre = n_subpulses // 2
    gz_reph = (
        _events.make_trapezoid(channel="z", area=positive_lobe.area, system=system)
        if lobes_after_centre % 2
        else None
    )
    return rf, gz, gz_reph


def _sample_trapezoid(event, dwell: float) -> np.ndarray:
    """Sample a trapezoid at RF-raster midpoints."""
    duration = event.rise_time + event.flat_time + event.fall_time
    time = (np.arange(round(duration / dwell)) + 0.5) * dwell
    knots = np.array(
        [0.0, event.rise_time, event.rise_time + event.flat_time, duration]
    )
    values = np.array([0.0, event.amplitude, event.amplitude, 0.0])
    return np.interp(time, knots, values)


def _verse_to_trapezoid(signal: np.ndarray, event, dwell: float) -> np.ndarray:
    """VERSE an RF envelope designed on a flat gradient onto a trapezoid."""
    gradient = _sample_trapezoid(event, dwell)
    magnitude = np.abs(gradient)
    total = magnitude.sum()
    if total <= 0:
        raise ValueError("VERSE gradient has zero area")
    excitation_position = (np.cumsum(magnitude) - 0.5 * magnitude) / total
    source_position = (np.arange(len(signal)) + 0.5) / len(signal)
    source = np.asarray(signal, dtype=complex)
    interpolated = np.interp(
        excitation_position, source_position, source.real
    ) + 1j * np.interp(excitation_position, source_position, source.imag)
    return interpolated * magnitude / np.max(magnitude)


def _alternating_extended_trapezoid(event, count: int, system):
    """Concatenate alternating trapezoids without rasterising their ramps."""
    lobe_duration = event.rise_time + event.flat_time + event.fall_time
    times: list[float] = []
    amplitudes: list[float] = []
    for index in range(count):
        start = index * lobe_duration
        sign = 1.0 if index % 2 == 0 else -1.0
        knots = (
            start,
            start + event.rise_time,
            start + event.rise_time + event.flat_time,
            start + lobe_duration,
        )
        values = (0.0, sign * event.amplitude, sign * event.amplitude, 0.0)
        for knot, value in zip(knots, values, strict=True):
            if times and np.isclose(knot, times[-1], atol=1e-15):
                amplitudes[-1] = value
            else:
                times.append(knot)
                amplitudes.append(value)
    return _events.make_extended_trapezoid(
        channel="z",
        times=np.asarray(times),
        amplitudes=np.asarray(amplitudes),
        system=system,
    )


def make_2d_selective_pulse(
    flip_angle: float,
    fov: float,
    matrix: int,
    *,
    selective_size: float | Sequence[float] | None = None,
    target: np.ndarray | None = None,
    n_interleaves: int | None = None,
    axes: Sequence[str] = ("x", "y"),
    b1_maps=None,
    off_resonance=None,
    magnitude_only: bool = False,
    regularization: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
):
    """Design a small-tip 2D-selective pulse on a spiral excitation trajectory.

    Each centre-out interleaf is followed by an RF-off retrace to the origin.
    The envelope uses arc-length weighting, without an additional radial
    density factor. The closed trajectory requires no separate rephaser.

    Parameters
    ----------
    flip_angle : float
        Nominal flip angle (rad), reached at the centre of the excited region.
        For a ``target``, that is the points deepest inside it, where it is 1.
    fov : float
        Excitation field of view (m), square; the profile repeats with period
        ``fov``.
    matrix : int
        Excitation grid size, square; sets the trajectory's k-space extent.
    selective_size : float or sequence of float, default=None
        Diameter (m) of the excited disc, one value or one per axis. Half the
        field of view by default.
    target : numpy.ndarray, default=None
        Complex desired profile on the ``(matrix, matrix)`` grid, instead of a
        disc. Its indices follow ``axes`` in order and increase with position.
    n_interleaves : int, default=None
        Number of interleaves; the default provides Nyquist excitation k-space coverage.
    axes : sequence of str, default=('x', 'y')
        Two gradient channels defining the excitation plane.
    b1_maps : array_like, default=None
        Complex relative B1+ per channel, ``(num_channels, matrix, matrix)``; given, a
        pTx pulse is designed.
    off_resonance : array_like, default=None
        Off-resonance map, ``(matrix, matrix)``, in Hz, for the spatial-domain
        design.
    magnitude_only : bool, default=False
        Fit only the target's magnitude in the spatial-domain design, leaving
        its phase free (magnitude least squares).
    regularization : float, default=0.0
        Tikhonov weight on the waveforms' power in the spatial-domain design.
    system : pypulseqpp.Opts, default=None
        System limits.
    use : str, default='excitation'
        Pulseq ``use`` tag.
    freq_offset, phase_offset : float, default=0.0
        Event offsets in Hz and radians, respectively.

    Returns
    -------
    rf : RfEvent
        The pulse, sampled on the gradient raster; a pTx pulse when
        ``b1_maps`` is given.
    gradients : tuple of GradEvent
        One arbitrary gradient per axis with a nonzero waveform, delayed with
        ``rf``, to be played in the pulse's block.
    rephasers : tuple of TrapEvent
        A trapezoid for each axis left with net area; empty for the closed
        spiral trajectory.

    Raises
    ------
    ValueError
        If a size is out of range, ``target`` does not match ``matrix``, or the
        requested profile has no response on the trajectory.

    Notes
    -----
    Reducing ``n_interleaves`` shortens the pulse and reduces the alias-free
    excitation field of view.

    With ``b1_maps``, the spatial-domain RF optimization uses the supplied
    transmit maps (Grissom et al., Magn Reson Med 56:620, 2006) to fit a
    small-tip excitation of ``flip_angle`` times the target, returning one
    waveform per channel. A single map yields a single-channel pulse
    adapted to its B1 distribution.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    >>> rf, gradients, rephasers = pp.make_2d_selective_pulse(
    ...     np.deg2rad(30), fov=0.256, matrix=32, selective_size=0.04, system=system
    ... )
    >>> [gradient.channel for gradient in gradients], len(rephasers)
    (['x', 'y'], 0)

    Half the arms is half the pulse:

    >>> short, _, _ = pp.make_2d_selective_pulse(
    ...     np.deg2rad(30), fov=0.256, matrix=32, selective_size=0.04,
    ...     n_interleaves=8, system=system,
    ... )
    >>> round(float(short.shape_dur) / float(rf.shape_dur), 3)
    0.5

    See Also
    --------
    make_spsp_pulse : selective in one dimension and in frequency.
    sim_rf : check the profile a pulse actually produces.
    """
    # The compiled trajectory designer stays optional for every other pulse.
    from . import _arbgrad

    system = default_system(system)
    axes = tuple(axes)
    if len(axes) != 2:
        raise ValueError("axes must name two gradient channels")
    if fov <= 0 or int(matrix) < 2:
        raise ValueError("fov must be positive and matrix must be >= 2")

    native = _arbgrad.spiral(
        fov=fov,
        n_pix=int(matrix),
        slew_limit=system.max_slew * fov / int(matrix),
        grad_limit=system.max_grad * fov / int(matrix),
        dt=system.grad_raster_time,
    )
    arms = native.n_shots if n_interleaves is None else int(n_interleaves)
    if not 1 <= arms <= native.n_shots:
        raise ValueError(
            f"n_interleaves must be between 1 and the {native.n_shots} this trajectory "
            f"needs for Nyquist coverage, got {arms}"
        )
    interleaves = []
    active = []
    for angle in calc_uniform_angles(native.n_shots)[:arms]:
        cosine, sine = np.cos(angle), np.sin(angle)
        turned = (
            np.asarray(native.gradient)[:, :2]
            @ np.array([[cosine, -sine], [sine, cosine]]).T
        )
        interleaves.extend((turned, -turned[::-1]))
        active.extend((np.ones(len(turned), bool), np.zeros(len(turned), bool)))
    gradient = _arbgrad.to_gradient_tesla_per_meter(
        np.concatenate(interleaves, axis=0), fov, int(matrix), system.gamma
    )[:, :2]

    shape = (int(matrix), int(matrix))
    extent = (float(fov), float(fov))
    if selective_size is not None:
        selective_size = (
            (float(selective_size),) * 2
            if np.isscalar(selective_size)
            else tuple(float(value) for value in selective_size)
        )
        if len(selective_size) != 2:
            raise ValueError("selective_size must be a scalar or two values")

    dwell = system.grad_raster_time
    # Excitation k-space at a sample is the gradient moment still to come,
    # which is what puts the final phase in the right place. RF and gradient
    # play through the sample together, so it is counted from the middle.
    step = gradient * system.gamma * dwell
    kspace = 0.5 * step - np.cumsum(step[::-1], axis=0)[::-1]
    desired, coordinates = _selective_target(shape, extent, selective_size, target)
    if b1_maps is None:
        weights = _small_tip_weights(desired, coordinates, kspace)
        weights *= np.linalg.norm(step, axis=1)
        weights[~np.concatenate(active)] = 0.0
        weights *= flip_angle * _response_scale(
            weights, *_flip_reference(desired, coordinates, target), kspace, dwell
        )
        rf = _events.make_arbitrary_rf(
            signal=weights,
            flip_angle=flip_angle,
            no_signal_scaling=True,
            dwell=dwell,
            freq_offset=freq_offset,
            phase_offset=phase_offset,
            delay=system.rf_dead_time,
            system=system,
            use=use,
        )
    else:
        from ._ptx import _selective_waveforms, make_ptx_pulse

        waveforms = _selective_waveforms(
            flip_angle * desired,
            coordinates,
            kspace,
            np.concatenate(active),
            b1_maps,
            shape,
            off_resonance,
            magnitude_only,
            regularization,
            dwell,
        )
        rf = make_ptx_pulse(
            waveforms,
            dwell=dwell,
            freq_offset=freq_offset,
            phase_offset=phase_offset,
            system=system,
            use=use,
        )
    gradients = []
    rephasers = []
    for index, axis in enumerate(axes):
        waveform = np.ascontiguousarray(gradient[:, index] * system.gamma)
        if np.allclose(waveform, 0.0):
            continue
        event = _events.make_arbitrary_grad(
            channel=axis,
            waveform=waveform,
            first=0.0,
            last=0.0,
            # Sample n of the envelope was designed for sample n of the
            # trajectory, so the transmit dead time has to shift both or the
            # two come apart and the profile is not the one asked for.
            delay=float(rf.delay),
            system=system,
        )
        gradients.append(event)
        area = float(np.trapezoid(waveform, np.arange(len(waveform)) * dwell))
        if not np.isclose(area, 0.0, atol=1e-6):
            rephasers.append(
                _events.make_trapezoid(channel=axis, area=-area, system=system)
            )
    return rf, tuple(gradients), tuple(rephasers)


def _selective_target(matrix, fov, selective_size, target):
    axes = [
        (np.arange(n) - (n - 1) / 2.0) * (extent / n)
        for n, extent in zip(matrix, fov, strict=True)
    ]
    coordinates = np.stack(
        [axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")], axis=1
    )
    if target is not None:
        target = np.asarray(target, dtype=np.complex128)
        if target.shape != tuple(matrix):
            raise ValueError(
                f"target shape {target.shape} does not match matrix {matrix}"
            )
        return target.ravel(), coordinates

    if selective_size is None:
        selective_size = tuple(0.5 * extent for extent in fov)
    radius_squared = np.zeros(len(coordinates))
    for dim, diameter in enumerate(selective_size):
        if not 0 < diameter <= fov[dim]:
            raise ValueError("each selective_size entry must lie in (0, fov]")
        radius_squared += (coordinates[:, dim] / (0.5 * diameter)) ** 2
    return (radius_squared <= 1.0).astype(np.complex128), coordinates


def _small_tip_weights(target, coordinates, kspace):
    """Evaluate the target's Fourier transform along an excitation trajectory.

    A sample played at ``k`` leaves ``exp(-2 pi i x . k)`` at ``x``, ``kspace``
    being minus the moment still to come, so the weight that builds the target
    is its projection on that response: the exponent here is positive.
    """
    weights = np.empty(len(kspace), dtype=np.complex128)
    # Bound the temporary to about 64 MiB however long the trajectory runs.
    chunk = max(1, int(4_000_000 / max(1, len(coordinates))))
    for start in range(0, len(kspace), chunk):
        stop = min(start + chunk, len(kspace))
        phase = coordinates @ kspace[start:stop].T
        weights[start:stop] = target @ np.exp(2j * np.pi * phase) / target.size
    if np.allclose(weights, 0.0):
        raise ValueError("the requested target has no response on this trajectory")
    return weights


def _flip_reference(desired, coordinates, target):
    """Return the target's values and the positions at which its flip is nominal.

    A disc has its centre. A ``target`` has the points farthest from its edge,
    its half-maximum contour: the centre of a disc or a rectangle, and inside
    an L or a ring, whose centroids need not be.
    """
    if target is None:
        return np.ones(1, dtype=np.complex128), np.zeros((1, 2))
    from scipy.ndimage import distance_transform_edt

    magnitude = np.abs(np.asarray(target))
    # The border counts as an edge, for a target that reaches it.
    inside = np.pad(magnitude >= 0.5 * magnitude.max(), 1)
    depth = distance_transform_edt(inside)[1:-1, 1:-1].ravel()
    deepest = depth >= depth.max() - 1e-9
    return desired[deepest], coordinates[deepest]


def _response_scale(weights, values, positions, kspace, dwell):
    """Return the factor that takes the small-tip response at ``positions`` to ``values``.

    The response is in rad, and several positions are averaged. The event's
    area would give the flip at isocentre alone, which a target need not cover.
    """
    from ._ext import ptx

    response = 1j * ptx.forward(
        weights[None],
        np.ones((1, len(positions)), dtype=np.complex128),
        np.ascontiguousarray(positions),
        np.ascontiguousarray(kspace),
        np.zeros(len(weights)),
        0.0,
        2.0 * np.pi * dwell,
        np.zeros(0),
    )
    reached = np.mean((response / values).real)
    if not reached > 0.0:
        raise ValueError("the requested target has no response on this trajectory")
    return 1.0 / reached


def make_half_passages(
    duration: float,
    *,
    adiabaticity: float = 8,
    dwell: float = 10e-6,
    pulse_type: str = "hypsec",
    beta: float | None = None,
    mu: float = HYPSEC_MU,
    use: str = "preparation",
    system=None,
) -> tuple:
    """Construct a pair of adiabatic half-passage RF pulses.

    ``down`` contains the first half of an adiabatic sweep, from far
    off-resonance to resonance, to rotate longitudinal magnetisation along
    ``+z`` into the transverse plane above the B1-dependent adiabatic threshold.
    ``up`` is its time-reversed complex conjugate, for the inverse rotation
    to ``+z``. Neither waveform is area-normalized.

    Parameters
    ----------
    duration : float
        Duration of each half passage, in s.
    adiabaticity : float, default=8
        Sweep-rate margin over the adiabatic condition.
    dwell : float, default=1e-05
        RF raster, in s.
    pulse_type : str, default='hypsec'
        Adiabatic sweep family; see :func:`make_adiabatic_pulse`.
    beta : float, default=None
        ``"hypsec"`` envelope parameter of the full sweep (1/s); 800 by
        default.
    mu : float, default=4.9
        ``"hypsec"`` sweep amplitude, in units of ``beta``.
    use : str, default='preparation'
        Pulseq ``use`` tag.
    system : Opts, default=None
        System limits.

    Returns
    -------
    down, up : RfEvent
        The first and the second half passage.

    Notes
    -----
    The default adiabaticity parameter is twice that of an inversion,
    because the half passage traverses only half of the full sweep.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> down, up = pp.make_half_passages(4e-3)
    >>> bool(np.allclose(np.asarray(down.signal), np.conj(np.asarray(up.signal))[::-1]))
    True
    """
    system = default_system(system)
    full = _events.make_adiabatic_pulse(
        pulse_type=pulse_type,
        duration=2.0 * duration,
        dwell=dwell,
        adiabaticity=adiabaticity,
        beta=HYPSEC_BETA if beta is None else beta,
        mu=mu,
        system=system,
        use=use,
    )
    signal = np.asarray(full.signal)
    sweep = signal[: signal.size // 2]
    return tuple(
        _events.make_arbitrary_rf(
            signal=half,
            flip_angle=np.pi / 2.0,
            no_signal_scaling=True,
            dwell=dwell,
            system=system,
            use=use,
        )
        for half in (sweep, np.conj(sweep[::-1]))
    )


#: Maximum SLR core samples a recursive train is designed at before it is
#: resampled onto the raster; each design step transforms over four times as
#: many.
RECURSIVE_SAMPLES = 256


def make_recursive_slr_pulses(
    n_segments: int,
    *,
    duration: float = DEFAULT_DURATION,
    time_bw_product: float = DEFAULT_TIME_BANDWIDTH_PRODUCT,
    spin_echo: bool = False,
    refocusing_tbw: float = 8.0,
    t1: float = math.inf,
    segment_tr: float = 0.06,
    use_mz: bool = True,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    dwell: float = 0.0,
    delay: float = 0.0,
    system=None,
    use: str = "excitation",
):
    """Design SLR pulses that each excite the same transverse magnetisation.

    For non-recovering magnetisation (e.g. hyperpolarised acquisitions),
    the flip angles increase to 90 degrees at the final pulse. With ``use_mz``,
    each pulse is designed using the longitudinal magnetisation profile after
    the preceding pulses to maintain the transverse slice profile across
    segments (SigPy's ``dz_recursive_rf``). The large-tip RF waveforms are
    returned at their design amplitudes, without area normalization.

    Parameters not listed below are as in :func:`make_slr_pulse`.

    Parameters
    ----------
    n_segments : int
        Pulses in the train.
    duration : float, default=DEFAULT_DURATION
        Duration of each pulse (s).
    spin_echo : bool, default=False
        Design for a spin-echo segment, whose refocusing pulse is returned too.
    refocusing_tbw : float, default=8.0
        Time-bandwidth product of that refocusing pulse.
    t1 : float, default=math.inf
        Longitudinal relaxation time, in s; ``inf`` is no recovery between
        pulses.
    segment_tr : float, default=0.06
        Time between successive pulses, in s; read only for a finite ``t1``.
    use_mz : bool, default=True
        Design each pulse using the longitudinal magnetisation profile after
        preceding pulses.
    return_gz : bool, default=False
        Return each pulse with its selection gradient and rephaser, as
        :func:`make_slr_pulse` does.

    Returns
    -------
    pulses : tuple
        One RF event per segment, or ``(rf, gz, gzr)`` per segment under
        ``return_gz``.
    refocusing : SimpleNamespace or tuple
        Only with ``spin_echo``: the refocusing pulse, in the same form.

    Raises
    ------
    ValueError
        If ``n_segments`` is below one, or ``return_gz`` is asked for without
        a positive ``slice_thickness``.

    Notes
    -----
    ``duration``: the SLR core, to which ``time_bw_product`` and ``refocusing_tbw``
    refer, spans about ``duration / 1.75``; a Blackman taper fills the rest.
    """
    if n_segments < 1:
        raise ValueError("n_segments must be at least one")
    system = default_system(system)
    dwell = dwell or system.rf_raster_time
    if return_gz and slice_thickness <= 0:
        raise ValueError("slice_thickness must be > 0 when return_gz=True")
    window = 1.75
    samples = _slr_sample_count(duration, dwell)
    core = min(RECURSIVE_SAMPLES, max(8, 2 * round(samples / window / 2)))
    relaxation = 0.0 if math.isinf(t1) else 1.0 - math.exp(-segment_tr / t1)
    pulses, refocusing = design_recursive_slr(
        n_segments,
        core,
        time_bw_product,
        spin_echo=spin_echo,
        refocusing_tbw=refocusing_tbw,
        window=window,
        cancel_alpha_phase=cancel_alpha_phase,
        relaxation=relaxation,
        use_mz=use_mz,
        passband_ripple=passband_ripple,
        stopband_ripple=stopband_ripple,
    )
    core_duration = samples * dwell * core / pulses.shape[0]

    def play(waveform, tbw):
        return _play_slr(
            _resampled(waveform, samples),
            np.pi / 2,
            designed=True,
            dwell=dwell,
            time_bw_product=tbw,
            center_pos=0.5,
            return_gz=return_gz,
            slice_thickness=slice_thickness,
            system=system,
            bandwidth=tbw / core_duration,
            delay=delay,
            use=use,
        )

    train = tuple(play(pulses[:, jj], time_bw_product) for jj in range(n_segments))
    if not spin_echo:
        return train
    return train, play(refocusing, refocusing_tbw)
