"""Slab-encoding pulses (gSlider, Hadamard) and PINS multiband pulses."""

from __future__ import annotations

__all__ = ["make_gslider_pulse", "make_hadamard_pulse", "make_pins_pulse"]

import math

import numpy as np

from . import _events
from ._b1_pulses import _b1_gslider_pulse, _b1_hadamard_pulse
from ._opts import default_system
from ._rf_pulses import DEFAULT_DURATION, _play_slr, _slr_sample_count
from ._slr import design_gslider, design_hadamard, design_slr

_LINEAR_PHASE_FILTERS = ("ls", "pm", "ms")


def _slab_gslider_pulse(
    flip_angle: float,
    num_subslices: int,
    subslice: int,
    *,
    subslice_phase: float = np.pi,
    duration: float = DEFAULT_DURATION,
    delay: float = 0.0,
    dwell: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    time_bw_product: float = 12.0,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design a gSlider slab pulse with ``subslice`` at ``subslice_phase``.

    One pulse per sub-slice, combined across acquisitions, resolves the slab
    into ``num_subslices`` sub-slices (Setsompop et al., Magn Reson Med
    79:141, 2018). The SLR design is exact for ``flip_angle``, so the pulse
    plays at its designed amplitude rather than being scaled by area.

    Parameters not listed below are as in :func:`make_slr_pulse`.

    Parameters
    ----------
    subslice : int
        Encoded sub-slice, in ``[0, num_subslices)``, counted from the most
        negative position under a positive selection gradient.
    subslice_phase : float, default=np.pi
        Phase of the encoded sub-slice relative to the rest of the slab, in rad.
    slice_thickness : float, default=0.0
        Whole slab, in m; required when ``return_gz``.

    Returns
    -------
    RfEvent or tuple
        The pulse; under ``return_gz``, ``(rf, gz, gzr)``: the pulse, its
        selection gradient and its rephaser.

    Raises
    ------
    ValueError
        If ``subslice`` is out of range, or the time-bandwidth product does not
        fit the pulse's samples.
    """
    return _slab_pulse(
        lambda n: design_gslider(
            n,
            time_bw_product,
            num_subslices,
            subslice,
            phase=subslice_phase,
            flip_angle=flip_angle,
            passband_ripple=passband_ripple,
            stopband_ripple=stopband_ripple,
            cancel_alpha_phase=cancel_alpha_phase,
        ),
        flip_angle,
        duration=duration,
        dwell=dwell,
        time_bw_product=time_bw_product,
        slice_thickness=slice_thickness,
        return_gz=return_gz,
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


def _slab_hadamard_pulse(
    flip_angle: float,
    order: int,
    row: int,
    *,
    duration: float = DEFAULT_DURATION,
    delay: float = 0.0,
    dwell: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    time_bw_product: float = 12.0,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design a slab pulse whose sub-bands are signed by row ``row`` of a Hadamard matrix.

    Acquiring every row of an ``order`` x ``order`` Hadamard matrix and
    combining the images resolves the slab into ``order`` sub-slices (Souza
    et al., J Comput Assist Tomogr 12:1026, 1988). The SLR design is exact for
    ``flip_angle``, so the pulse plays at its designed amplitude.

    Parameters not listed below are as in :func:`make_slr_pulse`.

    Parameters
    ----------
    order : int
        Sub-slices, a power of two.
    row : int
        Encoding, in ``[0, order)``; row 0 is the plain slab. Sub-slices are
        counted from the most negative position under a positive gradient.
    slice_thickness : float, default=0.0
        Whole slab, in m; required when ``return_gz``.

    Returns
    -------
    RfEvent or tuple
        The pulse; under ``return_gz``, ``(rf, gz, gzr)``: the pulse, its
        selection gradient and its rephaser.

    Raises
    ------
    ValueError
        If ``order`` is not a power of two, ``row`` is out of range, or the
        time-bandwidth product does not fit the pulse's samples.
    """
    return _slab_pulse(
        lambda n: design_hadamard(
            n,
            time_bw_product,
            order,
            row,
            flip_angle=flip_angle,
            passband_ripple=passband_ripple,
            stopband_ripple=stopband_ripple,
            cancel_alpha_phase=cancel_alpha_phase,
        ),
        flip_angle,
        duration=duration,
        dwell=dwell,
        time_bw_product=time_bw_product,
        slice_thickness=slice_thickness,
        return_gz=return_gz,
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


def _slab_pulse(
    design,
    flip_angle,
    *,
    duration,
    dwell,
    time_bw_product,
    slice_thickness,
    return_gz,
    system,
    **event,
):
    """Build the centred RF event for ``design(n)``, a large-tip waveform in radians per sample."""
    system = default_system(system)
    dwell = dwell or system.rf_raster_time
    if return_gz and slice_thickness <= 0:
        raise ValueError("slice_thickness must be > 0 when return_gz=True")
    return _play_slr(
        design(_slr_sample_count(duration, dwell)),
        flip_angle,
        designed=True,
        dwell=dwell,
        time_bw_product=time_bw_product,
        center_pos=0.5,
        return_gz=return_gz,
        slice_thickness=slice_thickness,
        system=system,
        **event,
    )


_SELECTIONS = ("position", "b1")

#: Defaults of the arguments only a slab-selective (``position``) design takes.
_POSITION_ONLY = {
    "duration": DEFAULT_DURATION,
    "freq_offset": 0.0,
    "phase_offset": 0.0,
    "slice_thickness": 0.0,
    "return_gz": False,
    "cancel_alpha_phase": True,
    "max_grad": 0.0,
    "max_slew": 0.0,
    "freq_ppm": 0.0,
    "phase_ppm": 0.0,
}

#: Defaults of the arguments only a B1-selective (``b1``) design takes.
_B1_ONLY = {
    "amplitude": None,
    "passband_center": 1.0,
    "passband_width": None,
    "pulse_type": "st",
    "split_and_reflect": True,
}


def _check_selection(selection, given):
    """Refuse the arguments the chosen selection does not use."""
    if selection not in _SELECTIONS:
        raise ValueError(f"selection must be one of {_SELECTIONS}, got {selection!r}")
    unused = _B1_ONLY if selection == "position" else _POSITION_ONLY
    changed = [name for name, default in unused.items() if given[name] != default]
    if changed:
        raise ValueError(f"{', '.join(changed)} not used with selection={selection!r}")
    if selection == "b1" and given["amplitude"] is None:
        raise ValueError("selection='b1' needs the nominal B1 amplitude")


def make_gslider_pulse(
    flip_angle: float,
    num_subslices: int,
    subslice: int,
    *,
    selection: str = "position",
    amplitude: float | None = None,
    subslice_phase: float = np.pi,
    duration: float = DEFAULT_DURATION,
    delay: float = 0.0,
    dwell: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    time_bw_product: float = 12.0,
    passband_center: float = 1.0,
    passband_width: float | None = None,
    pulse_type: str = "st",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    split_and_reflect: bool = True,
    cancel_alpha_phase: bool = True,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design a gSlider RF pulse with phase encoding of a selected sub-slice.

    Combining one acquisition per phase-encoded sub-slice resolves the slab
    into ``num_subslices`` sub-slices (Setsompop et al., Magn Reson Med
    79:141, 2018). The SLR design uses the specified ``flip_angle``; the
    RF event retains the design amplitude rather than normalizing the
    waveform by area.

    With ``selection='position'``, encoding is spatial along the slice-
    selection gradient. With ``selection='b1'``, encoding instead divides
    a B1 passband into sub-bands ordered by increasing B1, without a gradient.
    Changing a parameter specific to the other selection mode from its default
    raises ``ValueError``.

    Parameters not listed below are as in :func:`make_slr_pulse`.

    Parameters
    ----------
    flip_angle : float
        Flip angle (rad).
    num_subslices : int
        Number of sub-slices or sub-bands.
    subslice : int
        Encoded sub-slice in ``[0, num_subslices)``, from the most negative position or
        lowest B1.
    selection : {'position', 'b1'}, default='position'
        Encoding domain: spatial position or B1 amplitude.
    amplitude : float, default=None
        ``selection='b1'`` only, required: nominal transmit B1 amplitude (T).
    subslice_phase : float, default=np.pi
        Phase of the encoded sub-slice relative to the rest, in rad.
    time_bw_product : float, default=12.0
        Time-bandwidth product.
    passband_center : float, default=1.0
        ``selection='b1'`` only: centre of the selected B1 band, relative to
        ``amplitude``.
    passband_width : float, default=None
        ``selection='b1'`` only: selected B1 band width relative to ``amplitude``; 0.5
        when ``None``.
    pulse_type : {'st', 'ex', 'se', 'inv', 'sat'}, default='st'
        ``selection='b1'`` only: filter ripple transformation (see
        :func:`make_slr_pulse`); the nominal flip angle is ``flip_angle``.
    split_and_reflect : bool, default=True
        ``selection='b1'`` only: split and reflect the sweep about the RF
        centre to retain selectivity at large flip angles.
    slice_thickness : float, default=0.0
        ``selection='position'`` only: whole slab, in m; required when
        ``return_gz``.

    Returns
    -------
    RfEvent or tuple
        RF event, or ``(rf, gz, gzr)`` including the slice-selection gradient
        and its rephaser if ``return_gz=True``.

    Raises
    ------
    ValueError
        If ``subslice`` is out of range, the selection is unknown or needs
        an argument that is missing, the time-bandwidth product does not fit
        the pulse's samples, or a B1 passband reaches zero.

    Notes
    -----
    ``subslice``: positions count under a positive selection gradient.

    For B1 selection, the approximate pulse duration is
    ``2 * time_bw_product / bandwidth``, where ``bandwidth`` is the B1
    passband width in Hz.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> rf = pp.make_gslider_pulse(1.5708, 2, 0)
    >>> rf.use
    'excitation'
    >>> rf = pp.make_gslider_pulse(1.5708, 2, 0, selection="b1", amplitude=20e-6)
    >>> rf.use
    'excitation'
    """
    _check_selection(selection, locals())
    if selection == "b1":
        return _b1_gslider_pulse(
            flip_angle,
            amplitude,
            num_subslices,
            subslice,
            subslice_phase=subslice_phase,
            passband_center=passband_center,
            passband_width=0.5 if passband_width is None else passband_width,
            time_bw_product=time_bw_product,
            pulse_type=pulse_type,
            passband_ripple=passband_ripple,
            stopband_ripple=stopband_ripple,
            split_and_reflect=split_and_reflect,
            dwell=dwell,
            delay=delay,
            system=system,
            use=use,
        )
    return _slab_gslider_pulse(
        flip_angle,
        num_subslices,
        subslice,
        subslice_phase=subslice_phase,
        duration=duration,
        delay=delay,
        dwell=dwell,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        slice_thickness=slice_thickness,
        return_gz=return_gz,
        time_bw_product=time_bw_product,
        passband_ripple=passband_ripple,
        stopband_ripple=stopband_ripple,
        cancel_alpha_phase=cancel_alpha_phase,
        max_grad=max_grad,
        max_slew=max_slew,
        system=system,
        use=use,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
    )


def make_hadamard_pulse(
    flip_angle: float,
    order: int,
    row: int,
    *,
    selection: str = "position",
    amplitude: float | None = None,
    duration: float = DEFAULT_DURATION,
    delay: float = 0.0,
    dwell: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    slice_thickness: float = 0.0,
    return_gz: bool = False,
    time_bw_product: float | None = None,
    passband_center: float = 1.0,
    passband_width: float | None = None,
    pulse_type: str = "st",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    split_and_reflect: bool = True,
    cancel_alpha_phase: bool = True,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design an RF pulse with Hadamard encoding of its sub-bands.

    Acquiring every row of an ``order`` x ``order`` Hadamard matrix and
    combining the images resolves the slab into ``order`` sub-slices (Souza
    et al., J Comput Assist Tomogr 12:1026, 1988). Rows are those of
    ``scipy.linalg.hadamard(order)`` and row 0 has uniform sign. The SLR
    design uses the specified ``flip_angle`` and retains its design amplitude.

    With ``selection='position'``, encoding is spatial along the slice-
    selection gradient. With ``selection='b1'``, encoding instead divides
    a B1 passband into sub-bands ordered by increasing B1, without a gradient.
    Changing a parameter specific to the other selection mode from its default
    raises ``ValueError``.

    Parameters not listed below are as in :func:`make_slr_pulse`.

    Parameters
    ----------
    flip_angle : float
        Flip angle (rad).
    order : int
        Order of the Hadamard matrix, which is the number of sub-slices or
        sub-bands.
    row : int
        Hadamard row index in ``[0, order)``.
    selection : {'position', 'b1'}, default='position'
        Encoding domain: spatial position or B1 amplitude.
    amplitude : float, default=None
        ``selection='b1'`` only, required: nominal transmit B1 amplitude (T).
    time_bw_product : float, default=None
        Time-bandwidth product; 12 for ``selection='position'``, 16 for
        ``'b1'`` when ``None``.
    passband_center : float, default=1.0
        ``selection='b1'`` only: centre of the selected B1 band, relative to
        ``amplitude``.
    passband_width : float, default=None
        ``selection='b1'`` only: width of the selected B1 band, relative to
        ``amplitude``; 1.0 when ``None``.
    pulse_type : {'st', 'ex', 'se', 'inv', 'sat'}, default='st'
        ``selection='b1'`` only: filter ripple transformation (see
        :func:`make_slr_pulse`); the nominal flip angle is ``flip_angle``.
    split_and_reflect : bool, default=True
        ``selection='b1'`` only: split the sweep and reflect it about the
        pulse's centre.
    slice_thickness : float, default=0.0
        ``selection='position'`` only: whole slab, in m; required when
        ``return_gz``.

    Returns
    -------
    RfEvent or tuple
        RF event, or ``(rf, gz, gzr)`` including the slice-selection gradient
        and its rephaser if ``return_gz=True``.

    Raises
    ------
    ValueError
        If ``row`` is out of range, ``order`` is not a power of two, the
        selection is unknown or needs an argument that is missing, or the
        time-bandwidth product does not fit the pulse's samples.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> rf = pp.make_hadamard_pulse(1.5708, 2, 0)
    >>> rf.use
    'excitation'
    >>> rf = pp.make_hadamard_pulse(1.5708, 2, 0, selection="b1", amplitude=20e-6)
    >>> rf.use
    'excitation'
    """
    _check_selection(selection, locals())
    if selection == "b1":
        return _b1_hadamard_pulse(
            flip_angle,
            amplitude,
            order,
            row,
            passband_center=passband_center,
            passband_width=1.0 if passband_width is None else passband_width,
            time_bw_product=16.0 if time_bw_product is None else time_bw_product,
            pulse_type=pulse_type,
            passband_ripple=passband_ripple,
            stopband_ripple=stopband_ripple,
            split_and_reflect=split_and_reflect,
            dwell=dwell,
            delay=delay,
            system=system,
            use=use,
        )
    return _slab_hadamard_pulse(
        flip_angle,
        order,
        row,
        duration=duration,
        delay=delay,
        dwell=dwell,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        slice_thickness=slice_thickness,
        return_gz=return_gz,
        time_bw_product=12.0 if time_bw_product is None else time_bw_product,
        passband_ripple=passband_ripple,
        stopband_ripple=stopband_ripple,
        cancel_alpha_phase=cancel_alpha_phase,
        max_grad=max_grad,
        max_slew=max_slew,
        system=system,
        use=use,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
    )


def make_pins_pulse(
    flip_angle: float,
    slice_thickness: float,
    slice_separation: float,
    *,
    time_bw_product: float = 4.0,
    pulse_type: str = "st",
    filter_type: str = "ls",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    max_b1: float = 18e-6,
    delay: float = 0.0,
    freq_offset: float = 0.0,
    phase_offset: float = 0.0,
    max_grad: float = 0.0,
    max_slew: float = 0.0,
    system=None,
    use: str = "excitation",
    freq_ppm: float = 0.0,
    phase_ppm: float = 0.0,
):
    """Design a PINS RF pulse for periodic slice excitation along z.

    A train of hard subpulses approximates the SLR envelope for
    ``slice_thickness``. A z gradient blip of area ``1 / slice_separation``
    between successive RF subpulses makes the slice profile periodic in
    position with spacing ``slice_separation``. RF power is independent
    of the number of slices (Norris et al., Magn Reson Med 66:1234, 2011).
    The subpulse count is ``time_bw_product * slice_separation / slice_thickness``,
    rounded to an even number. The RF amplitude is normalized by waveform
    area to ``flip_angle``. The recorded RF centre is the pulse midpoint
    for linear-phase filters (``'ls'``, ``'pm'``, ``'ms'``), and the centre
    of the largest subpulse otherwise.

    Parameters
    ----------
    flip_angle : float
        Nominal flip angle (rad).
    slice_thickness : float
        Thickness of each slice (m).
    slice_separation : float
        Distance between slice centres (m); must exceed ``slice_thickness``.
    time_bw_product : float, default=4.0
        Time-bandwidth product of the envelope.
    pulse_type : {'st', 'ex', 'se', 'inv', 'sat'}, default='st'
        Small-tip, excitation, spin-echo, inversion or saturation envelope.
    filter_type : {'ls', 'pm', 'min', 'max', 'ms'}, default='ls'
        FIR design method of the envelope.
    passband_ripple, stopband_ripple : float, default=0.01
        Fractional ripple allowed in the passband and the stopband.
    max_b1 : float, default=1.8e-05
        Peak B1 (T); each subpulse uses the shortest duration on the gradient
        raster that satisfies this bound.
    delay : float, default=0.0
        Delay before the pulse (s).
    freq_offset : float, default=0.0
        Frequency offset (Hz).
    phase_offset : float, default=0.0
        Phase offset (rad).
    max_grad : float, default=0.0
        Gradient limit for the blips and the rephaser, in place of the
        system's.
    max_slew : float, default=0.0
        Slew limit for the blips and the rephaser, in place of the system's.
    system : Opts, default=None
        System limits.
    use : str, default='excitation'
        Pulseq ``use`` tag.
    freq_ppm, phase_ppm : float, default=0.0
        Frequency offset in ppm and phase offset in rad/MHz, scaled by the
        Larmor frequency at ``B0``, as in PyPulseq.

    Returns
    -------
    rf : RfEvent
        The subpulse train.
    gz : GradEvent
        The blip train, an extended trapezoid with the same delay as ``rf``.
    gzr : TrapEvent
        Rephaser of minus the blip area accrued after the RF centre.

    Raises
    ------
    ValueError
        If ``slice_separation`` does not exceed ``slice_thickness``, or the
        envelope would have fewer than eight subpulses.
    """
    system = default_system(system)
    if not 0 < slice_thickness < slice_separation:
        raise ValueError(
            "slice_separation must exceed slice_thickness, and both be > 0"
        )
    count = 2 * math.floor(
        math.ceil(time_bw_product * slice_separation / slice_thickness - 1e-9) / 2
    )
    if count < 8:
        raise ValueError(
            f"PINS needs at least 8 subpulses, and time_bw_product * "
            f"slice_separation / slice_thickness gives {count}"
        )
    envelope = design_slr(
        count,
        time_bw_product,
        pulse_type=pulse_type,
        filter_type=filter_type,
        passband_ripple=passband_ripple,
        stopband_ripple=stopband_ripple,
    )
    rotations = envelope * flip_angle / abs(envelope.sum())

    raster = system.grad_raster_time
    dwell = system.rf_raster_time
    limits = {"max_grad": max_grad, "max_slew": max_slew}
    limits = {key: value for key, value in limits.items() if value}
    blip = _events.make_trapezoid(
        "z", area=1.0 / slice_separation, system=system, **limits
    )
    blip_time = blip.rise_time + blip.flat_time + blip.fall_time
    peak = max_b1 * system.gamma
    hard = raster * max(
        1, math.ceil(np.abs(rotations).max() / (2 * np.pi * peak) / raster - 1e-9)
    )
    period = hard + blip_time
    total = count * hard + (count - 1) * blip_time

    times = (np.arange(round(total / dwell)) + 0.5) * dwell
    index = np.minimum((times // period).astype(int), count - 1)
    on = times - index * period < hard
    signal = np.where(on, rotations[index] / (2 * np.pi * hard), 0.0)
    if filter_type in _LINEAR_PHASE_FILTERS:
        centre = total / 2
    else:
        centre = int(np.argmax(np.abs(rotations))) * period + hard / 2
    start = raster * math.ceil(max(delay, system.rf_dead_time) / raster - 1e-9)
    rf = _events.make_arbitrary_rf(
        signal=signal,
        flip_angle=flip_angle,
        no_signal_scaling=True,
        dwell=dwell,
        delay=start,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        system=system,
        use=use,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
        center=centre,
    )

    vertices, amplitudes = [0.0], [0.0]
    for k in range(count - 1):
        rise = (k + 1) * hard + k * blip_time
        corners = [rise, rise + blip.rise_time]
        levels = [0.0, blip.amplitude]
        if blip.flat_time > 0:
            corners.append(corners[-1] + blip.flat_time)
            levels.append(blip.amplitude)
        corners.append(corners[-1] + blip.fall_time)
        levels.append(0.0)
        vertices += corners
        amplitudes += levels
    vertices.append(total)
    amplitudes.append(0.0)
    vertices, amplitudes = np.asarray(vertices), np.asarray(amplitudes)
    gz = _events.make_extended_trapezoid(
        "z", times=vertices, amplitudes=amplitudes, system=system
    )
    gz.delay = start

    # The centre falls on a blip's apex, its flat top or between blips, where
    # the area accrued is linear in time, so interpolating it is exact.
    accrued = np.concatenate(
        ([0.0], np.cumsum(np.diff(vertices) * (amplitudes[1:] + amplitudes[:-1]) / 2))
    )
    after = accrued[-1] - np.interp(centre, vertices, accrued)
    gzr = _events.make_trapezoid("z", area=-after, system=system, **limits)
    return rf, gz, gzr
