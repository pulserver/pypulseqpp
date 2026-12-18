"""Named waveform and timing results returned under ``compat=False``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "AdcEchoes",
    "AdcTimes",
    "EventDefinitions",
    "GradientStatistics",
    "RfBandwidth",
    "RfDefinition",
    "RfGradients",
    "RfInstances",
    "RfTimes",
    "Waveforms",
    "WaveformsAndTimes",
]

#: Pulseq's RF uses, in the order `supported_rf_uses` lists them.
RF_USES = (
    "excitation",
    "refocusing",
    "inversion",
    "saturation",
    "preparation",
    "other",
    "undefined",
)

#: What a `use` reads as in a library row, which is its first letter.
_BY_CODE = {use[0]: use for use in RF_USES}


def use_of(code: str) -> str:
    """Return the RF use a stored code denotes; `undefined` for any other code.

    Parameters
    ----------
    code : str
        A use as a library row records it, which is its first letter.

    Returns
    -------
    str
        One of `RF_USES`.
    """
    return _BY_CODE.get(code, "undefined")


@dataclass(frozen=True)
class Waveforms:
    """Gradient corner waveforms and an optional complex RF envelope.

    Attributes
    ----------
    gx, gy, gz : numpy.ndarray
        ``(2, n)``: time (s), then gradient amplitude (Hz/m), after each
        block's rotation.
    rf : numpy.ndarray or None
        ``(2, n)``: time (s), then complex RF amplitude (Hz); None unless RF
        expansion was requested.
    """

    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray
    rf: np.ndarray | None = None

    @property
    def channels(self) -> list[np.ndarray]:
        """List of gradient channels with the RF waveform appended if present (PyPulseq format)."""
        channels = [self.gx, self.gy, self.gz]
        if self.rf is not None:
            channels.append(self.rf)
        return channels

    @property
    def duration(self) -> float:
        """Latest time present on any channel, in seconds."""
        ends = [channel[0, -1] for channel in self.channels if channel.shape[1]]
        return float(max(ends)) if ends else 0.0


@dataclass(frozen=True)
class RfTimes:
    """RF pulse centre times in play order, for all Pulseq RF uses.

    Attributes
    ----------
    t : numpy.ndarray
        Centre time of each pulse (s).
    freq_offset : numpy.ndarray
        Frequency offset (Hz), ppm offset included.
    phase_offset : numpy.ndarray
        Phase offset (rad), ppm offset included, plus ``2*pi*freq_offset*centre`` where
        ``centre`` is the pulse centre relative to the start of the RF event.
    use : tuple[str, ...]
        RF use of each pulse, one of `RF_USES`.
    block : numpy.ndarray
        1-based block of each pulse.
    """

    t: np.ndarray
    freq_offset: np.ndarray
    phase_offset: np.ndarray
    use: tuple[str, ...]
    block: np.ndarray

    def of(self, *uses: str) -> RfTimes:
        """Select pulses with any of the specified use tags.

        An undefined use is not implicitly included with excitation; request
        both tags to reproduce the PyPulseq excitation group.

        Parameters
        ----------
        *uses : str
            The uses to keep, each one of `RF_USES`.

        Returns
        -------
        RfTimes
            The pulses carrying one of ``uses``, in play order.

        Raises
        ------
        ValueError
            If a use is not one of `RF_USES`.
        """
        unknown = set(uses) - set(RF_USES)
        if unknown:
            raise ValueError(
                f"unknown RF use(s) {sorted(unknown)}; expected one of {RF_USES}"
            )
        keep = np.array([tag in set(uses) for tag in self.use], dtype=bool)
        return RfTimes(
            t=self.t[keep],
            freq_offset=self.freq_offset[keep],
            phase_offset=self.phase_offset[keep],
            use=tuple(tag for tag, taken in zip(self.use, keep, strict=True) if taken),
            block=self.block[keep],
        )

    @property
    def tfp(self) -> np.ndarray:
        """``(3, n)`` array of time, frequency and phase in separate rows (PyPulseq format)."""
        return np.vstack((self.t, self.freq_offset, self.phase_offset))

    def __len__(self) -> int:
        return int(self.t.size)


@dataclass(frozen=True)
class AdcTimes:
    """ADC sampling times and offsets, per window and per sample.

    Attributes
    ----------
    t : numpy.ndarray
        Per sample: time (s) from the start of the scan.
    freq_offset, phase_offset : numpy.ndarray
        Per window: the stored frequency offset (Hz) and phase offset (rad),
        without ppm terms.
    phase_modulation : numpy.ndarray
        Per sample: phase modulation (rad).
    sample_phase : numpy.ndarray
        Per sample: phase offset (rad), ppm terms and phase modulation, plus
        ``frequency*time`` within the ADC event without the factor 2*pi, as
        the MATLAB toolbox's ``fp_adc`` computes it.
    sample_frequency : numpy.ndarray
        Per sample: frequency (Hz).
    block : numpy.ndarray
        Per window: 1-based block.
    num_samples : numpy.ndarray
        Per window: number of samples.
    """

    t: np.ndarray
    freq_offset: np.ndarray
    phase_offset: np.ndarray
    phase_modulation: np.ndarray
    sample_phase: np.ndarray
    sample_frequency: np.ndarray
    block: np.ndarray
    num_samples: np.ndarray

    @property
    def fp(self) -> np.ndarray:
        """``(n_windows, 2)`` array of frequency and phase offsets (PyPulseq ``fp_adc``)."""
        return np.stack((self.freq_offset, self.phase_offset), axis=-1)

    def __len__(self) -> int:
        return int(self.t.size)


@dataclass(frozen=True)
class WaveformsAndTimes:
    """Waveforms, RF centres and ADC timing, including all RF use tags.

    The PyPulseq-compatible tuple is ``(waveforms.channels,
    rf.of("excitation", "undefined").tfp, rf.of("refocusing").tfp,
    adc.t, adc.fp)``.
    """

    waveforms: Waveforms
    rf: RfTimes
    adc: AdcTimes


@dataclass(frozen=True)
class RfBandwidth:
    """RF bandwidth, complex spectrum and passband properties.

    All frequencies are in Hz. The spectrum frequency axis is centred on
    the RF pulse carrier, while ``band_offsets`` are relative to that carrier.
    A single passband centred there has zero band offset. The PyPulseq-compatible
    tuple is ``(bandwidth, spectrum, frequency)``.

    Attributes
    ----------
    bandwidth : float
        Interval between the outermost threshold crossings at ``cutoff`` times
        the global spectral peak, including all bands.
    spectrum : numpy.ndarray
        Complex Fourier transform of the envelope, one value per ``frequency``.
    frequency : numpy.ndarray
        Frequency of each spectral bin. The PyPulseq-compatible tuple uses the
        upstream frequency axis, shifted down by one bin.
    band_offsets : numpy.ndarray
        Magnitude-weighted centre of each band, lowest first.
    band_bandwidths : numpy.ndarray
        Width of each band at ``cutoff`` of that band's own peak.
    """

    bandwidth: float
    spectrum: np.ndarray
    frequency: np.ndarray
    band_offsets: np.ndarray
    band_bandwidths: np.ndarray

    @property
    def num_bands(self) -> int:
        """Number of bands; one for a pulse with a single passband."""
        return int(self.band_offsets.size)


@dataclass(frozen=True)
class AdcEchoes:
    """K-space encoding axes, echo sample indices and compact trajectory representation.

    One entry per ADC block, in block order; see
    :meth:`pypulseqpp.Sequence.adc_echoes`.

    Attributes
    ----------
    block : NDArray[np.int32]
        ``(n,)``: the 1-based block.
    num_samples : NDArray[np.int32]
        ``(n,)``: ADC sample counts.
    first_sample : NDArray[np.int64]
        ``(n,)``: the column of its first sample in
        :meth:`pypulseqpp.Sequence.adc_kspace`.
    moving : NDArray[np.bool_]
        ``(n, 3)``: flags for non-negligible k-space extent along each rotated axis.
    echo : NDArray[np.int32]
        ``(n, 2)``: first and last 0-based echo sample indices (see Notes);
        -1 for a stationary readout or one with fewer than two samples.
    start : NDArray[np.float64] or None
        ``(n, 3)``: k-space location of the first ADC sample after block rotation, in 1/m.
    path : NDArray[np.int32] or None
        ``(n,)``: index of each readout path in :attr:`paths`.
    paths : tuple of NDArray[np.float64] or None
        Distinct ``(3, samples)`` k-space trajectories relative to their first
        ADC sample, in 1/m along the channel axes before block rotation.
    rotation : NDArray[np.int32] or None
        ``(n,)``: index of each readout rotation in :attr:`rotations` (-1 if absent).
    rotations : NDArray[np.float64] or None
        ``(m, 3, 3)``: distinct readout block rotation matrices.

    Notes
    -----
    Echo indices span the first and last samples whose distance to the
    k-space centre, evaluated over the moving axes, is no greater than
    the nearest sample's distance plus 1% of the larger adjacent k-space
    sample step.

    For readout ``r``, the ADC sampling locations returned by
    :meth:`pypulseqpp.Sequence.adc_kspace` are
    ``start[r, :, None] + R @ paths[path[r]]``, where ``R`` is
    ``rotations[rotation[r]]`` or the identity if the rotation index is -1.
    Readouts with identical trajectories up to their starting location or
    block rotation share a path.

    :attr:`start`, :attr:`path`, :attr:`paths`, :attr:`rotation` and
    :attr:`rotations` are None if an ADC block contains an excitation,
    a refocusing pulse or a pulse of undefined use, or if there is more
    than one distinct path per 16 readouts.
    """

    block: np.ndarray
    num_samples: np.ndarray
    first_sample: np.ndarray
    moving: np.ndarray
    echo: np.ndarray
    start: np.ndarray | None = None
    path: np.ndarray | None = None
    paths: tuple[np.ndarray, ...] | None = None
    rotation: np.ndarray | None = None
    rotations: np.ndarray | None = None


@dataclass(frozen=True)
class RfGradients:
    """Gradient amplitudes and constancy flags during each RF pulse on the channel axes.

    One entry per block with RF, in play order; see
    :meth:`pypulseqpp.Sequence.rf_gradients`.

    Attributes
    ----------
    block : NDArray[np.int32]
        ``(n,)``: the 1-based block.
    steady : NDArray[np.bool_]
        ``(n, 3)``: whether x, y and z gradient amplitudes are constant between
        the first and last RF samples; absent gradients are constant at zero.
    gradient : NDArray[np.float64]
        ``(n, 3)``: the gradient along x, y and z at the pulse's centre, in
        Hz/m.
    """

    block: np.ndarray
    steady: np.ndarray
    gradient: np.ndarray


@dataclass(frozen=True)
class EventDefinitions:
    """Mapping from event IDs to definition IDs.

    Entry ``i`` corresponds to event ID ``i + 1`` and stores a 1-based
    definition ID. Definitions specify fixed waveform and timing properties;
    instance-specific parameters, such as amplitude, frequency offset and
    phase offset, do not distinguish them. This separation allows pulse
    generators to reuse fixed data across events. See
    :meth:`pypulseqpp.Sequence.event_definitions`.

    Attributes
    ----------
    rf : NDArray[np.int32]
        ``(r,)``: by RF id.
    gradient : NDArray[np.int32]
        ``(g,)``: by gradient id, trapezoids and arbitrary gradients under one
        numbering.
    adc : NDArray[np.int32]
        ``(a,)``: by ADC id.

    Notes
    -----
    RF definitions comprise the magnitude, phase and time shapes, delay,
    centre and use. Amplitude, frequency and phase offsets (including ppm terms)
    are instance parameters.

    Trapezoid definitions comprise rise, flat and fall times and delay; arbitrary
    gradient definitions comprise time shape and delay. Amplitude and the
    arbitrary gradient waveform are instance parameters.

    ADC definitions comprise sample count, dwell time and delay. Frequency and
    phase offsets and phase modulation are instance parameters.
    """

    rf: np.ndarray
    gradient: np.ndarray
    adc: np.ndarray


@dataclass(frozen=True)
class RfDefinition:
    """Unit-peak complex RF waveform with timing and use for a distinct RF definition.

    The transmit-channel waveform of an instance is
    ``amplitude * peak_hz * waveform`` in Hz, evaluated at ``time``; see
    :meth:`pypulseqpp.Sequence.rf_instances`.

    Attributes
    ----------
    waveform : NDArray[np.complex128]
        ``(channels, samples)`` complex RF waveform per transmit channel, unit peak
        magnitude, block RF shim applied.
    peak_hz : float
        The peak magnitude, over all channels and samples, of the RF
        amplitude of the base instance, in Hz.
    time : NDArray[np.float64]
        ``(samples,)``: the sample times in s from the start of the RF event,
        its delay excluded. The channels share one time base.
    delay : float
        The delay of the RF event within its block, in s.
    center : float
        The RF pulse centre in s from the start of the RF event, as the event
        states it.
    use : str
        The RF use: ``'excitation'``, ``'refocusing'``, ``'inversion'``,
        ``'saturation'``, ``'preparation'``, ``'other'`` or ``'undefined'``.
    flip_deg : float
        The flip angle of the base instance's RF event in degrees, as
        :meth:`pypulseqpp.Sequence.rf_flip_angles` gives it, so without the RF shim.

    Notes
    -----
    ``waveform``: a single-transmit pulse has one row, a dynamic pTx pulse one per
    channel, and a single-transmit pulse under an RF shim one per shim weight. The RF
    event's frequency and phase offsets are playout parameters and are not applied.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> rf = pp.make_block_pulse(np.pi / 6, duration=1e-3, system=system)
    >>> _ = seq.add_block(rf)
    >>> _ = seq.add_block(rf)
    >>> definition = seq.rf_instances().definitions[0]
    >>> definition.use, round(definition.flip_deg)
    ('undefined', 30)
    """

    waveform: np.ndarray
    peak_hz: float
    time: np.ndarray
    delay: float
    center: float
    use: str
    flip_deg: float


@dataclass(frozen=True)
class RfInstances:
    """RF instances mapped to distinct pulse definitions.

    One instance per block that contains an RF event, in block order; see
    :meth:`pypulseqpp.Sequence.rf_instances`.

    Attributes
    ----------
    definitions : tuple[RfDefinition, ...]
        Distinct pulse definitions in order of first occurrence.
    definition : NDArray[np.intp]
        ``(n,)``: index of each instance's pulse definition in ``definitions``.
    amplitude : NDArray[np.float64]
        ``(n,)``: RF amplitude relative to each definition's base instance.

    Notes
    -----
    ``amplitude``: the base instance is the first with a nonzero RF amplitude, so its
    amplitude is 1. For a definition whose instances all have zero RF amplitude, the relative
    amplitudes are 1 and ``peak_hz`` is zero.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> rf = pp.make_block_pulse(np.pi / 6, duration=1e-3, system=system)
    >>> _ = seq.add_block(rf)
    >>> _ = seq.add_block(rf)
    >>> instances = seq.rf_instances()
    >>> instances.definition.tolist(), instances.amplitude.tolist()
    ([0, 0], [1.0, 1.0])
    """

    definitions: tuple[RfDefinition, ...]
    definition: np.ndarray
    amplitude: np.ndarray


@dataclass(frozen=True)
class GradientStatistics:
    """Statistics of each gradient event's waveform, along its channel axis.

    Entry ``i`` is gradient id ``i + 1``; see
    :meth:`pypulseqpp.Sequence.gradient_statistics`.

    Attributes
    ----------
    peak_slew : NDArray[np.float64]
        ``(g,)``: the steepest slew rate, in Hz/m/s.
    energy : NDArray[np.float64]
        ``(g,)``: the integral of the squared gradient, in (Hz/m)^2 s.
    slew_energy : NDArray[np.float64]
        ``(g,)``: the integral of the squared slew rate, in (Hz/m/s)^2 s.
    """

    peak_slew: np.ndarray
    energy: np.ndarray
    slew_energy: np.ndarray
