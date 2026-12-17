"""Receive-gain prescan readout counts and the noise scan."""

from __future__ import annotations

__all__ = [
    "GAIN_CALIBRATION_DURATION",
    "NOISE_READOUTS",
    "gain_calibration_readouts",
    "noise_scan",
]

import numpy as np

import pypulseqpp as pp

from ._readout._common import quiet_delay

#: Shortest receive-gain calibration (s): the imaging repetitions a prescan
#: plays last at least this long, so a short repetition is played many times
#: and a long one once.
GAIN_CALIBRATION_DURATION = 0.5

#: Readouts of a noise scan: enough samples per channel pair for a coil
#: noise covariance at the main readout's sample count.
NOISE_READOUTS = 32


def gain_calibration_readouts(
    seq: pp.Sequence,
    repetitions: int | None = None,
    duration: float = GAIN_CALIBRATION_DURATION,
) -> int:
    """Return the number of ADC events to acquire during the receive-gain prescan.

    A receive-gain prescan executes the sequence from block 1 until it has acquired the
    number of readouts specified by ``NumGainCalibrationReadouts``. This function
    determines a count encompassing complete structural repetitions, as identified by
    :meth:`~pypulseqpp.Sequence.repetition` after deduplication. An imaging repetition
    contains a readout marked neither ``NAV`` nor ``PHASECORR``. Preceding dummy
    repetitions execute during the prescan, and their acquisitions (including navigators
    and phase-correction references) also contribute to the count. Readouts marked
    ``NOPRESCAN`` execute without acquisition and are excluded. Unless ``repetitions``
    is specified, the count includes the fewest complete imaging repetitions whose total
    duration reaches ``duration``, or all repetitions if the scan is shorter.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The designed sequence, its definitions set.
    repetitions : int, default=None
        Imaging repetitions the prescan plays, at least one; ``None`` takes
        as many as ``duration`` asks.
    duration : float, default=GAIN_CALIBRATION_DURATION
        Shortest time (s) the imaging repetitions of the prescan last.

    Returns
    -------
    int
        Readouts the prescan acquires.

    Raises
    ------
    ValueError
        If ``repetitions`` is below one, or the sequence has fewer imaging
        repetitions than it names.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> seq = sequences.gre2D_sequence(n_y=8, n_dummy=2)
    >>> sequences.gain_calibration_readouts(seq, repetitions=3)
    3
    """
    if repetitions is not None and repetitions < 1:
        raise ValueError(f"a prescan plays at least one repetition, not {repetitions}")
    # The repetition of the file the sequence is written as, its events merged.
    seq = seq.remove_duplicates()
    size, _ = seq.repetition()
    acquires = np.asarray(seq._native.block_events())[:, 4] > 0
    readouts = np.flatnonzero(acquires)
    found = seq.evaluate_labels(evolution="adc")
    navigator = (np.asarray(found.get("NAV", 0)) != 0) | (
        np.asarray(found.get("PHASECORR", 0)) != 0
    )
    navigator = np.broadcast_to(navigator, readouts.shape)
    imaging = np.unique(readouts[~navigator] // size) if size else np.array([], int)
    if repetitions is None:
        # The fewest imaging repetitions that last `duration` together.
        durations = np.asarray(seq._native.block_durations())
        lasting = np.cumsum(
            [durations[r * size : (r + 1) * size].sum() for r in imaging]
        )
        repetitions = max(
            1,
            min(int(np.searchsorted(lasting, duration * (1 - 1e-9))) + 1, imaging.size),
        )
    if imaging.size < repetitions:
        raise ValueError(
            f"the sequence has {imaging.size} imaging repetitions of {size} "
            f"blocks, fewer than the {repetitions} a prescan plays"
        )
    end = (int(imaging[repetitions - 1]) + 1) * size
    exempt = seq.evaluate_labels(evolution="blocks").get("NOPRESCAN", 0)
    exempt = np.broadcast_to(np.asarray(exempt) != 0, acquires.shape)
    return int(np.count_nonzero(acquires[:end] & ~exempt[:end]))


def noise_scan(
    system: pp.Opts | None = None,
    *,
    dwell: float,
    n_samples: int,
    n_readouts: int = NOISE_READOUTS,
) -> pp.Sequence:
    """Design a noise scan: readouts with the RF and gradients off.

    All noise acquisitions use ``dwell`` and ``n_samples`` and are labelled ``NOISE``
    (set once on the first readout). Matching the imaging receiver bandwidth permits
    noise covariance estimation for prewhitening. One ADC event is reused in every
    block. The acquisition duration is followed by ``Opts.adc_dead_time`` and the
    segment quiet interval required by the readout modules (``adc_ssp_clearance``,
    ``segment_dead_time`` and ``segment_ringdown_time``), rounded to the block-duration
    raster.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        Scanner limits and rasters; ``None`` takes the default system.
    dwell : float
        Sample spacing (s), on the ADC raster.
    n_samples : int
        Samples per readout.
    n_readouts : int, default=NOISE_READOUTS
        Readouts acquired, at least one.

    Returns
    -------
    pypulseqpp.Sequence
        The noise scan, with the ``Name`` definition ``"noise"``.

    Raises
    ------
    ValueError
        If ``n_readouts`` or ``n_samples`` is below one.

    Examples
    --------
    >>> from pypulseqpp import sequences
    >>> seq = sequences.noise_scan(dwell=4e-6, n_samples=256, n_readouts=4)
    >>> len(seq.block_events)
    4
    """
    if n_readouts < 1 or n_samples < 1:
        raise ValueError(
            f"a noise scan acquires at least one readout of one sample, "
            f"not {n_readouts} of {n_samples}"
        )
    system = pp.Opts() if system is None else system
    seq = pp.Sequence(system)
    adc = pp.make_adc(num_samples=n_samples, dwell=dwell, system=system)
    readout = pp.ceil_to_raster(
        pp.calc_duration(adc) + system.adc_dead_time, system.block_duration_raster
    )
    probe = pp.Sequence(system)
    probe.add_block(adc, pp.make_delay(readout))
    wait = pp.make_delay(readout + quiet_delay(probe, system))
    noise = pp.make_label(label="NOISE", type="SET", value=True)
    seq.add_block(adc, wait, noise)
    for _ in range(n_readouts - 1):
        seq.add_block(adc, wait)
    seq.set_definition("Name", "noise")
    return seq
