"""Timing the sequence, or the chain of sequences, a sequence function returns."""

from __future__ import annotations

import pypulseqpp as pp

__all__ = ["chain_duration"]


def _chain(result: pp.Sequence | list[pp.Sequence]) -> list[pp.Sequence]:
    return [result] if isinstance(result, pp.Sequence) else list(result)


def chain_duration(result: pp.Sequence | list[pp.Sequence]) -> float:
    """Return the play time (s) of a sequence or a chain of sequences.

    Parameters
    ----------
    result : pypulseqpp.Sequence or list of pypulseqpp.Sequence
        Sequence or ordered sequence chain returned by a sequence function.

    Returns
    -------
    float
        The sum of the total durations :meth:`pypulseqpp.Sequence.duration`
        reports for the sequences.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> def one_delay(seconds):
    ...     seq = pp.Sequence(pp.Opts())
    ...     seq.add_block(pp.make_delay(seconds))
    ...     return seq
    >>> round(sequences.chain_duration([one_delay(1e-3), one_delay(2e-3)]), 9)
    0.003
    """
    return float(sum(seq.duration()[0] for seq in _chain(result)))
