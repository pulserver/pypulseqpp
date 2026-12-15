"""Writing and timing the sequence, or the chain of sequences, a sequence function returns."""

from __future__ import annotations

from pathlib import Path

import pypulseqpp as pp

__all__ = ["chain_duration", "write_chain"]


def _chain(result: pp.Sequence | list[pp.Sequence]) -> list[pp.Sequence]:
    return [result] if isinstance(result, pp.Sequence) else list(result)


def _paths(path: Path, chain: list[pp.Sequence]) -> list[Path]:
    paths = [path] if chain else []
    for index, seq in enumerate(chain[1:], start=1):
        name = f"{path.stem}_{seq.get_definition('Name') or index}"
        while path.with_name(f"{name}.seq") in paths:
            name = f"{name}_{index}"
        paths.append(path.with_name(f"{name}.seq"))
    return paths


def write_chain(
    result: pp.Sequence | list[pp.Sequence],
    path: str | Path,
    *,
    binary: bool = False,
) -> list[str]:
    """Write a sequence, or a chain of sequences, as Pulseq files.

    One sequence is written at ``path``. A chain is a list of sequences played
    in order, prescans first and the main sequence last: the first is written
    at ``path`` and each later one beside it as ``<stem>_<Name>.seq``, where
    ``<Name>`` is the sequence's ``Name`` definition, or its position in the
    chain, counted from 0 at the first, when it has none. A later file whose
    name an earlier file has taken is written as
    ``<stem>_<Name>_<position>.seq``, where ``<position>`` is its position in
    the chain, so every sequence has a file of its own. Each file but the last
    records the next file's name as its ``NextSequence`` definition, so an
    interpreter plays the chain as one scan while every file stays one
    repeating unit. The definition is recorded in the file and not on the
    sequence.

    Parameters
    ----------
    result : pypulseqpp.Sequence or list of pypulseqpp.Sequence
        What a sequence function returns.
    path : str or pathlib.Path
        Where the first file of the chain is written.
    binary : bool, default=False
        Write the binary form instead of signed text.

    Returns
    -------
    list of str
        The written paths, in play order.

    See Also
    --------
    pypulseqpp.io.read_chain : Read the files of a chain in play order.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> def one_delay(name):
    ...     seq = pp.Sequence(pp.Opts())
    ...     seq.add_block(pp.make_delay(1e-3))
    ...     seq.set_definition("Name", name)
    ...     return seq
    >>> directory = pathlib.Path(tempfile.mkdtemp())
    >>> written = sequences.write_chain(
    ...     [one_delay("calibration"), one_delay("scan")], directory / "scan.seq"
    ... )
    >>> [pathlib.Path(path).name for path in written]
    ['scan.seq', 'scan_scan.seq']
    >>> [str(path.name) for path, _ in pp.io.read_chain(written[0])]
    ['scan.seq', 'scan_scan.seq']
    """
    chain = _chain(result)
    paths = _paths(Path(path), chain)
    for index, (seq, target) in enumerate(zip(chain, paths, strict=True)):
        written = seq.remove_duplicates()
        if index + 1 < len(chain):
            written.set_definition("NextSequence", paths[index + 1].name)
        pp.io.write(written, target, binary=binary, remove_duplicates=False)
    return [str(target) for target in paths]


def chain_duration(result: pp.Sequence | list[pp.Sequence]) -> float:
    """Return the play time (s) of a sequence or a chain of sequences.

    Parameters
    ----------
    result : pypulseqpp.Sequence or list of pypulseqpp.Sequence
        What a sequence function returns.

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
