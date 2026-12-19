"""Pulseq sequence and sequence-chain I/O, including system metadata and diffusion tables."""

from __future__ import annotations

__all__ = [
    "SequenceLibraries",
    "Shape",
    "get_diffusion_table",
    "read",
    "read_chain",
    "read_diffusion_table",
    "record_diffusion_table",
    "set_diffusion_table",
    "uniform_directions",
    "write",
]

import os as _os
import pathlib as _pathlib
import typing as _typing
import warnings as _warnings

import pypulseqpp as _pp
from pypulseqpp import safety as _safety
from pypulseqpp._diffusion import (
    get_diffusion_table,
    read_diffusion_table,
    record_diffusion_table,
    set_diffusion_table,
    uniform_directions,
)
from pypulseqpp._libraries import SequenceLibraries, Shape

#: Definitions a file may state its design limits in, and the ``Opts``
#: argument each one supplies. A file written by this package carries none of
#: them, and the values are read in the base units of a ``.seq`` file: Hz/m
#: for a gradient amplitude, Hz/m/s for a slew rate and tesla for the field.
_LIMITS = {
    "MaxGrad": "max_grad",
    "MaxSlew": "max_slew",
    "B0": "B0",
}


def _stated(seq, name: str) -> float | None:
    """Return a single-valued definition, or None when the file has none."""
    value = seq.get_definition(name)
    if value == "" or value is None:
        return None
    return float(value[0] if isinstance(value, list) else value)


def read(
    file_path: str | _os.PathLike[str] | _typing.BinaryIO,
    *,
    max_grad: float | None = None,
    max_slew: float | None = None,
    detect_rf_use: bool = False,
    remove_duplicates: bool = True,
    verify: bool = False,
):
    """Read a Pulseq file and construct a sequence with file-derived system limits.

    Unlike :meth:`~pypulseqpp.Sequence.read`, which preserves the existing system, this
    function constructs the system from the file. The checks in :mod:`pypulseqpp.safety`
    can therefore use limits derived from the sequence. Text and binary formats are
    identified automatically from the file contents.

    Rasters are read from the file, as are the ``MaxGrad``, ``MaxSlew`` and ``B0``
    definitions when present. Explicit arguments ``max_grad`` and ``max_slew`` take
    precedence over the stored limits. When neither source specifies a gradient or
    slew-rate limit, the larger of the default in :class:`~pypulseqpp.Opts` and the
    maximum per-axis value in the sequence is used. Dead times are not stored in a
    ``.seq`` file and retain their default values.

    Parameters
    ----------
    file_path : str | os.PathLike[str] | typing.BinaryIO
        The file to read, or a binary file object whose ``read()`` returns its
        contents.
    max_grad : float, default=None
        Gradient amplitude limit (Hz/m). ``None`` uses the stored limit, or the larger
        of the default and the peak per-axis amplitude.
    max_slew : float, default=None
        Slew-rate limit (Hz/m/s), resolved the same way.
    detect_rf_use : bool, default=False
        Assign a use to each RF event without one, as
        :meth:`~pypulseqpp.Sequence.detect_rf_use` does.
    remove_duplicates : bool, default=True
        Collapse identical library rows after reading.
    verify : bool, default=False
        Verify the stored file signature; reject unsigned files.

    Returns
    -------
    pypulseqpp.Sequence
        The sequence, with ``system`` built from the file.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist.
    RuntimeError
        If the file cannot be parsed, or ``verify`` is set and the signature
        does not match.
    TypeError
        If a file object returns text, as one opened in text mode does.

    See Also
    --------
    write : Write a sequence to a Pulseq file.
    pypulseqpp.Sequence.read : Read into an existing sequence, keeping its system.

    Notes
    -----
    ``detect_rf_use``: files before revision 1.5.0 record no use.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pypulseqpp as pp
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "gre.seq"
    >>> system = pp.Opts(max_grad=80.0, grad_unit="mT/m")
    >>> seq = pp.Sequence(system)
    >>> seq.add_block(pp.make_trapezoid("x", area=4000, duration=2e-3, system=system))
    1
    >>> _ = pp.io.write(seq, path)

    The file specifies no gradient limit. The inferred limit accommodates the
    maximum amplitude in the sequence, which exceeds the default system limit:

    >>> loaded = pp.io.read(path)
    >>> loaded.num_blocks, loaded.system.max_grad > pp.Opts().max_grad
    (1, True)
    """
    seq = _pp.Sequence()
    seq.read(
        file_path,
        detect_rf_use=detect_rf_use,
        remove_duplicates=remove_duplicates,
        verify=verify,
    )

    stated = {
        argument: value
        for name, argument in _LIMITS.items()
        if (value := _stated(seq, name)) is not None
    }
    if max_grad is not None:
        stated["max_grad"] = float(max_grad)
    if max_slew is not None:
        stated["max_slew"] = float(max_slew)

    rasters = {
        "rf_raster_time": seq.rf_raster_time,
        "grad_raster_time": seq.grad_raster_time,
        "adc_raster_time": seq.adc_raster_time,
        "block_duration_raster": seq.block_duration_raster,
    }
    # Measure arbitrary gradients on the file's raster, not the default one.
    default = _pp.Opts(**rasters)
    if "max_grad" not in stated:
        reached = _safety.check_max_grad(seq, default)[1].per_axis.value
        stated["max_grad"] = max(default.max_grad, float(reached))
    if "max_slew" not in stated:
        reached = _safety.check_max_slew(seq, default)[1].per_axis.value
        stated["max_slew"] = max(default.max_slew, float(reached))

    seq.system = _pp.Opts(**rasters, **stated)
    return seq


def read_chain(
    file_path: str | _os.PathLike[str],
    *,
    detect_rf_use: bool = False,
    remove_duplicates: bool = True,
    verify: bool = False,
) -> list[tuple[_pathlib.Path, _typing.Any]]:
    """Read a chain of Pulseq files linked by ``NextSequence`` definitions, in execution order.

    Each ``NextSequence`` path is relative to the directory containing the current file,
    as generated by :func:`write` for scans with prescans. Each file is loaded with
    :func:`read`.

    Parameters
    ----------
    file_path : str | os.PathLike[str]
        The first file of the chain.
    detect_rf_use : bool, default=False
        Assign a use to each unlabelled RF event of every file, as :func:`read`
        does.
    remove_duplicates : bool, default=True
        Collapse identical library rows of every file after reading.
    verify : bool, default=False
        Verify the stored signature of every file.

    Returns
    -------
    list of (pathlib.Path, pypulseqpp.Sequence)
        Pairs of resolved file paths and their sequences in execution order.

    Raises
    ------
    FileNotFoundError
        If a file of the chain does not exist.
    ValueError
        If the chain contains a cycle.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pypulseqpp as pp
    >>> directory = pathlib.Path(tempfile.mkdtemp())
    >>> for name, following in (("scan.seq", "scan_main.seq"), ("scan_main.seq", "")):
    ...     seq = pp.Sequence(pp.Opts())
    ...     _ = seq.add_block(pp.make_delay(1e-3))
    ...     if following:
    ...         seq.set_definition("NextSequence", following)
    ...     _ = pp.io.write(seq, directory / name)
    >>> [path.name for path, _ in pp.io.read_chain(directory / "scan.seq")]
    ['scan.seq', 'scan_main.seq']
    """
    chain = []
    played: set[_pathlib.Path] = set()
    current = _pathlib.Path(file_path)
    while True:
        if not current.is_file():
            raise FileNotFoundError(f"sequence chain file not found: {current}")
        resolved = current.resolve()
        if resolved in played:
            raise ValueError(f"the NextSequence chain returns to {current}")
        played.add(resolved)
        with _warnings.catch_warnings():
            _warnings.filterwarnings(
                "ignore", message=r"read\(\): detect_rf_use had nothing to do"
            )
            seq = read(
                current,
                detect_rf_use=detect_rf_use,
                remove_duplicates=remove_duplicates,
                verify=verify,
            )
        chain.append((current, seq))
        following = seq.get_definition("NextSequence")
        if following in ("", None):
            return chain
        current = current.parent / str(following)


def _chain_paths(path: _pathlib.Path, chain: list) -> list[_pathlib.Path]:
    paths = [path] if chain else []
    for index, seq in enumerate(chain[1:], start=1):
        name = f"{path.stem}_{seq.get_definition('Name') or index}"
        while path.with_name(f"{name}.seq") in paths:
            name = f"{name}_{index}"
        paths.append(path.with_name(f"{name}.seq"))
    return paths


def write(
    seq,
    file_path: str | _os.PathLike[str],
    *,
    binary: bool = False,
    create_signature: bool = True,
    remove_duplicates: bool = True,
    check_timing: bool = True,
) -> list[str]:
    """Write a sequence, or a chain of sequences, as Pulseq files.

    A single sequence is written at ``file_path``. For a sequence chain in execution
    order (prescans first, main sequence last), the first file uses ``file_path`` and
    subsequent files are written in the same directory as ``<stem>_<Name>.seq``. The
    name is taken from each sequence's ``Name`` definition, or its zero-based position
    in the chain if that definition is absent. If the name is already in use,
    ``<stem>_<Name>_<position>.seq`` is used instead. Every file except the last
    contains a ``NextSequence`` definition naming the next file. An interpreter can
    execute the chain as one scan while each file remains a separate repeating unit.
    Links are stored in the files without modifying the input sequences. An explicit
    chain ends at its last sequence, even if that sequence carries an old link.
    A single sequence passed without a list keeps any existing link.

    Parameters
    ----------
    seq : pypulseqpp.Sequence or list of pypulseqpp.Sequence
        Sequence or chain to write; not modified.
    file_path : str | os.PathLike[str]
        Destination path of the first file.
    binary : bool, default=False
        Write the binary form instead of text. The binary writer runs no
        timing check.
    create_signature : bool, default=True
        Append an MD5 signature, in both forms.
    remove_duplicates : bool, default=True
        Write a deduplicated copy, leaving ``seq`` as it is.
    check_timing : bool, default=True
        Text only: run the timing check first, warning on findings and
        recording ``TotalDuration``.

    Returns
    -------
    list of str
        The written paths, in play order.

    See Also
    --------
    read : Read a Pulseq sequence file.
    read_chain : Read the files of a chain in play order.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pypulseqpp as pp
    >>> directory = pathlib.Path(tempfile.mkdtemp())
    >>> def one_delay(name):
    ...     seq = pp.Sequence(pp.Opts())
    ...     seq.add_block(pp.make_delay(1e-3))
    ...     seq.set_definition("Name", name)
    ...     return seq
    >>> [pathlib.Path(path).name for path in pp.io.write(one_delay("scan"), directory / "gre.seq")]
    ['gre.seq']
    >>> written = pp.io.write(
    ...     [one_delay("calibration"), one_delay("scan")], directory / "scan.seq"
    ... )
    >>> [pathlib.Path(path).name for path in written]
    ['scan.seq', 'scan_scan.seq']
    >>> [str(path.name) for path, _ in pp.io.read_chain(written[0])]
    ['scan.seq', 'scan_scan.seq']
    """
    is_chain = not hasattr(seq, "write")
    chain = list(seq) if is_chain else [seq]
    paths = _chain_paths(_pathlib.Path(file_path), chain)
    for index, (one, target) in enumerate(zip(chain, paths, strict=True)):
        has_next = index + 1 < len(chain)
        clear_link = is_chain and not has_next and "NextSequence" in one.definitions
        written = one
        if remove_duplicates or len(chain) > 1:
            written = one.remove_duplicates()
        elif clear_link:
            written = one._copy()
        if has_next:
            written.set_definition("NextSequence", paths[index + 1].name)
        elif clear_link:
            written._native.erase_definition("NextSequence")
        if binary:
            written.write_binary(str(target), create_signature=create_signature)
        else:
            written.write(
                str(target),
                create_signature=create_signature,
                remove_duplicates=False,
                check_timing=check_timing,
            )
    return [str(target) for target in paths]
