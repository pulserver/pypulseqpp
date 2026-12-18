"""Diffusion tables: reading one from a file, and recording it in a sequence."""

from __future__ import annotations

__all__ = [
    "get_diffusion_table",
    "read_diffusion_table",
    "record_diffusion_table",
    "set_diffusion_table",
    "uniform_directions",
]

import os
from pathlib import Path

import numpy as np

#: Definitions a sequence records its diffusion table under.
TABLE, B_VALUE, DIRECTIONS = "DiffusionTable", "DiffusionBValue", "DiffusionDirections"
#: Definitions a sequence records its diffusion table in, value by value.
B_VALUES, VECTORS = "DiffusionBValues", "DiffusionVectors"
#: Steps of the electrostatic repulsion that spreads directions.
_REPULSION_STEPS = 500


def _rows(path: Path) -> list[list[float]]:
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if fields:
            rows.append([float(field) for field in fields])
    return rows


def _blocks(rows: list[list[float]], path: Path) -> dict[int, np.ndarray]:
    blocks: dict[int, np.ndarray] = {}
    start = 0
    while start < len(rows):
        if len(rows[start]) != 1:
            raise ValueError(f"{path}: expected a count line, got {rows[start]}")
        count = int(rows[start][0])
        block = rows[start + 1 : start + 1 + count]
        if len(block) != count or any(len(row) != 3 for row in block):
            raise ValueError(
                f"{path}: the block of {count} is not {count} rows of x y z"
            )
        blocks.setdefault(count, np.asarray(block, dtype=float).reshape(count, 3))
        start += 1 + count
    return blocks


def _fsl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stem = path.with_suffix("")
    bvals = next(
        (
            candidate
            for suffix in (".bval", ".bvals")
            if (candidate := stem.with_suffix(suffix)).is_file()
        ),
        None,
    )
    if bvals is None:
        raise ValueError(f"{path}: no .bval beside it")
    b = np.loadtxt(bvals, dtype=float, ndmin=1).ravel()
    vectors = np.loadtxt(path, dtype=float, ndmin=2)
    if vectors.shape[0] != 3 and vectors.shape[1] == 3:
        vectors = vectors.T
    if vectors.shape != (3, b.size):
        raise ValueError(f"{path}: {vectors.shape} vectors for {b.size} b-values")
    return b, vectors.T


def read_diffusion_table(
    path: str | os.PathLike[str],
    b_value: float | None = None,
    directions: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Read a diffusion table: one b-value and one direction per volume.

    The input format is detected from the file or path:

    - ``x y z b`` per row (MRtrix's layout), b in s/mm².
    - An FSL pair, specified by the ``.bvec`` path with the corresponding
      ``.bval`` file in the same directory.
    - A block direction table: one or more blocks with a header specifying
      the row count N, followed by N direction vectors ``x y z``.
      ``directions`` selects the block by row count. The b-value of a vector
      is ``b_value * (x² + y² + z²)``; vectors with smaller norms define lower
      b-value shells and a zero vector defines a b = 0 volume.

    ``#`` starts a comment, and values are separated by any whitespace.

    Parameters
    ----------
    path
        The table file.
    b_value : float, default=None
        b-value (s/mm²) associated with a unit direction vector. Required for
        block direction tables and ignored for other formats.
    directions : int, default=None
        Count of the block to read from a block direction table; may be
        omitted when the file holds one block.

    Returns
    -------
    b : numpy.ndarray
        ``(volumes,)``, s/mm².
    g : numpy.ndarray
        ``(volumes, 3)``, unit directions along the sequence's gradient channels x, y
        and z, and zero where ``b`` is zero.

    Raises
    ------
    ValueError
        If the file matches none of the layouts, a block direction table is
        read without ``b_value``, or no block has ``directions`` rows.

    Notes
    -----
    Gradient directions are represented in the logical encoding frame,
    before prescription rotation to the physical scanner axes.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import pypulseqpp as pp
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "table.txt"
    >>> _ = path.write_text("0 0 0 0\n1 0 0 1000\n0 1 0 1000\n")
    >>> b, g = pp.io.read_diffusion_table(path)
    >>> b.tolist()
    [0.0, 1000.0, 1000.0]
    """
    path = Path(path)
    if path.suffix in (".bvec", ".bvecs"):
        b, vectors = _fsl(path)
    else:
        rows = _rows(path)
        if rows and all(len(row) == 4 for row in rows):
            table = np.asarray(rows, dtype=float)
            b, vectors = table[:, 3], table[:, :3]
        else:
            if b_value is None:
                raise ValueError(f"{path}: a block direction table needs b_value")
            blocks = _blocks(rows, path)
            if directions is None and len(blocks) == 1:
                directions = next(iter(blocks))
            if directions not in blocks:
                raise ValueError(
                    f"{path}: no block of {directions} directions; it has {sorted(blocks)}"
                )
            vectors = blocks[directions]
            b = b_value * np.sum(vectors**2, axis=1)

    norm = np.linalg.norm(vectors, axis=1)
    weighted = (b > 0) & (norm > 0)
    g = np.zeros_like(vectors)
    g[weighted] = vectors[weighted] / norm[weighted, None]
    return b, g


def uniform_directions(count: int) -> np.ndarray:
    """Return unit directions spread uniformly over the sphere for diffusion encoding.

    Each direction and its opposite repel every other pair as point charges
    (Jones et al., Magn Reson Med 42:515, 1999), starting from a Fibonacci
    lattice on the upper half sphere, so the same count always gives the
    same directions.

    Parameters
    ----------
    count : int
        Number of directions, at least 1.

    Returns
    -------
    numpy.ndarray
        ``(count, 3)`` unit vectors, each with z >= 0.

    Raises
    ------
    ValueError
        If ``count`` is below 1.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> directions = pp.io.uniform_directions(6)
    >>> directions.shape
    (6, 3)
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    index = np.arange(count) + 0.5
    z = 1.0 - index / count
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * index
    radius = np.sqrt(1.0 - z**2)
    points = np.stack([radius * np.cos(azimuth), radius * np.sin(azimuth), z], 1)
    step = 0.1 / count
    for _ in range(_REPULSION_STEPS):
        charges = np.concatenate([points, -points])
        force = np.zeros_like(points)
        for charge in charges:
            apart = points - charge
            distance = np.linalg.norm(apart, axis=1, keepdims=True)
            near = distance[:, 0] > 1e-9
            force[near] += apart[near] / distance[near] ** 3
        force -= np.sum(force * points, axis=1, keepdims=True) * points
        points = points + step * force
        points /= np.linalg.norm(points, axis=1, keepdims=True)
    return np.where(points[:, 2:] < 0, -points, points)


def record_diffusion_table(seq, b: np.ndarray, g: np.ndarray) -> None:
    """Store diffusion table values directly in the sequence definitions.

    ``DiffusionBValues`` stores the b-values and ``DiffusionVectors`` the
    directions (x, y and z in volume order). This allows
    :func:`get_diffusion_table` to recover the table without an external file.

    Parameters
    ----------
    seq : Sequence
        Sequence acquiring the volumes specified by the table.
    b : numpy.ndarray
        ``(volumes,)``, s/mm².
    g : numpy.ndarray
        ``(volumes, 3)``, unit directions in the logical frame, zero where
        ``b`` is zero.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> seq = pp.Sequence(pp.Opts())
    >>> pp.io.record_diffusion_table(seq, np.array([0.0, 1000.0]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    >>> pp.io.get_diffusion_table(seq)[0].tolist()
    [0.0, 1000.0]
    """
    seq.set_definition(B_VALUES, [float(value) for value in np.ravel(b)])
    seq.set_definition(VECTORS, [round(float(value), 6) for value in np.ravel(g)])


def set_diffusion_table(
    seq,
    path: str | os.PathLike[str],
    b_value: float | None = None,
    directions: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Read a diffusion table and store its external reference in the sequence definitions.

    Only the reference is stored, not the table values. ``DiffusionTable``
    records the file path, and ``DiffusionBValue`` and ``DiffusionDirections``
    record the supplied arguments. :func:`get_diffusion_table` subsequently
    reads the referenced file.

    Parameters
    ----------
    seq : Sequence
        Sequence acquiring the volumes specified by the table.
    path, b_value, directions
        As for :func:`read_diffusion_table`.

    Returns
    -------
    b, g : numpy.ndarray
        The table, as :func:`read_diffusion_table` returns it.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import pypulseqpp as pp
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "table.txt"
    >>> _ = path.write_text("0 0 0 0\n1 0 0 1000\n")
    >>> seq = pp.Sequence(pp.Opts())
    >>> b, g = pp.io.set_diffusion_table(seq, path)
    >>> pp.io.get_diffusion_table(seq)[0].tolist()
    [0.0, 1000.0]
    """
    b, g = read_diffusion_table(path, b_value, directions)
    seq.set_definition(TABLE, os.fspath(Path(path).resolve()))
    if b_value is not None:
        seq.set_definition(B_VALUE, float(b_value))
    if directions is not None:
        seq.set_definition(DIRECTIONS, int(directions))
    return b, g


def get_diffusion_table(seq) -> tuple[np.ndarray, np.ndarray] | None:
    """Retrieve the diffusion table specified by the sequence definitions.

    Read directly stored values if :func:`record_diffusion_table` was used,
    or the referenced file if defined by :func:`set_diffusion_table`.

    Parameters
    ----------
    seq : Sequence
        The sequence whose definitions are read.

    Returns
    -------
    (b, g) or None
        As :func:`read_diffusion_table` returns them; None when the sequence
        records no table.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> pp.io.get_diffusion_table(pp.Sequence(pp.Opts())) is None
    True
    """
    values = seq.get_definition(B_VALUES)
    if values not in ("", None):
        b = np.atleast_1d(np.asarray(values, dtype=float))
        g = np.asarray(seq.get_definition(VECTORS), dtype=float).reshape(-1, 3)
        return b, g
    path = seq.get_definition(TABLE)
    if path in ("", None):
        return None
    if isinstance(path, list):
        path = " ".join(str(part) for part in path)

    def stated(name: str) -> float | None:
        value = seq.get_definition(name)
        if value in ("", None):
            return None
        return float(value[0] if isinstance(value, list) else value)

    b_value, directions = stated(B_VALUE), stated(DIRECTIONS)
    return read_diffusion_table(
        str(path), b_value, None if directions is None else int(directions)
    )
