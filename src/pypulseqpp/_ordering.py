"""Temporal ordering of an already selected set of views.

Two kinds of ordering are defined here. :func:`make_loop_order` returns
a permutation of the positions of one loop axis. The echo-train orderings
(``make_*_order``) take centred view coordinates, with the k-space centre at
the origin, assign their rows to shots and echoes, and return indices into
that array, never coordinates. None of them selects views or creates labels.

References
----------
PCLO follows Rydén et al., Magn Reson Med 2026, doi:10.1002/mrm.70482.
Joint shot/echo adaptation for varying train parameters is described by
Buonincontri et al., ISMRM abstract 566-05-007, Fig. 2D. Shuffled echo trains
follow Tamir et al., Magn Reson Med 2017;77:180-195. Complementary echo
assignment follows Levine et al., Magn Reson Med 2017;77:1774-1785.
"""

from __future__ import annotations

import math

__all__ = [
    "make_centric_order",
    "make_complementary_order",
    "make_linear_order",
    "make_loop_order",
    "make_pclo_order",
    "make_radial_adaptive_order",
    "make_radial_order",
    "make_shuffling_order",
    "make_slice_packets",
    "make_view_trains",
]

import numpy as np


def _count(n):
    n = int(n)
    if n < 0:
        raise ValueError("n must be nonnegative")
    return n


def _sequential(n: int) -> np.ndarray:
    return np.arange(_count(n), dtype=np.intp)


def _reverse(n: int) -> np.ndarray:
    return _sequential(n)[::-1].copy()


def _interleaved(n: int) -> np.ndarray:
    values = _sequential(n)
    return np.concatenate((values[::2], values[1::2]))


def _center_out(n: int) -> np.ndarray:
    """Order positions by distance from the centre, the lower index first on a tie."""
    n = _count(n)
    center = (n - 1) / 2.0
    return np.asarray(
        sorted(range(n), key=lambda index: (abs(index - center), index)), dtype=np.intp
    )


def _outside_in(n: int) -> np.ndarray:
    return _center_out(n)[::-1].copy()


def _golden(n: int) -> np.ndarray:
    """Rank of ``k / phi`` (mod 1) among the first ``n`` such values, for each ``k``."""
    positions = (_sequential(n) * (math.sqrt(5) - 1) / 2) % 1.0
    ranks = np.argsort(np.argsort(positions, kind="stable"), kind="stable")
    return ranks.astype(np.intp)


def _random_order(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).permutation(_count(n))


_TRAVERSALS = {
    "sequential": _sequential,
    "reverse": _reverse,
    "interleaved": _interleaved,
    "center_out": _center_out,
    "outside_in": _outside_in,
    "golden": _golden,
}


def make_loop_order(n: int, order: str = "sequential", *, seed: int = 0) -> np.ndarray:
    """Return the order in which a loop visits ``n`` positions.

    The result is a permutation ``p`` of ``range(n)``: the loop visits
    position ``p[0]`` first, ``p[1]`` second, and so on. The positions are
    abstract indices, typically slices, or the entries of a list of selected
    lines or partitions; ``[items[i] for i in p]`` reorders such a list.

    Parameters
    ----------
    n : int
        Number of positions.
    order : {'sequential', 'reverse', 'interleaved', 'center_out', 'outside_in', 'golden', 'random'}, default='sequential'
        Traversal scheme. ``'interleaved'`` visits the even positions and
        then the odd ones, the conventional multi-slice order.
        ``'center_out'`` starts at the middle position and alternates
        outward, the lower position first on a tie; ``'outside_in'`` is its
        reverse. ``'golden'`` visits at step ``k`` the rank of
        ``k / phi`` (mod 1) among the first ``n`` such values, ``phi`` the
        golden ratio: every run of consecutive steps covers the positions
        close to uniformly, so a window of any length binned in time still
        spans the axis (golden-angle spokes or golden-step lines from an
        evenly spaced set). ``'random'`` is a seeded random permutation.
    seed : int, default=0
        Seed for ``order='random'``.

    Returns
    -------
    numpy.ndarray
        Integer permutation of ``range(n)``, in visiting order.

    Raises
    ------
    ValueError
        If ``n`` is negative or ``order`` is unknown.

    See Also
    --------
    make_cartesian_axis_sampling : selection of the views on one axis.
    make_centric_order : assignment of views to echo trains.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> pp.make_loop_order(6, "interleaved").tolist()
    [0, 2, 4, 1, 3, 5]
    >>> pp.make_loop_order(8, "golden").tolist()
    [0, 5, 2, 7, 4, 1, 6, 3]

    The permutation reorders an existing list, here the partitions of a
    stack-of-stars acquisition:

    >>> partitions = [10, 11, 12, 13, 14]
    >>> order = pp.make_loop_order(len(partitions), "center_out")
    >>> order.tolist()
    [2, 1, 3, 0, 4]
    >>> [partitions[i] for i in order]
    [12, 11, 13, 10, 14]
    """
    if order == "random":
        return _random_order(n, seed)
    try:
        return _TRAVERSALS[order](n)
    except KeyError:
        raise ValueError(
            f"unknown order {order!r}; expected one of {', '.join(sorted((*_TRAVERSALS, 'random')))}"
        ) from None


def _centred(coords) -> np.ndarray:
    """Return centred view coordinates as an ``(N, 2)`` float array.

    ``(N,)`` input is a set of ``ky`` offsets with ``kz = 0``. Boolean input is
    refused: its indices would refer to an array the caller never sees.
    """
    raw = np.asarray(coords)
    if raw.dtype == bool:
        raise TypeError(
            "coords must be numeric centred coordinates, not a boolean mask; "
            "convert a mask with np.argwhere(mask) and subtract the k-space centre"
        )
    if raw.size == 0:
        return np.zeros((0, 2))
    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError("coords must be a numeric array")
    arr = raw.astype(float)
    if arr.ndim == 1:
        arr = np.column_stack([arr, np.zeros_like(arr)])
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"coords must have shape (N,) or (N, 2), got {raw.shape}")
    return arr


def _checked_train(train_length, center_echo=None) -> int:
    """Validate the echo-train length and target echo shared by every ordering."""
    if isinstance(train_length, bool) or int(train_length) != train_length:
        raise ValueError(f"train_length must be an integer, got {train_length!r}")
    train_length = int(train_length)
    if train_length < 1:
        raise ValueError(f"train_length must be at least 1, got {train_length}")
    if center_echo is not None and not 0 <= center_echo < train_length:
        raise ValueError(
            f"center_echo must lie in [0, {train_length}), got {center_echo}"
        )
    return train_length


def _polar(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each view's distance from, and polar angle about, the origin."""
    return np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 1], pts[:, 0])


def _finish_trains(
    trains: list[list[int | None]], etl: int, pad: bool
) -> list[list[int | None]]:
    """Pad each train to ``etl`` with ``None`` (``pad``), or drop the gaps."""
    if pad:
        return [train + [None] * (etl - len(train)) for train in trains]
    return [[index for index in train if index is not None] for train in trains]


def _deal_echo_major(
    order: list[int],
    secondary: np.ndarray,
    n_trains: int,
    etl: int,
    radius: np.ndarray,
    *,
    center_echo: int | None,
    adaptive: bool,
) -> list[list[int | None]]:
    """Deal a ranked index list into echo-major echo trains.

    ``order`` is the primary ranking. It is cut into ``etl`` groups of up to
    ``n_trains`` views; group ``g`` becomes one echo, and within a group the
    views are dealt across trains in ``secondary`` order so successive echoes
    of one train stay neighbours. ``center_echo`` places the group containing
    the view nearest the origin at that echo: by rotating the group order for
    a monotone ranking, or by folding it (``adaptive``) so the radius grows
    away from the target echo in both directions. This is the shared
    implementation of the Cartesian echo-train orderings (566-05-007, Fig. 2).
    """
    groups = [order[g * n_trains : (g + 1) * n_trains] for g in range(etl)]
    echo_of_group = list(range(etl))
    if center_echo is not None:
        if adaptive:
            # Innermost group (rank 0) at the target echo, then outward.
            echo_of_group = sorted(range(etl), key=lambda echo: abs(echo - center_echo))
        else:
            centre = int(np.argmin(radius))
            holds_centre = next(
                index for index, group in enumerate(groups) if centre in group
            )
            roll = (holds_centre - center_echo) % etl
            groups = groups[roll:] + groups[:roll]

    trains: list[list[int | None]] = [[None] * etl for _ in range(n_trains)]
    for rank, group in enumerate(groups):
        echo = echo_of_group[rank]
        group = np.asarray(group, dtype=int)
        dealt = group[np.argsort(secondary[group], kind="stable")]
        for train, index in enumerate(dealt.tolist()):
            trains[train][echo] = index
    return trains


def make_linear_order(
    coords,
    train_length: int,
    *,
    center_echo: int | None = None,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views in linear (raster) order.

    The views are ranked in raster order, by ``kz`` and then by ``ky``, and
    the ranking is cut into ``train_length`` consecutive bands of
    ``ceil(N / train_length)`` views. Band ``e`` is acquired at echo ``e``,
    one view per shot, dealt across the shots in ``ky`` order. This is
    scheme A (linear reordering) of Buonincontri et al., Fig. 2.

    Parameters
    ----------
    coords : array_like
        Centred coordinates of the selected views: an ``(N, 2)`` array of
        ``(ky, kz)`` or an ``(N,)`` array of ``ky``, relative to the k-space
        centre, which is the origin. Encoded view indices ``(y, z)`` on an
        ``(n_y, n_z)`` grid convert as ``views - (n_y // 2, n_z // 2)``.
        Boolean masks are not accepted.
    train_length : int
        Echo-train length, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    center_echo : int or None, default=None
        Echo at which the view nearest the origin is acquired, in
        ``[0, train_length)``. ``None`` keeps the bands in raster order; an
        integer rotates the band order so that the band containing that view
        is acquired at ``center_echo``.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view
        acquired at echo ``e`` of shot ``s``. The values are indices, not
        coordinates; every row of ``coords`` appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` does not have shape ``(N,)`` or ``(N, 2)``,
        ``train_length`` is not a positive integer, or ``center_echo`` is
        outside ``[0, train_length)``.

    See Also
    --------
    make_centric_order, make_radial_order, make_radial_adaptive_order,
    make_shuffling_order

    Examples
    --------
    Four centred views, two echoes per shot. Echo 0 acquires the ``kz = -1``
    band and echo 1 the ``kz = 0`` band:

    >>> import pypulseqpp as pp
    >>> views = [(-1, -1), (0, -1), (-1, 0), (0, 0)]
    >>> trains = pp.make_linear_order(views, 2)
    >>> trains
    [[0, 2], [1, 3]]
    >>> [[views[i] for i in train] for train in trains]
    [[(-1, -1), (-1, 0)], [(0, -1), (0, 0)]]
    """
    train_length = _checked_train(train_length, center_echo)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    n_trains = int(np.ceil(n / train_length))
    radius, _ = _polar(pts)
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    trains = _deal_echo_major(
        order,
        pts[:, 0],
        n_trains,
        train_length,
        radius,
        center_echo=center_echo,
        adaptive=False,
    )
    return _finish_trains(trains, train_length, pad)


def make_centric_order(
    coords,
    train_length: int,
    *,
    center_echo: int | None = None,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views in centric order.

    The views are ranked by their distance from the origin (the k-space
    centre), ties broken by polar angle, and the ranking is cut into
    ``train_length`` consecutive bands of ``ceil(N / train_length)`` views.
    Band ``e`` is acquired at echo ``e``, one view per shot, dealt across the
    shots in angle order. The first echo of every shot therefore acquires a
    view near the centre: the conventional centric ordering of segmented
    gradient-echo and MPRAGE acquisitions.

    Parameters
    ----------
    coords : array_like
        Centred coordinates of the selected views: an ``(N, 2)`` array of
        ``(ky, kz)`` or an ``(N,)`` array of ``ky``, relative to the k-space
        centre, which is the origin. Encoded view indices ``(y, z)`` on an
        ``(n_y, n_z)`` grid convert as ``views - (n_y // 2, n_z // 2)``.
        Distances and angles are evaluated in the units supplied. Boolean
        masks are not accepted.
    train_length : int
        Echo-train length, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    center_echo : int or None, default=None
        Echo at which the innermost band is acquired, in
        ``[0, train_length)``. ``None`` acquires it at echo 0; an integer
        rotates the band order, which moves the effective echo time without
        changing the train membership.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view
        acquired at echo ``e`` of shot ``s``. The values are indices, not
        coordinates; every row of ``coords`` appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` does not have shape ``(N,)`` or ``(N, 2)``,
        ``train_length`` is not a positive integer, or ``center_echo`` is
        outside ``[0, train_length)``.

    See Also
    --------
    make_radial_order : centre-out order within angular wedges.
    make_radial_adaptive_order : distance order folded about a target echo.

    Examples
    --------
    Five centred ``ky`` views in shots of two echoes:

    >>> import pypulseqpp as pp
    >>> views = [-2, -1, 0, 1, 2]
    >>> trains = pp.make_centric_order(views, 2)
    >>> trains
    [[2, 4], [3, 0], [1]]
    >>> [[views[i] for i in train] for train in trains]
    [[0, 2], [1, -2], [-1]]

    Echo 0 acquires the three views nearest the centre, one per shot, and
    echo 1 the two outer views. The third shot has no second view.
    """
    train_length = _checked_train(train_length, center_echo)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    n_trains = int(np.ceil(n / train_length))
    radius, angle = _polar(pts)
    order = sorted(range(n), key=lambda index: (radius[index], angle[index]))
    trains = _deal_echo_major(
        order,
        angle,
        n_trains,
        train_length,
        radius,
        center_echo=center_echo,
        adaptive=False,
    )
    return _finish_trains(trains, train_length, pad)


def make_radial_order(
    coords,
    train_length: int,
    *,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views in centre-out radial order.

    This orders Cartesian phase-encoding views, the radial view ordering of
    3D fast spin echo; it does not concern radial (projection) trajectories.
    The views are sorted by polar angle about the origin and cut into
    ``ceil(N / train_length)`` angular wedges of ``train_length`` views; each
    wedge is one shot. Within a wedge the views are acquired in order of
    increasing distance from the origin, so every shot acquires its view
    nearest the centre at echo 0. This is scheme B (radial wedge
    reordering) of Buonincontri et al., Fig. 2.

    Parameters
    ----------
    coords : array_like
        Centred coordinates of the selected views: an ``(N, 2)`` array of
        ``(ky, kz)`` or an ``(N,)`` array of ``ky``, relative to the k-space
        centre, which is the origin. Encoded view indices ``(y, z)`` on an
        ``(n_y, n_z)`` grid convert as ``views - (n_y // 2, n_z // 2)``.
        Distances and angles are evaluated in the units supplied. Boolean
        masks are not accepted.
    train_length : int
        Echo-train length, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view
        acquired at echo ``e`` of shot ``s``. The values are indices, not
        coordinates; every row of ``coords`` appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` does not have shape ``(N,)`` or ``(N, 2)``, or
        ``train_length`` is not a positive integer.

    See Also
    --------
    make_radial_adaptive_order : a target echo other than the first.

    Examples
    --------
    Eight centred views on a 3 x 3 ky-kz grid without its centre, in shots
    of four. Each shot is a half-plane wedge, acquired from the inner to the
    outer views:

    >>> import pypulseqpp as pp
    >>> views = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
    ...          (0, 1), (1, -1), (1, 0), (1, 1)]
    >>> trains = pp.make_radial_order(views, 4)
    >>> trains
    [[3, 6, 0, 5], [4, 1, 7, 2]]
    >>> [[views[i] for i in train] for train in trains]
    [[(0, -1), (1, 0), (-1, -1), (1, -1)], [(0, 1), (-1, 0), (1, 1), (-1, 1)]]
    """
    train_length = _checked_train(train_length)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    radius, angle = _polar(pts)
    n_shots = int(np.ceil(n / train_length))
    # Angular wedges of equal view count keep every echo train the same length.
    by_angle = sorted(range(n), key=lambda i: angle[i])
    shots: list[list[int | None]] = []
    for s in range(n_shots):
        wedge = by_angle[s * train_length : (s + 1) * train_length]
        wedge.sort(key=lambda i: radius[i])
        shots.append(wedge)
    return _finish_trains(shots, train_length, pad)


def make_radial_adaptive_order(
    coords,
    train_length: int,
    *,
    center_echo: int | None = None,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views in radial order about a target echo.

    The views are ranked by their distance from the origin (the k-space
    centre) and cut into ``train_length`` radius bands of
    ``ceil(N / train_length)`` views. The innermost band is acquired at
    ``center_echo`` and successive bands at the echoes increasingly distant
    from it, alternating before and after, so the distance from the centre
    increases monotonically away from the target echo in both directions.
    Within a band the views are dealt across the shots in polar-angle order.
    This is an echo-distance folding rule, with no joint assignment by
    shot-dependent TR or train parameters. ``make_pclo_order`` provides the
    published PCLO permutation for identical trains and arbitrary centres.

    Parameters
    ----------
    coords : array_like
        Centred coordinates of the selected views: an ``(N, 2)`` array of
        ``(ky, kz)`` or an ``(N,)`` array of ``ky``, relative to the k-space
        centre, which is the origin. Encoded view indices ``(y, z)`` on an
        ``(n_y, n_z)`` grid convert as ``views - (n_y // 2, n_z // 2)``.
        Distances and angles are evaluated in the units supplied. Boolean
        masks are not accepted.
    train_length : int
        Echo-train length, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    center_echo : int or None, default=None
        Echo at which the innermost band, and so the view nearest the
        origin, is acquired, in ``[0, train_length)``. ``None`` is echo 0.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view
        acquired at echo ``e`` of shot ``s``. The values are indices, not
        coordinates; every row of ``coords`` appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` does not have shape ``(N,)`` or ``(N, 2)``,
        ``train_length`` is not a positive integer, or ``center_echo`` is
        outside ``[0, train_length)``.

    See Also
    --------
    make_radial_order : centre-out order within angular wedges.
    make_centric_order : distance order rotated rather than folded.

    Examples
    --------
    Nine centred ``ky`` views in three shots of three echoes, with the
    centre view acquired at echo 1:

    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> views = np.arange(-4, 5)
    >>> trains = pp.make_radial_adaptive_order(views, 3, center_echo=1)
    >>> trains
    [[6, 4, 8], [7, 5, 1], [2, 3, 0]]
    >>> views[np.array(trains)]
    array([[ 2,  0,  4],
           [ 3,  1, -3],
           [-2, -1, -4]])

    The distance from the centre is smallest at echo 1 in every shot:

    >>> np.abs(views[np.array(trains)]).argmin(axis=1).tolist()
    [1, 1, 1]
    """
    train_length = _checked_train(train_length, center_echo)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    n_trains = int(np.ceil(n / train_length))
    radius, angle = _polar(pts)
    order = sorted(range(n), key=lambda index: (radius[index], angle[index]))
    trains = _deal_echo_major(
        order,
        angle,
        n_trains,
        train_length,
        radius,
        center_echo=0 if center_echo is None else center_echo,
        adaptive=True,
    )
    return _finish_trains(trains, train_length, pad)


def make_shuffling_order(
    coords,
    train_length: int,
    *,
    seed: int | None = None,
    cluster: bool = True,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views with random echo positions.

    This is the echo ordering used by T2 Shuffling [1]_. With
    ``cluster=True``, train membership is formed from contiguous views in
    raster order (``kz``, then ``ky``); echo positions within each train are
    randomly permuted. With ``cluster=False``, train membership is a random
    partition of the views as well.

    The routine orders views that are already selected; it does not select a
    variable-density support. ``make_cartesian_plane_sampling`` with
    ``sampling='poisson'`` selects such a support.

    Parameters
    ----------
    coords : array_like
        Centred coordinates of the selected views: an ``(N, 2)`` array of
        ``(ky, kz)`` or an ``(N,)`` array of ``ky``, relative to the k-space
        centre, which is the origin. Encoded view indices ``(y, z)`` on an
        ``(n_y, n_z)`` grid convert as ``views - (n_y // 2, n_z // 2)``.
        Boolean masks are not accepted.
    train_length : int
        Echo-train length, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    seed : int or None, default=None
        Seed of the random permutations. Equal seeds give equal orders.
    cluster : bool, default=True
        Form each train from contiguous views in raster order; when
        ``False``, assign views to trains at random.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view
        acquired at echo ``e`` of shot ``s``. The values are indices, not
        coordinates; every row of ``coords`` appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` does not have shape ``(N,)`` or ``(N, 2)``, or
        ``train_length`` is not a positive integer.

    See Also
    --------
    make_linear_order : raster order dealt echo-major, so a train spans
        bands rather than contiguous views.

    References
    ----------
    .. [1] Tamir JI, Uecker M, Chen W, et al. T2 shuffling: sharp,
       multicontrast, volumetric fast spin-echo imaging. *Magnetic Resonance
       in Medicine*. 2017;77(1):180-195. https://doi.org/10.1002/mrm.26102

    Examples
    --------
    Six centred ``ky`` views in two shots of three echoes. Each shot
    contains a contiguous group of views; the echo at which each view is
    acquired is random:

    >>> import pypulseqpp as pp
    >>> views = [-3, -2, -1, 0, 1, 2]
    >>> trains = pp.make_shuffling_order(views, 3, seed=0)
    >>> trains
    [[2, 0, 1], [5, 4, 3]]
    >>> [[views[i] for i in train] for train in trains]
    [[-1, -3, -2], [2, 1, 0]]

    Another seed keeps the train membership and changes the echo positions:

    >>> other = pp.make_shuffling_order(views, 3, seed=1)
    >>> [[views[i] for i in train] for train in other]
    [[-3, -2, -1], [2, 0, 1]]
    """
    train_length = _checked_train(train_length)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    rng = np.random.default_rng(seed)
    n_shots = int(np.ceil(n / train_length))

    # Raster order, kz then ky, so each train is a contiguous group of views;
    # without clustering the membership starts from a random order.
    base_order = (
        sorted(range(n), key=lambda i: (pts[i, 1], pts[i, 0]))
        if cluster
        else rng.permutation(n).tolist()
    )

    shots: list[list[int | None]] = []
    for s in range(n_shots):
        train = base_order[s * train_length : (s + 1) * train_length]
        shots.append(rng.permutation(train).tolist())
    return _finish_trains(shots, train_length, pad)


def make_complementary_order(
    coords,
    train_length: int,
    *,
    seed: int = 0,
    temporal_width: float | None = None,
    pad: bool = False,
) -> list[list[int | None]]:
    """Echo-train ordering of Cartesian views with complementary Poisson-disc echoes.

    Each echo index is a frame of a time-resolved reconstruction. Every view is
    assigned to one echo so that each echo's views form a variable-density
    Poisson-disc pattern of their own, and echoes within ``temporal_width`` of
    each other complement one another: no two views closer than one echo's
    local spacing share an echo or neighbouring echoes. This is the
    complementary Poisson-disc split of Levine et al. [1]_ applied to a
    fixed support: the union of the echoes is ``coords``, so the
    static sampling is unchanged, and the aliasing of each echo and of a
    temporal subspace is pushed away from the point-spread function's main
    lobe, where random echo positions (:func:`make_shuffling_order`) leave it.

    Every echo holds ``ceil(N / train_length)`` views, one per shot, except
    that the last echoes hold one fewer when ``N`` is not a multiple of
    ``train_length``. Within each echo, views are dealt to shots in raster
    order (``kz``, then ``ky``), so a shot spans a band of k-space.

    Parameters
    ----------
    coords : array_like
        Centred integer coordinates of the selected views: an ``(N, 2)`` array
        of ``(ky, kz)`` or an ``(N,)`` array of ``ky``. Encoded view indices
        ``(y, z)`` on an ``(n_y, n_z)`` grid convert as
        ``views - (n_y // 2, n_z // 2)``. Views must not repeat.
    train_length : int
        Echo-train length, at least 1: the number of frames.
    seed : int, default=0
        Seed of the random draw. Equal seeds give equal orders.
    temporal_width : float or None, default=None
        Half-width, in echoes, of the exclusion between neighbouring echoes.
        ``0`` makes every echo a Poisson-disc pattern on its own with no
        coupling between echoes. ``None`` is ``train_length / 8``.
    pad : bool, default=False
        Pad every train to ``train_length`` with ``None``, so that the
        position in a train is the echo index. With ``False`` the ``None``
        entries are removed.

    Returns
    -------
    trains : list of list of int
        ``trains[s][e]`` is the row index into ``coords`` of the view acquired
        at echo ``e`` of shot ``s``; every row appears exactly once. With
        ``pad=True``, ``None`` marks an echo that acquires no view. Empty
        ``coords`` give ``[]``.

    Raises
    ------
    TypeError
        If ``coords`` is a boolean mask or not numeric.
    ValueError
        If ``coords`` is not integral, repeats a view or has the wrong shape,
        ``train_length`` is not a positive integer, or ``temporal_width`` is
        negative.

    See Also
    --------
    make_shuffling_order : random echo positions within raster-contiguous
        trains.
    make_cartesian_plane_sampling : the Poisson-disc support itself
        (``sampling='poisson'``).

    References
    ----------
    .. [1] Levine E, Daniel B, Vasanawala S, Hargreaves B, Saranathan M. 3D
       Cartesian MRI with compressed sensing and variable view sharing using
       complementary Poisson-disc sampling. *Magnetic Resonance in Medicine*.
       2017;77(5):1774-1785. https://doi.org/10.1002/mrm.26254

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> rows, columns = np.mgrid[-16:16, -16:16]
    >>> views = np.column_stack([rows[rows**2 + columns**2 < 144], columns[rows**2 + columns**2 < 144]])
    >>> trains = pp.make_complementary_order(views, 8, seed=0, pad=True)
    >>> len(trains) == -(-len(views) // 8), {len(train) for train in trains}
    (True, {8})
    >>> sorted(i for train in trains for i in train if i is not None) == list(range(len(views)))
    True
    """
    train_length = _checked_train(train_length)
    pts = _centred(coords)
    n = len(pts)
    if n == 0:
        return []
    grid = np.rint(pts)
    if not np.array_equal(grid, pts):
        raise ValueError("coords must be integer view offsets")
    width = train_length / 8 if temporal_width is None else float(temporal_width)
    if not np.isfinite(width) or width < 0:
        raise ValueError(f"temporal_width must be non-negative, got {temporal_width!r}")
    from pypulseqpp._ext import sampling

    n_shots = -(-n // train_length)
    capacity = [n_shots] * train_length
    for echo in range(train_length * n_shots - n):
        capacity[train_length - 1 - echo] -= 1
    ky, kz = grid.astype(np.int64).T
    frames = np.asarray(
        sampling.complementary_frames(ky.tolist(), kz.tolist(), capacity, width, seed)
    )
    trains: list[list[int | None]] = [[None] * train_length for _ in range(n_shots)]
    raster = np.lexsort((ky, kz))
    for echo in range(train_length):
        for shot, index in enumerate(raster[frames[raster] == echo]):
            trains[shot][echo] = int(index)
    return _finish_trains(trains, train_length, pad)


def _pclo_rings(te_echo: int, etl: int) -> np.ndarray:
    """Return the echo each ring of k-space takes, innermost first.

    Pivot centre, linear outer (PCLO; Rydén et al., Magn Reson Med 2026,
    doi:10.1002/mrm.70482, Eq. 3): the TE echo reads the innermost ring, the
    rings around it step through the earlier echoes two at a time down to
    the first and back up through the others, and the outer rings take the
    remaining echoes in order. Neighbouring rings are at most two echoes
    apart, so T2 decay modulates k-space without a jump.

    The same rule holds for a TE echo in the second half of the train: the
    echoes up to the TE echo fill the inner rings, and every later echo
    reads a ring further out than every earlier one, in order. The published
    permutation instead mirrors the order from the end for such a centre,
    which sends the latest echoes to the inner rings and the earliest to the
    edge of k-space. With a train whose signal is flat before the TE echo and
    decays after it, as a Busse schedule is, that weights k-space with a dip
    at mid radius and full signal at the edge, and the image rings along the
    phase encodes; the order here weights it flat, then decaying outwards.

    Parameters
    ----------
    te_echo : int
        The echo read at the centre of k-space, counting from 0.
    etl : int
        Echoes in the train.

    Returns
    -------
    numpy.ndarray
        ``(etl,)`` the echo of each ring, counting from 0.
    """
    centre = te_echo + 1
    pivot = centre + centre % 2
    rings = np.arange(1, etl + 1)
    inner = rings <= pivot // 2
    middle = (rings > pivot // 2) & (rings <= pivot)
    echoes = rings.copy()
    echoes[inner] = centre - 2 * rings[inner] + 2
    echoes[middle] = 2 * rings[middle] - centre - 1
    return echoes - 1


def make_pclo_order(
    coords,
    train_length: int,
    *,
    center_echo: int | None = None,
    pad: bool = False,
) -> list[list[int | None]]:
    """Assign radius-ranked bands to identical echo trains in PCLO order.

    Rydén's pivot-centre, linear-outer permutation places the innermost band
    at an arbitrary centre echo, interleaves the neighbouring inner bands,
    then acquires the outer bands sequentially [1]_. Each band is sorted by
    polar angle across shots. At centre echo 0 this is radius-then-angle
    centric ordering, the basic Busse radial construction [2]_. No parameter
    distance between shots enters this assignment.

    Parameters
    ----------
    coords : array_like
        Centred view coordinates, shape ``(N, 2)`` or ``(N,)``. Indices in
        the result refer to these rows. Distances use the supplied units;
        boolean masks are refused.
    train_length : int
        Number of echoes per shot, at least 1. The number of shots is
        ``ceil(N / train_length)``.
    center_echo : int | None, default=None
        Zero-based echo receiving the innermost radial band. ``None`` is 0.
    pad : bool, default=False
        Retain ``None`` slots so every row has ``train_length`` entries.
        With ``False`` empty slots are removed.

    Returns
    -------
    list of list of int or None
        Row indices into ``coords``, indexed by shot and then echo. Every
        selected view is assigned exactly once; the support is unchanged.

    Raises
    ------
    TypeError
        If coordinates are boolean or not numeric.
    ValueError
        If counts, centre echo or coordinate shape are invalid.

    Notes
    -----
    PCLO changes echo-to-ring assignment, rather than cyclically shifting
    whole bands. It therefore avoids a large index wrap near k-space centre.
    It does not remove relaxation-related PSF broadening. Shot-dependent
    parameter transitions require a joint shot/echo ordering instead.

    A centre echo in the second half of the train keeps the same rule: the
    echoes after it take the outer bands in order. Rydén et al. mirror the
    permutation from the end of the train for such a centre, which puts the
    earliest echoes at the edge of k-space; this function does not.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> pp.make_pclo_order([0, 1, 2, 3, 4, 5], 6, center_echo=2, pad=True)
    [[1, 2, 0, 3, 4, 5]]

    References
    ----------
    .. [1] Rydén H et al. View order with arbitrary center echoes.
       Magn Reson Med. 2026;96:2127-2139. Eq. 3.
       https://doi.org/10.1002/mrm.70482
    .. [2] Busse RF et al. Effects of refocusing flip angle modulation and view
       ordering in 3D fast spin echo. Magn Reson Med. 2008;60:640-649.
       https://doi.org/10.1002/mrm.21680
    """
    train_length = _checked_train(train_length, center_echo)
    centre = 0 if center_echo is None else center_echo
    if isinstance(centre, (bool, np.bool_)) or int(centre) != centre:
        raise ValueError("center_echo must be an integer")
    bands = make_centric_order(coords, train_length, pad=True)
    if not bands:
        return []
    result = [[None] * train_length for _ in bands]
    echo_of_ring = _pclo_rings(int(centre), train_length)
    for row, train in enumerate(bands):
        for ring, view in enumerate(train):
            result[row][echo_of_ring[ring]] = view
    return _finish_trains(result, train_length, pad)


def make_slice_packets(n_slices: int, per_packet: int) -> list[list[int]]:
    """Deal slices round-robin into packets, even slices of each packet first.

    The ``ceil(n_slices / per_packet)`` packets take slices ``p, p + P,
    p + 2P, ...`` for packet ``p`` of ``P``, so the slices of one packet sit
    ``P`` apart, and each packet plays the first, third, fifth ... of its
    slices before the second, fourth ... (interleaved). Packet sizes differ
    by one at most.

    Parameters
    ----------
    n_slices : int
        Slices of the prescription, indexed ``0 .. n_slices - 1`` in position
        order.
    per_packet : int
        Most slices one packet holds: the shots one TR fits.

    Returns
    -------
    list of list of int
        The slices of each packet, in excitation order.

    Raises
    ------
    ValueError
        If ``per_packet`` is less than 1.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> pp.make_slice_packets(7, 4)
    [[0, 4, 2, 6], [1, 5, 3]]
    >>> pp.make_slice_packets(5, 5)
    [[0, 2, 4, 1, 3]]
    """
    if per_packet < 1:
        raise ValueError(f"per_packet must be at least 1, got {per_packet}")
    n_packets = math.ceil(_count(n_slices) / per_packet)
    packets = []
    for start in range(n_packets):
        dealt = list(range(start, n_slices, n_packets))
        packets.append(dealt[::2] + dealt[1::2])
    return packets


#: The echo-train orderings :func:`make_view_trains` deals views with.
_VIEW_ORDERINGS = ("radial", "centric", "pclo", "complementary")


def make_view_trains(
    views,
    shape: tuple[int, int],
    train_length: int,
    ordering: str = "radial",
    *,
    center_echo: int | None = None,
    seed: int = 0,
    pad: bool = False,
) -> list[list]:
    """Deal Cartesian views ``(y, z)`` into echo or inversion trains.

    The views are grid indices on a ``shape`` grid whose k-space centre is
    ``(n_y // 2, n_z // 2)``. ``ordering`` names the echo-train ordering
    applied: :func:`make_radial_order`, :func:`make_centric_order` and
    :func:`make_pclo_order` on the views centred and scaled by ``shape``
    (cycles of the FOV), and :func:`make_complementary_order` on the centred
    integer views. The trains hold the views themselves, not indices.

    Parameters
    ----------
    views : sequence of (int, int)
        Sampled views ``(y, z)``, as :func:`make_cartesian_plane_sampling`
        returns them.
    shape : tuple of int
        Grid ``(n_y, n_z)``.
    train_length : int
        Views per train.
    ordering : {'radial', 'centric', 'pclo', 'complementary'}, default='radial'
        Echo-train ordering.
    center_echo : int or None, default=None
        Echo that acquires the k-space centre, for ``'centric'`` and
        ``'pclo'``.
    seed : int, default=0
        Seed of ``'complementary'``.
    pad : bool, default=False
        Fill every train to ``train_length`` with ``None``, the ordering's own
        padding.

    Returns
    -------
    list of list
        The views ``(y, z)`` of each train, in echo order; ``None`` at a
        padded echo. An empty ``views`` gives no train.

    Raises
    ------
    ValueError
        If ``ordering`` is unknown.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> views = [(y, z) for y in range(4) for z in range(4)]
    >>> trains = pp.make_view_trains(views, (4, 4), 4, "radial")
    >>> len(trains), [len(t) for t in trains]
    (4, [4, 4, 4, 4])
    >>> [t[0] for t in trains]
    [(1, 1), (2, 1), (2, 2), (1, 2)]
    """
    if ordering not in _VIEW_ORDERINGS:
        raise ValueError(
            f"unknown ordering {ordering!r}; expected one of {', '.join(_VIEW_ORDERINGS)}"
        )
    views = list(views)
    if not views:
        return []
    n_y, n_z = shape
    offsets = np.asarray(views) - [n_y // 2, n_z // 2]
    if ordering == "complementary":
        order = make_complementary_order(offsets, train_length, seed=seed, pad=pad)
    else:
        coords = offsets / np.asarray([n_y, n_z], dtype=float)
        if ordering == "radial":
            order = make_radial_order(coords, train_length, pad=pad)
        elif ordering == "centric":
            order = make_centric_order(
                coords, train_length, center_echo=center_echo, pad=pad
            )
        else:
            order = make_pclo_order(
                coords, train_length, center_echo=center_echo, pad=pad
            )
    trains = []
    for train in order:
        dealt = []
        for index in train:
            if index is None:
                dealt.append(None)
            else:
                dealt.append(views[index])
        trains.append(dealt)
    return trains
