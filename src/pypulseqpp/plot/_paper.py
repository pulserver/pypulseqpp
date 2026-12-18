"""Publication-style diagram of one repetition, drawn with mrsd."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np

from .. import _ext as _cxx
from .._waveforms import waveforms_and_times
from . import _seqeyes as _plot
from . import _style

#: Diagram rows, top to bottom.
_ROWS = ("RF", "Gz", "Gy", "Gx", "ADC")

#: Fraction of a row's half-height the largest value on it reaches.
_FILL = 0.9

_RF_PARTS = {"abs": np.abs, "real": np.real, "imag": np.imag}


def _representative(seq, size, start, repeats, span):
    """Return the 0-based repetition a diagram should draw solid.

    The repetition that acquires the most, and among those the one whose
    gradients travel furthest on the axes that differ between repetitions.
    Ranking on the largest excursion alone would compare every repetition on
    the readout gradient, which they share, and settle every tie on the first.
    """
    adc = np.asarray(seq._native.block_events())[:, 4] != 0
    acquisitions = adc[start - 1 : start - 1 + repeats * size].reshape(repeats, size)
    encoding = (span - span.min(axis=0)).sum(axis=1)
    return np.lexsort((encoding, acquisitions.sum(axis=1)))[-1]


def select_trs(seq, tr=None, max_underlays=16):
    """Select the main and underlaid repetitions for a publication diagram.

    A sequence declares its logical plotting unit with the ``PlotTRsize`` and
    optional ``PlotTRstart`` definitions. Otherwise the sequence's structural
    repetition is used. These definitions affect only the publication diagram;
    analyses such as SAR retain their structural repetition semantics.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The sequence to read.
    tr : int, default=None
        1-based index of the main repetition; selected automatically if None.
    max_underlays : int, default=16
        Maximum number of regularly spaced underlaid repetitions.

    Returns
    -------
    size : int
        Blocks per repetition; the whole sequence when it does not repeat.
    start : int
        1-based block where the first repetition starts.
    main : int or None
        1-based index of the main repetition: ``tr`` if provided; otherwise selected by
        acquisition count and encoding extent, as ranked by :func:`_representative`.
    underlays : list of int
        1-based repetitions drawn underneath: every k-th, with k chosen so
        there are at most ``max_underlays`` of them, together with the
        repetitions in which each axis reaches its most negative and most
        positive value.

    Raises
    ------
    ValueError
        If a ``PlotTRsize`` or ``PlotTRstart`` definition puts the range
        outside the sequence, or ``tr`` names a repetition it does not have.
    """
    declared = seq.get_definition("PlotTRsize")
    if declared != "":
        size = int(declared[0] if isinstance(declared, list) else declared)
        declared_start = seq.get_definition("PlotTRstart")
        start = (
            int(
                declared_start[0]
                if isinstance(declared_start, list)
                else declared_start
            )
            if declared_start != ""
            else 1
        )
        if not 1 <= size <= seq.num_blocks - start + 1:
            raise ValueError(
                f"plot range ({start}, {size}) is not within the sequence's "
                f"{seq.num_blocks} blocks"
            )
    else:
        size, start = seq.repetition()
        if size >= seq.num_blocks:
            # A preparation before the loop, or a rewind after it, keeps the scan
            # from repeating as a whole; the diagram draws what repeats inside it.
            size, start = seq._native.repeating_part()
            start += 1
    repeats = (seq.num_blocks - start + 1) // size if size else 0
    if repeats == 0:
        return 0, 0, None, []

    played = np.asarray(_cxx.block_extremes(seq._native))
    per_tr = played[start - 1 : start - 1 + repeats * size].reshape(repeats, size, 3, 2)
    low = per_tr[..., 0].min(axis=1)
    high = per_tr[..., 1].max(axis=1)

    if tr is None:
        main = int(_representative(seq, size, start, repeats, high - low))
    elif 1 <= int(tr) <= repeats:
        main = int(tr) - 1
    else:
        raise ValueError(
            f"tr {tr} is not within the {repeats} repetitions of the sequence"
        )

    chosen = set()
    if max_underlays > 0:
        chosen.update(range(0, repeats, math.ceil(repeats / max_underlays)))
        chosen.update(int(index) for index in np.argmin(low, axis=0))
        chosen.update(int(index) for index in np.argmax(high, axis=0))
    chosen.discard(main)
    return size, start, main + 1, sorted(index + 1 for index in chosen)


def _played(seq, first, last, rf_plot):
    """Return one range's rows, ADC windows and duration, timed from the range start."""
    found = waveforms_and_times(
        seq, append_RF=True, block_range=(first, last), compat=False
    )
    waves = found.waveforms
    rows = {"Gx": waves.gx, "Gy": waves.gy, "Gz": waves.gz, "RF": np.zeros((2, 0))}
    if waves.rf is not None and waves.rf.shape[1]:
        rows["RF"] = np.vstack((waves.rf[0].real, _RF_PARTS[rf_plot](waves.rf[1])))

    windows = []
    edges = np.concatenate(([0], np.cumsum(found.adc.num_samples)))
    for begin, end in itertools.pairwise(edges):
        samples = found.adc.t[begin:end]
        if samples.size == 0:
            continue
        dwell = samples[1] - samples[0] if samples.size > 1 else 0.0
        windows.append((samples[0] - dwell / 2, samples[-1] - samples[0] + dwell))

    durations = np.asarray(seq._native.block_durations())
    return rows, windows, float(durations[first - 1 : last].sum())


def _pieces(wave, scale, lift=0.0):
    """Split a (2, n) channel into polylines where it rests at zero, scaled onto a row."""
    if wave.shape[1] < 2 or scale <= 0.0:
        return []
    resting = (wave[1][:-1] == 0.0) & (wave[1][1:] == 0.0)
    points = np.column_stack((wave[0], wave[1] / scale * _FILL + lift))
    return [
        piece
        for piece in np.split(points, np.flatnonzero(resting) + 1)
        if len(piece) > 1
    ]


def _largest(drawn, name):
    """Return the peak magnitude one channel reaches over every range drawn."""
    values = [
        np.abs(rows[name][1]).max() for rows, _, _ in drawn if rows[name].shape[1]
    ]
    return max(values, default=0.0)


def paper_plot(
    seq,
    time_range=(0, np.inf),
    line_width=1.2,
    axes_color=None,
    rf_color=None,
    gx_color=None,
    gy_color=None,
    gz_color=None,
    rf_plot="abs",
    *,
    tr=None,
    max_underlays=16,
    underlay_color=None,
    ax=None,
):
    """Draw the publication diagram of one repetition.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The sequence to draw.
    time_range, line_width, axes_color, rf_color, gx_color, gy_color, \
gz_color, rf_plot, tr, max_underlays, underlay_color, ax
        As :meth:`pypulseqpp.Sequence.paper_plot` documents them; this is the
        function that method calls.

    Returns
    -------
    types.SimpleNamespace
        ``diagram``, the :class:`mrsd.Diagram`; ``tr``, the 1-based repetition
        drawn solid; and ``underlays``, the 1-based repetitions drawn
        underneath. ``tr`` is ``None`` and ``underlays`` empty when
        ``time_range`` is given or the sequence has no repetition.

    Raises
    ------
    ValueError
        If ``rf_plot`` is not ``'abs'``, ``'real'`` or ``'imag'``, or a
        declared plotting range falls outside the sequence.
    """
    if rf_plot not in _RF_PARTS:
        raise ValueError(f"rf_plot is 'abs', 'real' or 'imag', not {rf_plot!r}")
    axes_color = _style.FAINT if axes_color is None else axes_color
    rf_color = _style.INK if rf_color is None else rf_color
    gx_color = _style.INK if gx_color is None else gx_color
    gy_color = _style.INK if gy_color is None else gy_color
    gz_color = _style.INK if gz_color is None else gz_color
    underlay_color = _style.MUTED if underlay_color is None else underlay_color

    import matplotlib.pyplot as plt
    import mrsd
    from matplotlib.collections import LineCollection
    from matplotlib.path import Path
    from mrsd.event import Event

    class Trace(Event):
        """One waveform as an mrsd event, drawn as a path on its own row."""

        def __init__(self, pieces, **kwargs):
            self._pieces = pieces
            begin = min(piece[0, 0] for piece in pieces)
            end = max(piece[-1, 0] for piece in pieces)
            super().__init__(end - begin, 1.0, begin=begin, **kwargs)

        def get_path(self):
            return Path.make_compound_path(*(Path(piece) for piece in self._pieces))

    main = None
    underlays = []
    if tuple(time_range) != (0, np.inf):
        ranges = [_plot.blocks_for(seq, time_range=time_range)]
    else:
        size, start, main, underlays = select_trs(seq, tr, max_underlays)
        if main is None:
            ranges = [_plot.blocks_for(seq)]
        else:
            ranges = [
                (start + (index - 1) * size, start + index * size - 1)
                for index in (main, *underlays)
            ]
    drawn = [_played(seq, first, last, rf_plot) for first, last in ranges]

    scales = {name: _largest(drawn, name) for name in ("RF", "Gx", "Gy", "Gz")}
    colors = {"RF": rf_color, "Gx": gx_color, "Gy": gy_color, "Gz": gz_color}

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    diagram = mrsd.Diagram(ax, _ROWS)
    # mrsd fixes the colour of the channel baselines, of the TR arrow and of
    # its end markers when the diagram is constructed. Setting it here reaches
    # all three; the baselines exist already, the rest are drawn below.
    diagram._background_line_style["color"] = axes_color
    for baseline in ax.lines:
        baseline.set_color(axes_color)

    rows, windows, duration = drawn[0]
    for name in ("RF", "Gz", "Gy", "Gx"):
        pieces = _pieces(rows[name], scales[name])
        if pieces:
            diagram.add(
                name, Trace(pieces, edgecolor=colors[name], linewidth=line_width)
            )
        lines = [
            piece
            for other, _, _ in drawn[1:]
            for piece in _pieces(other[name], scales[name], diagram.y(name))
        ]
        if lines:
            ax.add_collection(
                LineCollection(
                    lines,
                    colors=underlay_color,
                    linewidths=0.6 * line_width,
                    zorder=0.5,
                )
            )
    for begin, length in windows:
        diagram.adc(
            "ADC", length, begin=begin, edgecolor=rf_color, linewidth=line_width
        )
    if main is not None:
        diagram.interval(0.0, duration, -1.6, "TR", color=rf_color)
        # mrsd sets the interval label on an opaque white box. The diagram
        # carries no canvas of its own, so the label carries no fill either.
        for label in ax.texts:
            label.set_bbox(None)

    ax.autoscale_view()
    ax.set_xlim(-0.02 * duration, 1.02 * duration)
    return SimpleNamespace(diagram=diagram, tr=main, underlays=underlays)
