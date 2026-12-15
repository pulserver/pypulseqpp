"""Sequence figures, from the SeqEyes view and the publication diagram to the profiles.

Each figure is a function of the object it draws. :func:`plot` and
:func:`paper_plot` call the :class:`~pypulseqpp.Sequence` methods of the same
name, which are retained for scripts written against upstream PyPulseq.
"""

from __future__ import annotations

from ._kspace import plot_kspace
from ._rf import plot_rf

__all__ = [
    "paper_plot",
    "plot",
    "plot_kspace",
    "plot_rf",
]


def plot(seq, *args, **kwargs):
    """Open ``seq`` in the SeqEyes viewer.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The sequence to draw.
    *args, **kwargs
        Passed to :meth:`pypulseqpp.Sequence.plot`, which documents them.

    Returns
    -------
    Viewer
        Handle to the viewer window.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> rf, gz, _ = pp.make_sinc_pulse(flip_angle=np.pi / 6, duration=1e-3, slice_thickness=5e-3,
    ...                                apodization=0.5, time_bw_product=4, system=system, return_gz=True)
    >>> seq.add_block(rf, gz)
    1
    >>> seq.add_block(pp.make_adc(64, duration=2e-3, system=system),
    ...               pp.make_trapezoid("x", area=64 / 0.2, duration=2e-3, system=system))
    2
    >>> viewer = pp.plot.plot(seq)  # doctest: +SKIP
    """
    return seq.plot(*args, **kwargs)


def paper_plot(seq, *args, **kwargs):
    """Draw a publication diagram of ``seq``.

    Parameters
    ----------
    seq : pypulseqpp.Sequence
        The sequence to draw.
    *args, **kwargs
        Passed to :meth:`pypulseqpp.Sequence.paper_plot`, which documents them.

    Returns
    -------
    types.SimpleNamespace
        ``diagram``, the :class:`mrsd.Diagram`; ``tr``, the 1-based repetition
        drawn solid; and ``underlays``, the 1-based repetitions drawn
        underneath. ``tr`` is ``None`` and ``underlays`` empty when
        ``time_range`` is given.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
    >>> seq = pp.Sequence(system)
    >>> rf, gz, _ = pp.make_sinc_pulse(flip_angle=np.pi / 6, duration=1e-3, slice_thickness=5e-3,
    ...                                apodization=0.5, time_bw_product=4, system=system, return_gz=True)
    >>> seq.add_block(rf, gz)
    1
    >>> seq.add_block(pp.make_adc(64, duration=2e-3, system=system),
    ...               pp.make_trapezoid("x", area=64 / 0.2, duration=2e-3, system=system))
    2
    >>> drawing = pp.plot.paper_plot(seq)
    >>> drawing.tr
    1
    """
    return seq.paper_plot(*args, **kwargs)
