"""A sequence's block table and libraries as arrays: the tables its Pulseq file holds."""

from __future__ import annotations

__all__ = ["SequenceLibraries", "Shape", "libraries"]

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import _ext as _cxx
from ._offsets import _hz_per_ppm

#: What :attr:`SequenceLibraries.layout` holds.
_LAYOUT = 1

#: The tables the native export hands back as arrays, and those it hands back
#: as lists of names.
_ARRAYS = (
    "rf",
    "trapezoid_ids",
    "trapezoids",
    "arbitrary_gradient_ids",
    "arbitrary_gradients",
    "adc",
    "extensions",
    "triggers",
    "rotations",
    "label_set_values",
    "label_inc_values",
    "soft_delays",
)
_NAMES = ("rf_use", "label_set_labels", "label_inc_labels", "soft_delay_hints")


@dataclass(frozen=True, eq=False)
class Shape:
    """One shape library row in Pulseq representation.

    The fields follow the PyPulseq namespace convention accepted by
    ``decompress_shape``.

    Attributes
    ----------
    num_samples : int
        Number of uncompressed shape samples.
    data : NDArray[np.float64]
        Stored values: derivative run-length encoded when shorter than ``num_samples``,
        else raw.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> rf = pp.make_block_pulse(np.pi / 6, duration=1e-3, system=system)
    >>> _ = seq.add_block(rf)
    >>> _ = seq.add_block(rf)
    >>> shape = seq.libraries().shapes[0]
    >>> shape.num_samples >= len(shape.data)
    True
    """

    num_samples: int
    data: NDArray[np.float64]

    def decompressed(self) -> NDArray[np.float64]:
        """Return the ``num_samples`` uncompressed shape samples."""
        return np.asarray(_cxx.decompress_shape(self.data, self.num_samples))


@dataclass(frozen=True, eq=False)
class SequenceLibraries:
    """Read-only snapshot of a sequence's block table and Pulseq libraries.

    Each table corresponds to a Pulseq file section, with the same column
    order but no explicit ID column. Time values are in seconds; other
    columns use the Pulseq file units. IDs are 1-based integers with 0
    indicating absence. Row ``i`` corresponds to ID ``i + 1`` except for
    the two gradient libraries, which share a numbering scheme and have
    separate arrays of row IDs.

    Attributes
    ----------
    layout : int
        Table layout version (1 for the layout described here).
    block_durations : NDArray[np.float64]
        ``(N,)``: each block's duration.
    blocks : NDArray[np.int32]
        ``(N, 6)``: each block's RF, gx, gy, gz, ADC and extension ids.
    rf : NDArray[np.float64]
        ``(R, 10)`` RF library; columns in Notes.
    rf_use : tuple[str, ...]
        Per RF id, the event's use: ``'excitation'``, ``'refocusing'``, ``'inversion'``,
        ``'saturation'``, ``'preparation'``, ``'other'`` or ``'undefined'``.
    trapezoid_ids : NDArray[np.int32]
        ``(T,)``: gradient ID of each row in :attr:`trapezoids`.
    trapezoids : NDArray[np.float64]
        ``(T, 5)``: amplitude in Hz/m; rise, flat and fall times; delay.
    arbitrary_gradient_ids : NDArray[np.int32]
        ``(A,)``: gradient ID of each row in :attr:`arbitrary_gradients`.
    arbitrary_gradients : NDArray[np.float64]
        ``(A, 6)`` arbitrary-gradient library; columns in Notes.
    adc : NDArray[np.float64]
        ``(D, 8)`` ADC library; columns in Notes.
    shapes : tuple[Shape, ...]
        By shape id.
    extensions : NDArray[np.int32]
        ``(E, 3)``: extension type ID, row ID in the corresponding extension
        library and next link ID (0 for the end of the chain).
    extension_types : dict[str, int]
        Mapping from extension names to their type IDs.
    triggers : NDArray[np.float64]
        ``(G, 4)``: control code, 1 for an output and 2 for an input; channel
        code; delay; duration.
    rotations : NDArray[np.float64]
        ``(Q, 4)``: a unit quaternion, scalar first.
    label_set_values, label_inc_values : NDArray[np.int32]
        ``(L,)``: assigned label values or label increments, respectively.
    label_set_labels, label_inc_labels : tuple[str, ...]
        Label names for the corresponding event rows.
    rf_shims : tuple[NDArray[np.float64], ...]
        Per row, one magnitude and one phase in rad for each transmit channel,
        alternating.
    soft_delays : NDArray[np.float64]
        ``(S, 3)``: the delay's number, offset and factor.
    soft_delay_hints : tuple[str, ...]
        The hint each soft-delay row names.

    Notes
    -----
    A change to the number, order or units of table columns increments
    ``layout``.

    Shape libraries store RF magnitude normalised to peak amplitude, RF
    phase in cycles, gradient waveforms normalised to event amplitude, time
    in raster units, and ADC phase modulation in radians.

    ``rf``: ``rf`` columns: amplitude (Hz); magnitude, phase and time shape ids (0 for a
    time shape on the RF raster); centre; delay; frequency ppm offset (ppm); phase ppm
    offset (rad/MHz); frequency offset (Hz); phase offset (rad).

    ``arbitrary_gradients``: ``arbitrary_gradients`` columns: amplitude, first and last
    values (Hz/m); waveform shape id; time shape id (0 for samples at raster centres, -1
    for samples every half raster); delay.

    ``adc``: ``adc`` columns: sample count; dwell; delay; frequency ppm offset (ppm);
    phase ppm offset (rad/MHz); frequency offset (Hz); phase offset (rad);
    phase-modulation shape id (0 for none).


    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> rf = pp.make_block_pulse(np.pi / 6, duration=1e-3, system=system)
    >>> _ = seq.add_block(rf)
    >>> _ = seq.add_block(rf)
    >>> libraries = seq.libraries()
    >>> libraries.blocks.shape
    (2, 6)
    """

    layout: int
    block_durations: NDArray[np.float64]
    blocks: NDArray[np.int32]
    rf: NDArray[np.float64]
    rf_use: tuple[str, ...]
    trapezoid_ids: NDArray[np.int32]
    trapezoids: NDArray[np.float64]
    arbitrary_gradient_ids: NDArray[np.int32]
    arbitrary_gradients: NDArray[np.float64]
    adc: NDArray[np.float64]
    shapes: tuple[Shape, ...]
    extensions: NDArray[np.int32]
    extension_types: dict[str, int]
    triggers: NDArray[np.float64]
    rotations: NDArray[np.float64]
    label_set_values: NDArray[np.int32]
    label_set_labels: tuple[str, ...]
    label_inc_values: NDArray[np.int32]
    label_inc_labels: tuple[str, ...]
    rf_shims: tuple[NDArray[np.float64], ...]
    soft_delays: NDArray[np.float64]
    soft_delay_hints: tuple[str, ...]

    def absolute_offsets(
        self, system
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return every RF and ADC row's offsets with its ppm offsets resolved.

        Parameters
        ----------
        system : Opts
            System gyromagnetic ratio (Hz/T) and field strength (T) for converting ppm offsets.

        Returns
        -------
        rf : NDArray[np.float64]
            ``(R, 2)``: each RF row's frequency offset in Hz and phase offset in rad, as
            :func:`pypulseqpp.calc_absolute_offsets` gives them for its event.
        adc : NDArray[np.float64]
            ``(D, 2)``: the same for each ADC row.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> seq = pp.Sequence(pp.Opts())
        >>> seq.add_block(pp.make_block_pulse(1.0, duration=4e-3, freq_ppm=-3.45))
        1
        >>> rf, adc = seq.libraries().absolute_offsets(pp.Opts(B0=3.0))
        >>> rf.round(2).tolist(), adc.shape
        ([[-440.66, 0.0]], (0, 2))
        """
        f = _hz_per_ppm(system)
        return (
            self.rf[:, 8:10] + self.rf[:, 6:8] * f,
            self.adc[:, 5:7] + self.adc[:, 3:5] * f,
        )


def _frozen(array):
    array = np.asarray(array)
    array.setflags(write=False)
    return array


def libraries(native) -> SequenceLibraries:
    """Return the tables of a native sequence; see :meth:`pypulseqpp.Sequence.libraries`."""
    tables = native.libraries()
    return SequenceLibraries(
        layout=_LAYOUT,
        # Views of the block table's snapshot, which no later edit reaches;
        # read-only, so that nothing writes through them into the table.
        block_durations=_frozen(native.block_durations()),
        blocks=_frozen(native.block_events()),
        shapes=tuple(
            Shape(int(count), _frozen(data)) for count, data in tables["shapes"]
        ),
        extension_types=dict(tables["extension_types"]),
        rf_shims=tuple(_frozen(row) for row in tables["rf_shims"]),
        **{name: _frozen(tables[name]) for name in _ARRAYS},
        **{name: tuple(tables[name]) for name in _NAMES},
    )
