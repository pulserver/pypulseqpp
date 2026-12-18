"""Field-of-view scaling, rotation and translation of existing sequences."""

from __future__ import annotations

import numpy as np

from . import _ext as _cxx

__all__ = ["TransformFOV"]


def _quaternion_of(rotation):
    """Return a scalar-first quaternion, and the channel axis a reflection negates.

    A matrix M with a negative determinant is the rotation M D after the
    reflection D = diag(1, 1, -1): the quaternion is that of M D and the axis
    is 2. The axis is None for a rotation.
    """
    if hasattr(rotation, "as_quat"):
        quaternion = rotation.as_quat(canonical=True, scalar_first=True)
        return np.asarray(quaternion, float), None
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(
            f"TransformFOV(): `rotation` must be (3, 3) or a rotation object, "
            f"got {matrix.shape}"
        )
    reflected = None
    if np.linalg.det(matrix) < 0.0:
        reflected = 2
        matrix = matrix * np.array([1.0, 1.0, -1.0])
    from scipy.spatial.transform import Rotation

    quaternion = Rotation.from_matrix(matrix).as_quat(canonical=True, scalar_first=True)
    return np.asarray(quaternion, float), reflected


def _exempt_mask(seq, label, first, last):
    """Return exemption flags for an inclusive, 1-based block range.

    Labels start at zero at the selected range's first block.
    The label is sticky: setting it exempts that block and following blocks
    until cleared. Return None if the label is absent or no block is exempt.
    """
    found = _cxx.evaluate_labels(
        seq._native, evolution="blocks", first_block=first, last_block=last
    )
    flagged = found.get(label)
    if flagged is None:
        return None
    stop = len(seq) if last == 0 else last
    mask = np.zeros(stop - first + 1, dtype=np.uint8)
    seen = np.atleast_1d(flagged)[: mask.size]
    mask[: seen.size] = np.asarray(seen) != 0
    if not mask.any():
        return None
    return mask


def _runs_not_exempt(seq, label, first, last):
    """Return inclusive, 1-based ranges without the exemption label."""
    stop = len(seq) if last == 0 else last
    mask = _exempt_mask(seq, label, first, last)
    if mask is None:
        return [(first, stop)]

    runs = []
    at = None
    for offset, flag in enumerate(mask):
        block = first + offset
        if flag:
            if at is not None:
                runs.append((at, block - 1))
                at = None
        elif at is None:
            at = block
    if at is not None:
        runs.append((at, stop))
    return runs


class TransformFOV:
    """Geometry prescription applied to an existing sequence.

    Scales gradient amplitudes per channel axis, translates the field of view
    in metres along the channel axes, or the logical axes with
    ``through_rotation``, and composes a rotation after each block's own
    rotation. A simultaneously specified rotation does not rotate the translation vector. The field of view scales inversely with gradient amplitude,
    so halving an axis's scale doubles the field of view along it.

    Parameters
    ----------
    rotation : ArrayLike | Rotation, default=None
        Prescription orientation as a 3-by-3 matrix or SciPy rotation.
    translation : Sequence[float], default=None
        Three offsets in metres, along the channel axes, or along the logical
        axes with ``through_rotation``.
    scale : Sequence[float], default=None
        Gradient amplitude multipliers along the three channel axes.
        A factor of zero disables encoding on that axis.
    transform : ArrayLike, default=None
        4-by-4 homogeneous matrix, mutually exclusive with ``rotation`` and
        ``translation``.
    use_rotation_extension : bool, default=True
        Must be True; waveform-baked rotation is not implemented.
    through_rotation : bool, default=False
        Translate along the logical axes: a block carrying rotation ``R`` is translated
        by the rotated gradients ``R g`` instead of its channel-axis gradients ``g``.
    system : Opts, default=None
        Stored for compatibility; not used to validate transformed events.

    Attributes
    ----------
    quaternion : NDArray[np.float64] | None
        Scalar-first unit quaternion of the prescription's rotation.
    reflected_axis : int | None
        Channel axis negated to implement an improper ``rotation``: 2 for z.
        None for a proper rotation.
    block_k_origin : tuple[float, float, float]
        k-space position entering the next processed range, in 1/m, in the frame of the
        translation.
    swept_k : tuple[float, float, float]
        Cumulative gradient area, in 1/m, in the frame of the translation,
        without RF resets. RF and ADC shift phases share this reference.

    Notes
    -----
    A nonzero translation updates ``block_k_origin`` and ``swept_k`` on each
    application. A block range does not integrate the blocks before it, so
    ranges must be applied consecutively with the same object, or the two
    attributes set to the state entering the first block of the range.

    ``rotation``: composed after the rotation already attached to each block. A matrix
    with determinant -1 is implemented by the proper rotation ``rotation @ diag(1, 1, -1)`` after
    negating the gradient on channel axis z, with each block's own rotation conjugated
    by that reflection; see ``reflected_axis``.

    ``transform``: its translation is in the output frame and is converted into the
    frame of ``translation`` using the transpose of its rotation.

    ``through_rotation``: suited to designs whose rotations are part of the encoding,
    such as radial spokes; leave False for a sequence whose rotations are a prescription
    composed onto it.

    ``block_k_origin``: reset at excitation and inverted at refocusing, at the RF
    centre.


    Examples
    --------
    >>> import pypulseqpp as pp
    >>> seq = pp.Sequence(pp.Opts())
    >>> seq.add_block(pp.make_trapezoid("y", area=500, duration=2e-3))
    1
    >>> halved = pp.TransformFOV(scale=(1, 0.5, 1)).apply_to_sequence(seq)
    >>> halved.get_block(1).gy.amplitude == 0.5 * seq.get_block(1).gy.amplitude
    True
    """

    def __init__(
        self,
        *,
        rotation=None,
        translation=None,
        scale=None,
        transform=None,
        use_rotation_extension: bool = True,
        through_rotation: bool = False,
        system=None,
    ) -> None:
        if transform is not None:
            if rotation is not None or translation is not None:
                raise ValueError(
                    "TransformFOV(): `transform` already carries a rotation and a "
                    "translation; give it or give those two, not both"
                )
            matrix = np.asarray(transform, dtype=float)
            if matrix.shape != (4, 4):
                raise ValueError(
                    f"TransformFOV(): `transform` must be (4, 4), got {matrix.shape}"
                )
            rotation = matrix[:3, :3]
            # A homogeneous matrix states its offset in the frame it rotates
            # into; the translation is taken in the frame before that rotation.
            translation = tuple(np.asarray(rotation, dtype=float).T @ matrix[:3, 3])
        elif rotation is None and translation is None and scale is None:
            raise ValueError(
                "TransformFOV(): give at least one of `rotation`, `translation`, "
                "`scale` or `transform`"
            )

        if not use_rotation_extension:
            raise NotImplementedError(
                "TransformFOV(use_rotation_extension=False) would bake the rotation "
                "into new gradient waveforms, one per orientation, which is not "
                "offered here: a rotation is an annotation, and the point of it is "
                "that a thousand orientations share one trajectory"
            )

        self.quaternion, self.reflected_axis = (
            (None, None) if rotation is None else _quaternion_of(rotation)
        )
        self.translation = (
            None if translation is None else tuple(float(v) for v in translation)
        )
        self.scale = None if scale is None else tuple(float(v) for v in scale)
        self.use_rotation_extension = use_rotation_extension
        self.through_rotation = bool(through_rotation)
        self.system = system
        self.block_k_origin = (0.0, 0.0, 0.0)
        self.swept_k = (0.0, 0.0, 0.0)

        for name, value in (("translation", self.translation), ("scale", self.scale)):
            if value is not None and len(value) != 3:
                raise ValueError(
                    f"TransformFOV(): `{name}` must be three numbers, got {len(value)}"
                )

    def apply_to_sequence(
        self, seq, *, time_range=None, block_range=None, in_place: bool = False
    ):
        """Apply the scaling, translation and rotation, in that order, and return the sequence.

        ``NOSCL``, ``NOROT`` and ``NOPOS`` labels exempt blocks from the
        respective operations. Labels are evaluated from the selected range's
        start, without inheriting values from earlier blocks. A nonzero
        translation still integrates exempt blocks.

        Parameters
        ----------
        seq : Sequence
            Sequence to transform.
        time_range : Sequence[float], default=None
            Time interval in seconds; selects all overlapping blocks.
        block_range : Sequence[int], default=None
            Inclusive, 1-based block range; mutually exclusive with ``time_range``.
        in_place : bool, default=False
            Modify ``seq`` rather than a copy. Nonzero translation updates this object's
            state in either case.

        Returns
        -------
        Sequence
            Transformed sequence; ``seq`` itself when ``in_place=True``.

        Notes
        -----
        ``block_range``: translation starts from this object's stored state, not from a
        scan of preceding blocks.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> seq = pp.Sequence(pp.Opts())
        >>> seq.add_block(pp.make_trapezoid("x", area=1000, duration=2e-3))
        1
        >>> shift = pp.TransformFOV(translation=(0.01, 0, 0))
        >>> shift.apply_to_sequence(seq, in_place=True) is seq
        True
        >>> round(shift.swept_k[0], 6)
        1000.0
        """
        target = seq if in_place else seq._copy()
        first, last = target._range_for(time_range, block_range)

        if self.scale is not None:
            for begins, ends in _runs_not_exempt(target, "NOSCL", first, last):
                _cxx.apply_fov_scale(
                    target._native, scale=self.scale, first=begins, last=ends
                )
        if self.translation is not None:
            # One walk, gated per block rather than one walk per stretch:
            # where k stands is a fact about everything played before it,
            # exempt or not, and a stretch skipped is a stretch of swept area
            # missing from every phase after it.
            moved = _cxx.apply_fov_shift(
                target._native,
                shift=self.translation,
                first=first,
                last=last,
                carry=self.swept_k,
                origin=self.block_k_origin,
                exempt=_exempt_mask(target, "NOPOS", first, last),
                through_rotation=self.through_rotation,
            )
            self.swept_k = moved["swept"]
            self.block_k_origin = moved["origin"]
        if self.quaternion is not None:
            for begins, ends in _runs_not_exempt(target, "NOROT", first, last):
                _cxx.apply_fov_rotation(
                    target._native,
                    quaternion=tuple(self.quaternion),
                    first=begins,
                    last=ends,
                    reflected_axis=self.reflected_axis,
                )
        return target

    #: The reference toolbox's name for the same thing.
    apply_to_seq = apply_to_sequence

    def trajectories(self, seq, *, block_range=None):
        """Return ADC trajectories on the channel axes, in 1/m.

        Uses ``block_k_origin`` as the position entering the selected range,
        without updating it. Block rotation extensions are not applied.

        Parameters
        ----------
        seq : Sequence
            Sequence to sample.
        block_range : Sequence[int], default=None
            Inclusive, 1-based range; defaults to the whole sequence.

        Returns
        -------
        list[tuple[int, NDArray[np.float64]]]
            Block index and a ``(3, n_samples)`` trajectory for each ADC block.
            Blocks without ADC samples are omitted.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> seq = pp.Sequence(pp.Opts())
        >>> readout = pp.make_trapezoid("x", flat_area=1000, flat_time=3.2e-3)
        >>> adc = pp.make_adc(num_samples=8, duration=3.2e-3, delay=readout.rise_time)
        >>> seq.add_block(readout, adc)
        1
        >>> [(block, k.shape) for block, k in pp.TransformFOV(scale=(1, 1, 1)).trajectories(seq)]
        [(1, (3, 8))]
        """
        first, last = seq._range_for(None, block_range)
        origins = _cxx.block_k_origins(
            seq._native, first=first, last=last, carry=self.block_k_origin
        )["origins"]
        stop = len(seq) if last == 0 else last

        found = []
        for block in range(first, stop + 1):
            sampled = _cxx.absolute_trajectory(
                seq._native, block, origin=tuple(origins[block - first])
            )
            if sampled.shape[1]:
                found.append((block, sampled))
        return found
