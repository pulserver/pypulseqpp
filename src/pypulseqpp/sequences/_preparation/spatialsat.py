"""Spatial saturation band of any orientation, placed in the physical frame."""

from __future__ import annotations

__all__ = ["SpatialSaturation", "spatial_saturations"]

from collections.abc import Iterable
from typing import Any

import numpy as np

import pypulseqpp as pp

from .._excitation._base import RfModule, b1_fitted, rf_reference
from ._common import AXES, spoiler_gradients

#: The transform exemptions the pulse block carries: the band is placed in the
#: physical frame, so neither the prescription's offset nor its rotation may
#: move it.
FOV_EXEMPT_FLAGS = ("NOPOS", "NOROT")

#: Time the pulse block holds after the pulse ends (s). Exempt from the
#: prescription while the blocks around it are not, the pulse block can make a
#: segment of its own on a scanner that groups blocks by their transform, and
#: a pulse that ends its segment needs this long after it to close.
RF_TAIL_S = 220e-6


class SpatialSaturation(RfModule):
    """Slab-selective saturation pulse in the physical frame, followed by a three-axis spoiler.

    The selection gradient points along ``normal`` and is split over the
    gradient channels in proportion to its components. The slab is centred
    ``position`` from the isocentre along ``normal``. ``NOPOS`` and ``NOROT``
    are set on the pulse block and cleared on the spoiler block, so neither a
    :class:`~pypulseqpp.TransformFOV` offset nor the prescription rotation
    moves the band, which stays where it is placed in the physical frame.
    The pulse block lasts at least ``RF_TAIL_S`` (220 us) past the end of the
    pulse.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    normal : array_like of float
        Slab normal ``(x, y, z)`` along the physical gradient axes; nonzero,
        normalised by the module.
    position : float
        Centre of the slab along ``normal`` from the isocentre (m).
    thickness : float
        Slab thickness along ``normal`` (m).
    flip_angle_deg : float, default=90.0
        Flip angle (degrees).
    duration_s : float, default=0.003
        Pulse duration (s); lengthened while the pulse peaks above the derated
        ``system.max_b1``.
    time_bw_product : float, default=4.0
        Time-bandwidth product; with the duration and thickness it sets the selection
        amplitude ``time_bw_product / (duration * thickness)`` (Hz/m).
    spoiling_cycles : float, default=4.0
        Cycles of dephasing of each spoiler across ``voxel_size_m``.
    voxel_size_m : float, default=0.001
        Length the dephasing is counted over (m).
    labels : sequence of str, default=None
        Labels set to 0 on the pulse block, to be changed per shot by the
        caller.

    Attributes
    ----------
    rf_prep : RfEvent
        The saturation pulse.
    gx_sel, gy_sel, gz_sel : GradEvent
        Selection gradient on each channel, ``gz.amplitude * normal`` as
        stored (Hz/m); absent for a channel whose component is zero.
    gx_spoil, gy_spoil, gz_spoil : GradEvent
        Spoiler gradient of each axis.
    prep_labels : list of LabelSetEvent
        ``NOPOS`` and ``NOROT`` set, then one per name in ``labels``, on the
        pulse block.
    reset_labels : list of LabelSetEvent
        ``NOPOS`` and ``NOROT`` cleared, on the spoiler block.

    Raises
    ------
    ValueError
        If ``normal`` is the zero vector or not three components, or a
        thickness, duration, time-bandwidth product, spoiling count or voxel
        size is not positive.

    Notes
    -----
    ``rf_prep``: its frequency offset is the selection amplitude times ``position``
    (Hz), and its phase offset makes the phase zero at the pulse centre.

    ``duration_s``: the flip angle and time-bandwidth product are kept; the B1 fit is
    the one shared by the preparation modules.


    Examples
    --------
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> band = design.SpatialSaturation(pp.Opts(), (0, 1, 0), 0.05, 0.02)
    >>> len(band.blocks)
    2
    >>> [(event.label, int(event.value)) for event in band.prep_labels]
    [('NOPOS', 1), ('NOROT', 1)]
    """

    def init_module(
        self,
        system: pp.Opts,
        normal: Any,
        position: float,
        thickness: float,
        *,
        flip_angle_deg: float = 90.0,
        duration_s: float = 3e-3,
        time_bw_product: float = 4.0,
        spoiling_cycles: float = 4.0,
        voxel_size_m: float = 1e-3,
        labels: tuple[str, ...] | None = None,
    ) -> None:
        normal = np.asarray(normal, dtype=float)
        if normal.shape != (3,) or not np.linalg.norm(normal):
            raise ValueError("normal must be a nonzero 3-vector")
        if (
            min(thickness, duration_s, time_bw_product, spoiling_cycles, voxel_size_m)
            <= 0
        ):
            raise ValueError(
                "thickness, duration_s, time_bw_product, spoiling_cycles and "
                "voxel_size_m must be positive"
            )
        normal = normal / np.linalg.norm(normal)

        _, (rf_prep, gz) = b1_fitted(
            system,
            duration_s,
            lambda duration: tuple(
                pp.make_sinc_pulse(
                    np.deg2rad(flip_angle_deg),
                    duration=duration,
                    slice_thickness=thickness,
                    time_bw_product=time_bw_product,
                    return_gz=True,
                    use="saturation",
                    system=system,
                )[:2]
            ),
        )
        # The pulse starts at the dead time, or once the selection gradient is
        # up, whatever the thickness: pypulseq ceils the gradient's delay in
        # floating point and can push the pulse a raster later for some
        # thicknesses, which makes bands of different thickness different
        # pulses (one pulse is what a scanner's RF listing holds for them).
        lead = pp.ceil_to_raster(
            max(system.rf_dead_time, gz.rise_time), system.grad_raster_time
        )
        rf_prep.delay = lead
        gz.delay = pp.round_to_raster(lead - gz.rise_time, system.grad_raster_time)
        # Same convention as a selective excitation: the offset places the
        # slab, and the phase is referenced to the pulse centre.
        rf_prep.freq_offset = float(gz.amplitude) * float(position)
        rf_prep.phase_offset = -2 * np.pi * rf_prep.freq_offset * rf_prep.center

        selection = []
        for axis, component in zip(AXES, normal, strict=True):
            if component == 0.0:
                continue
            gradient = pp.scale_grad(gz, float(component))
            gradient.channel = axis
            setattr(self, f"g{axis}_sel", gradient)
            selection.append(gradient)

        gx_spoil, gy_spoil, gz_spoil = spoiler_gradients(
            system, spoiling_cycles, voxel_size_m
        )
        prep_labels = [
            pp.make_label(type="SET", label=name, value=1) for name in FOV_EXEMPT_FLAGS
        ] + [pp.make_label(type="SET", label=name, value=0) for name in labels or ()]
        # Cleared on the way out: Pulseq labels are sticky, so an exemption left
        # set would go on exempting every block after this module.
        reset_labels = [
            pp.make_label(type="SET", label=name, value=0) for name in FOV_EXEMPT_FLAGS
        ]

        hold = pp.make_delay(
            pp.ceil_to_raster(
                rf_prep.delay + rf_prep.shape_dur + RF_TAIL_S,
                system.block_duration_raster,
            )
        )
        self.seq = pp.Sequence(system)
        self.seq.add_block(rf_prep, *selection, hold, *prep_labels)
        self.seq.add_block(gx_spoil, gy_spoil, gz_spoil, *reset_labels)
        self.center = rf_reference(rf_prep)


def spatial_saturations(
    system: pp.Opts,
    bands: Iterable[tuple[Any, float, float]],
    **kwargs: Any,
) -> list[SpatialSaturation]:
    """Return a :class:`SpatialSaturation` for each band of nonzero thickness.

    A band of zero thickness is skipped.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    bands : iterable of tuple
        ``(normal, position, thickness)`` per band, as :class:`SpatialSaturation`
        takes them (m for position and thickness).
    **kwargs
        Passed to every :class:`SpatialSaturation`.


    Returns
    -------
    list of SpatialSaturation
        One per band with a thickness, in the order given.

    Raises
    ------
    ValueError
        If a thickness is negative, or a band with a thickness has a zero
        normal.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> bands = [((0, 0, 1), 0.05, 0.02), ((0, 0, 1), -0.05, 0.0)]
    >>> len(sequences.spatial_saturations(pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s"), bands))
    1
    """
    played = []
    for normal, position, thickness in bands:
        if thickness < 0:
            raise ValueError(f"a band thickness must not be negative, got {thickness}")
        if not thickness:
            continue
        if not any(normal):
            raise ValueError(
                "a saturation band with a thickness needs a nonzero normal"
            )
        played.append(SpatialSaturation(system, normal, position, thickness, **kwargs))
    return played
