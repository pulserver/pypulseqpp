"""Choosing between the excitations a volumetric sequence is prescribed with."""

from __future__ import annotations

from enum import Enum

__all__ = ["Excitation", "make_excitation"]

import copy
import math
from typing import Any

import numpy as np

from pypulseqpp import safety
from pypulseqpp.safety import _shaping

from .nonselective import NonSelectiveExcitation
from .selective import SpatialSelectiveExcitation
from .spectral import SpspExcitation


class Excitation(str, Enum):
    """The excitations :func:`make_excitation` builds.

    Listed in the order a prescription usually offers them. Members compare equal to their string values.

    Examples
    --------
    >>> from pypulseqpp.sequences import Excitation
    >>> Excitation.SLAB == "slab"
    True
    >>> [member.value for member in Excitation]
    ['nonselective', 'slab', 'spsp']
    """

    NONSELECTIVE = "nonselective"
    SLAB = "slab"
    SPSP = "spsp"


#: Subpulse counts and spectral time-bandwidth products the water-selective
#: slab pulse is tried with. The spectral bandwidth is the fat offset, so the
#: passband's first alias lies at the subpulse rate, ``n_subpulses /
#: time-bandwidth`` fat offsets from water; every design keeps it at two or
#: more, fat midway or nearer water than the alias. A spectral time-bandwidth
#: product of 4 narrows the transition band on the fat side, which keeps the
#: methylene peaks in the stopband for water up to about 300 Hz above
#: resonance. The alternating gradient adds a ghost passband at half the
#: subpulse rate whose amplitude grows with distance from the slab centre;
#: twenty subpulses place it at five fat offsets, which keeps fat in the
#: stopband across and beyond the slab. Fewer subpulses, then a longer
#: spectral envelope, give each subpulse longer to select a thin slab.
SPSP_DESIGNS = ((20, 4.0), (16, 4.0), (10, 4.0), (10, 3.0), (8, 3.0), (8, 4.0))

#: Longest spectral envelope (s) a design is preferred with: at the fat offset
#: of 7 T, the sharpest design fits it; at lower fields, where none does, the
#: designs are tried shortest envelope first.
SPSP_MAX_ENVELOPE_S = 5e-3


def make_excitation(
    system,
    kind: str,
    flip_angle_deg: float,
    thickness_m: float,
    *,
    duration_s: float = 3e-3,
    time_bw_product: float = 4.0,
    spatial_time_bw_product: float | tuple[float, ...] = 4.0,
    spsp_timing_thickness_m: float | None = None,
    hard_duration_s: float = 0.5e-3,
    fat_shift_ppm: float = -3.4,
) -> Any:
    """Build the excitation module named by ``kind`` for a slab prescription.

    The three kinds share one prescription, so a volumetric sequence selects
    among them by ``kind`` alone.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    kind : {'nonselective', 'slab', 'spsp'}
        A hard pulse, a slab-selective SLR pulse, or a slab- and water-selective
        spectral-spatial pulse, as :class:`Excitation` names them.
    flip_angle_deg : float
        Flip angle (degrees).
    thickness_m : float
        Slab thickness (m). A hard pulse excites everything and ignores it.
    duration_s : float, default=0.003
        Duration of the ``'slab'`` pulse (s).
    time_bw_product : float, default=4.0
        Time-bandwidth product of the ``'slab'`` SLR pulse.
    spatial_time_bw_product : float or tuple of float, default=4.0
        Time-bandwidth product of the ``'spsp'`` pulse's subpulses, which sets the width
        of the slab profile's transition.
    spsp_timing_thickness_m : float | None, default=None
        Slab thickness (m) fixing the ``'spsp'`` timing; ``None`` designs for
        ``thickness_m``.
    hard_duration_s : float, default=0.0005
        Hard-pulse duration (s), rounded up to an even number of block rasters.
    fat_shift_ppm : float, default=-3.4
        Methylene shift from water (ppm), converted with ``system.gamma`` and
        ``system.B0`` to the frequency band the ``'spsp'`` pulse rejects.

    Returns
    -------
    RfModule
        The excitation module, which publishes its pulse as ``rf`` and, when
        it selects, a ``gz`` and a ``gz_reph`` beside it.

    Raises
    ------
    ValueError
        If ``kind`` is not one of :class:`Excitation`, or no design of
        ``SPSP_DESIGNS`` selects the slab.

    Notes
    -----
    ``spatial_time_bw_product``: several values are tried in the order given, each over
    every design of ``SPSP_DESIGNS``, and the first that the slew allows is built.

    ``fat_shift_ppm``: the ``'spsp'`` pulse is the first design of ``SPSP_DESIGNS``
    whose spectral envelope fits ``SPSP_MAX_ENVELOPE_S`` and whose slab-selection ramps
    the slew allows; where no envelope fits, the designs are tried shortest envelope
    first. Under ``system.pns_model`` each design's ramps take the slew rate that keeps
    the subpulse train under the nerve target; under ``system.forbidden_bands`` a design
    whose alternating gradient puts its fundamental, ``1 / (2 lobe)``, or third harmonic
    in a band is passed over for the next, and taken only when every design does.

    ``spsp_timing_thickness_m``: the subpulse timing, design and time-bandwidth product
    are fixed for it, so every slab at least this thick plays the same RF waveform and a
    console that lists the pulse once scales it for any of them.

    ``hard_duration_s``: its centre then lands on the raster, which a spin echo needs to
    place its refocusing pulse midway.


    Examples
    --------
    >>> import pypulseqpp as pp
    >>> system = pp.Opts(max_grad=40.0, grad_unit="mT/m")
    >>> slab = pp.sequences.make_excitation(system, "slab", 12.0, 0.128)
    >>> slab.gz is not None
    True
    >>> pp.sequences.make_excitation(system, "nonselective", 12.0, 0.128).rf.use
    'excitation'
    """
    if kind not in tuple(Excitation):
        raise ValueError(
            f"kind must be one of {[member.value for member in Excitation]}, got {kind!r}"
        )
    if kind == "nonselective":
        raster = system.block_duration_raster
        duration = 2 * raster * math.ceil(hard_duration_s / (2 * raster) - 1e-9)
        return NonSelectiveExcitation(system, flip_angle_deg, duration_s=duration)
    if kind == "slab":
        return SpatialSelectiveExcitation(
            system,
            flip_angle_deg,
            thickness_m,
            duration_s=duration_s,
            time_bw_product=time_bw_product,
            is_slab=True,
        )
    fat_offset_hz = fat_shift_ppm * 1e-6 * system.gamma * system.B0
    spatial = (
        (float(spatial_time_bw_product),)
        if isinstance(spatial_time_bw_product, (int, float))
        else tuple(spatial_time_bw_product)
    )
    candidates = [
        (t, n, spectral)
        for t in spatial
        for n, spectral in spsp_designs(abs(fat_offset_hz))
    ]
    return _first_spsp(
        system,
        candidates,
        flip_angle_deg=flip_angle_deg,
        thickness_m=thickness_m,
        spectral_bandwidth_hz=abs(fat_offset_hz),
        timing_thickness_m=spsp_timing_thickness_m,
    )


def _first_spsp(system, candidates, *, spectral_bandwidth_hz, **prescription):
    """Build the first ``(spatial tbw, subpulses, spectral tbw)`` design the limits allow.

    A design whose subpulse train drives a forbidden band is passed over for
    the next and returned only when every buildable design does; the last
    refusal is raised when none builds.
    """
    refusal = None
    in_band = None
    raster = system.grad_raster_time
    for spatial_time_bw, n_subpulses, spectral_time_bw_product in candidates:

        def design(
            limits, n=n_subpulses, spectral=spectral_time_bw_product, t=spatial_time_bw
        ):
            return SpspExcitation(
                limits,
                spectral_bandwidth_hz=spectral_bandwidth_hz,
                n_subpulses=n,
                spectral_time_bw_product=spectral,
                spatial_time_bw_product=t,
                is_slab=True,
                **prescription,
            )

        key = (
            "spsp",
            spatial_time_bw,
            n_subpulses,
            spectral_time_bw_product,
            spectral_bandwidth_hz,
            _shaping.hashable(prescription),
        )
        try:
            excitation = design(_spsp_system(system, design, key))
        except ValueError as error:
            refusal = error
            continue
        lobe = raster * round(
            spectral_time_bw_product / (spectral_bandwidth_hz * n_subpulses) / raster
        )
        if not _drives_a_band(system, excitation, lobe):
            return excitation
        in_band = in_band or excitation
    if in_band is not None:
        return in_band
    raise refusal


def _spsp_system(system, design, key):
    """Return ``system`` at the slew rate whose subpulse train stays under the nerve target.

    The lowest slew rate tried is the one the design's ramps still fit at.
    The slew rate is remembered by ``key``, which holds what ``design``
    builds from besides the limits.
    """
    if getattr(system, "pns_model", None) is None:
        return system
    slew = _shaping.remembered_slew(key, system, lambda: _spsp_slew(system, design))
    return system if slew >= system.max_slew else _limited(system, slew)


def _limited(system, slew):
    limits = copy.copy(system)
    limits.max_slew = slew
    return limits


def _spsp_slew(system, design):

    lowest = 0.25 * system.max_slew
    while lowest < system.max_slew:
        try:
            design(_limited(system, lowest))
            break
        except ValueError:
            lowest = min(system.max_slew, 1.25 * lowest)
    return safety.pns_limited_slew(
        lambda slew: [(design(_limited(system, slew)).gz,)], system, slew_min=lowest
    )


def _drives_a_band(system, excitation, lobe: float) -> bool:
    """Whether the subpulse train, lobes of ``lobe`` seconds, puts its fundamental or third harmonic in a forbidden band."""
    bands = tuple(getattr(system, "forbidden_bands", ()))
    if not bands:
        return False
    peak = float(np.max(np.abs(excitation.gz.waveform))) / system.gamma * 1e3
    fundamental = 1.0 / (2.0 * lobe)
    allowed = safety.allowed_frequency(
        fundamental, bands, harmonics=(1, 3), amplitude=4.0 / math.pi * peak
    )
    return allowed < fundamental


def spsp_designs(spectral_bandwidth_hz: float) -> list[tuple[int, float]]:
    """Return ``SPSP_DESIGNS`` in the order :func:`make_excitation` tries them.

    Designs whose spectral envelope, ``time-bandwidth / spectral_bandwidth_hz``
    (s), fits ``SPSP_MAX_ENVELOPE_S`` come first in their listed order, then
    the others, shortest envelope first.
    """
    fits = [
        d for d in SPSP_DESIGNS if d[1] / spectral_bandwidth_hz <= SPSP_MAX_ENVELOPE_S
    ]
    longer = sorted((d for d in SPSP_DESIGNS if d not in fits), key=lambda d: d[1])
    return fits + longer
