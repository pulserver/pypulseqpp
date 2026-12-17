"""Canonical non-Cartesian gradient interleaves with ADCs, prewinders and rewinders."""

from __future__ import annotations

__all__ = [
    "Arbitrary",
    "NonCartesianGradient",
    "Radial",
    "Rosette",
    "Spiral",
]

import copy
import math

import numpy as np

import pypulseqpp as pp
from pypulseqpp import safety

from ..._trajectories import _as_scalar, _validate_common
from ._common import AXES as _AXES

_SPIRAL_DIRECTIONS = ("outward", "inward", "in_out")


#: A k-space step this fraction past ``1 / (oversampling * fov)`` is the solver's
#: rounding of a speed capped at it, and does not shorten the dwell a raster step.
_DWELL_SLACK = 1.0 + 1e-4


def traj2grad(
    trajectory,
    system,
    *,
    oversampling=8,
    start_at_zero=True,
    end_at_zero=True,
    max_speed=None,
):
    """Return the gradient waveform that traces a k-space path within the system limits.

    The path's samples describe geometry only; :func:`pypulseqpp.traj_to_grad`
    assigns the timing. Amplitude and slew rate are limited as vectors.

    Parameters
    ----------
    trajectory : numpy.ndarray
        K-space path ``(n, 2)`` or ``(n, 3)`` (1/m).
    system : pypulseqpp.Opts
        System limits.
    oversampling : int, default=8
        Path-resampling factor the solver works at.
    start_at_zero, end_at_zero : bool, default=True
        Start from and end at zero gradient amplitude. False at an endpoint
        where a prewinder or rewinder meets the readout at nonzero amplitude.
    max_speed : float, default=None
        Largest k-space speed (Hz/m) the readout's dwell allows,
        ``1 / (dwell * oversampling * fov)``: the amplitude is capped there, which
        slows only the stretches that would outrun the dwell.

    Returns
    -------
    numpy.ndarray
        Gradient waveform ``(n_grad, 3)`` (Hz/m) on the gradient raster; the
        third column is zero for a 2D path.
    """
    trajectory = np.atleast_2d(np.asarray(trajectory, dtype=float))
    if max_speed is not None and max_speed < system.max_grad:
        system = copy.copy(system)
        system.max_grad = float(max_speed)
    gradient, _ = pp.traj_to_grad(
        trajectory.T,
        system=system,
        oversampling=oversampling,
        start_at_zero=start_at_zero,
        end_at_zero=end_at_zero,
    )
    gradient = np.atleast_2d(gradient).T
    if gradient.shape[1] < 3:
        gradient = np.hstack(
            [gradient, np.zeros((gradient.shape[0], 3 - gradient.shape[1]))]
        )
    return gradient


def _stretch_gradient(gradient, target_duration, raster):
    """Time-stretch ``gradient`` to at least ``target_duration``, preserving area."""
    gradient = np.asarray(gradient, dtype=float)
    old_n = gradient.shape[0]
    new_n = max(old_n, math.ceil(target_duration / raster - 1e-12))
    if new_n == old_n:
        return gradient
    k_edges = np.vstack(
        (np.zeros((1, gradient.shape[1])), np.cumsum(gradient, axis=0) * raster)
    )
    old_u = np.linspace(0.0, 1.0, old_n + 1)
    new_u = np.linspace(0.0, 1.0, new_n + 1)
    interp = np.column_stack(
        [np.interp(new_u, old_u, k_edges[:, axis]) for axis in range(gradient.shape[1])]
    )
    return np.diff(interp, axis=0) / raster


def _make_grad_events(system, gradient, axes, *, first=None, last=None):
    events = []
    for axis_index, channel in enumerate(axes):
        waveform = np.ascontiguousarray(gradient[:, axis_index])
        events.append(
            pp.make_arbitrary_grad(
                channel=channel,
                waveform=waveform,
                first=None if first is None else float(first[axis_index]),
                last=None if last is None else float(last[axis_index]),
                system=system,
            )
        )
    return tuple(events)


def _adc_samples(system, n_samples):
    """Round the sample count down to a multiple of the ADC sample divisor, at least one."""
    divisor = int(getattr(system, "adc_samples_divisor", 0) or 1)
    return max(divisor, int(n_samples) // divisor * divisor)


def _sampled_span(system, read_duration):
    """Return the duration an ADC may occupy: the readout less an ADC dead time at each end."""
    return read_duration - 2 * system.adc_dead_time


def _raster_dwell(system, readout_bandwidth_hz, *, k_speed=0.0, k_step=math.inf):
    """Return the longest dwell on the ADC raster within ``1 / readout_bandwidth_hz``.

    With a k-space speed ``k_speed`` (Hz/m), the dwell also keeps adjacent
    samples within ``k_step`` (1/m). It is never shorter than one ADC raster
    step, so a raster coarser than the requested dwell sets the dwell, and the
    caller caps the gradient amplitude at ``k_step`` over it.
    """
    raster = float(system.adc_raster_time)
    longest = 1.0 / float(readout_bandwidth_hz)
    if k_speed > 0.0:
        longest = min(longest, k_step / k_speed * _DWELL_SLACK)
    return max(1, math.floor(longest / raster + 1e-9)) * raster


def _make_adc(system, n_samples, read_duration):
    """Make an ADC that fits inside ``read_duration`` on the ADC raster."""
    n_samples = _adc_samples(system, n_samples)
    dwell = (
        math.floor(
            _sampled_span(system, read_duration) / n_samples / system.adc_raster_time
            + 1e-10
        )
        * system.adc_raster_time
    )
    if dwell < system.adc_raster_time:
        raise ValueError("readout is too short for the requested ADC oversampling")
    return pp.make_adc(
        num_samples=n_samples,
        dwell=dwell,
        delay=system.adc_dead_time,
        system=system,
    )


def _sample_gradient_trajectory(gradient, raster, adc):
    """Return the k-space location (1/m) at each ADC sample centre, with k = 0 at the gradient start."""
    gradient = np.asarray(gradient, dtype=float)
    k_edges = np.vstack(
        (np.zeros((1, gradient.shape[1])), np.cumsum(gradient, axis=0) * raster)
    )
    edge_times = np.arange(gradient.shape[0] + 1, dtype=float) * raster
    sample_times = float(adc.delay) + (
        np.arange(int(adc.num_samples), dtype=float) + 0.5
    ) * float(adc.dwell)
    return np.column_stack(
        [
            np.interp(sample_times, edge_times, k_edges[:, axis])
            for axis in range(gradient.shape[1])
        ]
    )


def _moment_bridges(system, area, grad_start, grad_end, axes):
    """Build trapezoids of ``area`` (1/m) from ``grad_start`` to ``grad_end`` (Hz/m).

    One event per axis with a non-zero area or endpoint; other axes are
    omitted. With several such axes, each axis's ``max_grad`` and ``max_slew``
    are divided by ``sqrt(n_active)`` so the vector stays within the limits,
    except that ``max_grad`` is never lowered below the endpoint amplitudes,
    which the vector-limited readout already fixes.
    """
    active = [
        index
        for index in range(len(axes))
        if abs(area[index]) >= 1e-12
        or abs(grad_start[index]) >= 1e-12
        or abs(grad_end[index]) >= 1e-12
    ]
    if not active:
        return ()

    derate = math.sqrt(len(active)) if len(active) > 1 else 1.0

    events = []
    for index in active:
        limits = system
        if derate > 1.0:
            # The endpoint is the readout's own, so it sets the floor: a
            # ceiling below it would refuse a boundary condition the vector
            # limit already admits.
            floor = max(abs(float(grad_start[index])), abs(float(grad_end[index])))
            limits = copy.copy(system)
            limits.max_slew = system.max_slew / derate
            limits.max_grad = max(system.max_grad / derate, floor)
        grad, _, _ = pp.make_extended_trapezoid_area(
            area=float(area[index]),
            channel=axes[index],
            grad_start=float(grad_start[index]),
            grad_end=float(grad_end[index]),
            system=limits,
        )
        events.append(grad)
    return tuple(events)


def _bridge_system(system, gradients, prewinders, rewinders):
    """Return ``system`` at the slew rate the prewinder and rewinder are designed at.

    ``prewinders`` and ``rewinders`` take a system and return the bridge
    events, or ``()``. Without a ``pns_model`` the system is returned as
    given; with one, its ``max_slew`` is lowered until the bridges and the
    readout between them, read together from rest, stay under the nerve
    target of :func:`pypulseqpp.safety.pns_limited_slew`.
    """
    if getattr(system, "pns_model", None) is None:
        return system

    def played(slew):
        limits = copy.copy(system)
        limits.max_slew = slew
        return [
            events
            for events in (prewinders(limits), tuple(gradients), rewinders(limits))
            if events
        ]

    slew = safety.pns_limited_slew(played, system)
    if slew >= system.max_slew:
        return system
    limits = copy.copy(system)
    limits.max_slew = slew
    return limits


class NonCartesianGradient:
    """Base interleaf of a non-Cartesian trajectory, independent of its acquisition schedule.

    A prewinder moves k-space from k = 0, at zero gradient amplitude, to the
    start of the readout; a rewinder returns it from the end of the readout to
    k = 0 at zero amplitude. Both play in blocks of their own, so ``duration``
    is the longest prewinder plus ``read_duration`` plus the longest rewinder
    (s). The subclasses design an interleaf; this class wraps events designed
    elsewhere.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits the events were designed under.
    gradients : sequence of GradEvent
        The readout waveform, one event per channel it drives.
    adc : AdcEvent
        The acquisition window under ``gradients``.
    trajectory : array_like
        K-space path ``(n, 2)`` or ``(n, 3)`` (1/m).
    design_interleaves : int, default=None
        Interleaf count the path's pitch was designed for.
    recommended_rotations : int, default=None
        Rotated copies that sample the path's disc at Nyquist.
    prewinders, rewinders : sequence of GradEvent, default=()
        Gradients from k = 0 to the path's start, and from its end back to
        k = 0, one event per channel.
    kind : str, default=None
        Name of the interleaf family.

    Attributes
    ----------
    trajectory : numpy.ndarray
        K-space path ``(n, 2)`` or ``(n, 3)`` (1/m): the design polyline, or
        for :class:`Rosette` the k-space at the ADC samples.
    bandwidth_hz : float
        Sampling rate ``1 / adc.dwell`` (Hz); not the bandwidth per pixel.
    design_interleaves : int or None
        Interleaf count the spiral pitch was designed for.
    recommended_rotations : int or None
        For a radial spoke, ``ceil(pi * matrix / 2)`` full spokes for Nyquist
        sampling at ``kmax``; ``None`` otherwise.
    kind : str or None
        ``"arbitrary"``, ``"full"`` (radial), ``"spiral"`` or ``"rosette"``.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> spiral = design.Spiral(pp.Opts(), 0.22, 64, 8)
    >>> turned = spiral.rotated(np.pi / 2)
    >>> turned.duration == spiral.duration, type(turned).__name__
    (True, 'Spiral')

    The k-space path and the gradient waveform that traces it, here for the
    same arm turned a quarter turn:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import numpy as np
       import pypulseqpp as pp
       from pypulseqpp.sequences import Spiral

       arm = Spiral(pp.Opts(), 0.22, 64, 8).rotated(np.pi / 2)
       scale = 1e3 / arm.system.gamma
       figure, (path, waveform) = plt.subplots(1, 2, figsize=(8.4, 3.2))
       path.plot(arm.trajectory[:, 0], arm.trajectory[:, 1], lw=1.0)
       path.set_aspect("equal")
       path.set_xlabel("$k_x$ [1/m]")
       path.set_ylabel("$k_y$ [1/m]")
       for gradient in arm.gradients:
           waveform.plot(
               np.asarray(gradient.tt) * 1e3,
               np.asarray(gradient.waveform) * scale,
               lw=1.0,
               label=f"$G_{{{gradient.channel}}}$",
           )
       waveform.set_xlabel("time [ms]")
       waveform.set_ylabel("gradient amplitude [mT/m]")
       waveform.legend(frameon=False)
       figure.tight_layout()
       plt.show()
    """

    def __init__(
        self,
        *,
        system,
        gradients,
        adc,
        trajectory,
        design_interleaves=None,
        recommended_rotations=None,
        prewinders=(),
        rewinders=(),
        kind=None,
    ):
        self.system = system
        self.gradients = tuple(gradients)
        self.adc = adc
        self.trajectory = np.asarray(trajectory, dtype=float)
        self.design_interleaves = (
            None if design_interleaves is None else int(design_interleaves)
        )
        self.recommended_rotations = (
            None if recommended_rotations is None else int(recommended_rotations)
        )
        self.prewinders = tuple(prewinders)
        self.rewinders = tuple(rewinders)
        self.kind = kind
        self.n_samples = int(adc.num_samples)
        self.adc_dwell_s = float(adc.dwell)
        self.bandwidth_hz = 1.0 / self.adc_dwell_s
        self.read_duration = pp.calc_duration(*self.gradients, adc)
        self.duration = (
            (max((pp.calc_duration(g) for g in self.prewinders), default=0.0))
            + self.read_duration
            + (max((pp.calc_duration(g) for g in self.rewinders), default=0.0))
        )

    @property
    def has_prewinder(self):
        """Whether a prewinder leads from k = 0 to the start of the path."""
        return bool(self.prewinders)

    @property
    def has_rewinder(self):
        """Whether a rewinder leads from the end of the path back to k = 0."""
        return bool(self.rewinders)

    @property
    def gx(self):
        """Gradient on channel x, or None when this interleaf does not drive it."""
        return next((g for g in self.gradients if g.channel == "x"), None)

    @property
    def gy(self):
        """Gradient on channel y, or None when this interleaf does not drive it."""
        return next((g for g in self.gradients if g.channel == "y"), None)

    @property
    def gz(self):
        """Gradient on channel z, or None when this interleaf does not drive it."""
        return next((g for g in self.gradients if g.channel == "z"), None)

    @property
    def axes(self) -> tuple[str, ...]:
        """The gradient channels this interleaf drives, in waveform order."""
        return tuple(gradient.channel for gradient in self.gradients)

    def adc_trajectory(self) -> np.ndarray:
        """Return the k-space position of every ADC sample, from the played gradients.

        The readout is played after its prewinders, so the path starts at their
        summed area; sample times follow :meth:`pypulseqpp.Sequence.calculate_kspace`.

        Returns
        -------
        numpy.ndarray
            ``(n_samples, len(axes))`` k-space positions (1/m), columns in
            :attr:`axes` order.

        Examples
        --------
        >>> import pypulseqpp as pp
        >>> import pypulseqpp.sequences as design
        >>> spiral = design.Spiral(pp.Opts(), 0.22, 64, 8)
        >>> spiral.adc_trajectory().shape == (spiral.n_samples, 2)
        True
        """
        sequence = pp.Sequence(self.system)
        sequence.add_block(*self.gradients, self.adc)
        k_adc = sequence.calculate_kspace()[0]
        rows = {"x": 0, "y": 1, "z": 2}
        start = [
            sum(float(g.area) for g in self.prewinders if g.channel == axis)
            for axis in self.axes
        ]
        return k_adc[[rows[axis] for axis in self.axes]].T + np.asarray(start)

    def rotated(self, angle: float) -> NonCartesianGradient:
        """Return this interleaf rotated in its own plane, with unchanged timing.

        The readout waveforms and trajectory turn from the first channel
        towards the second. Prewinders stay right-aligned and rewinders
        left-aligned, each set resampled on the union of its vertex times.
        The ADC object is shared with the source. Subclass attributes are
        copied, and ``design_trajectory`` turns with the path.

        Parameters
        ----------
        angle : float
            In-plane rotation (rad).

        Returns
        -------
        NonCartesianGradient
            Same class as ``self``.

        Raises
        ------
        ValueError
            If the interleaf does not drive exactly two channels, or a rotated
            prewinder or rewinder exceeds ``system.max_grad`` in vector
            amplitude.
        """
        axes = self.axes
        if len(axes) != 2:
            raise ValueError(
                "only a two-channel planar interleaf can be rotated in its own plane"
            )

        waveforms = np.column_stack(
            [np.asarray(g.waveform, dtype=float) for g in self.gradients]
        )
        turn = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=float,
        )
        rotated = waveforms @ turn.T
        first, last = rotated[0], rotated[-1]

        turned = object.__new__(type(self))
        NonCartesianGradient.__init__(
            turned,
            system=self.system,
            gradients=_make_grad_events(
                self.system, rotated, axes, first=first, last=last
            ),
            adc=self.adc,
            trajectory=self.trajectory[:, :2] @ turn.T,
            design_interleaves=self.design_interleaves,
            recommended_rotations=self.recommended_rotations,
            prewinders=_rotated_bridge_pair(
                self.prewinders, axes, turn, self.system, anchor="right"
            ),
            rewinders=_rotated_bridge_pair(
                self.rewinders, axes, turn, self.system, anchor="left"
            ),
            kind=self.kind,
        )
        for name, value in vars(self).items():
            if name not in vars(turned):
                setattr(turned, name, value)
        if "design_trajectory" in vars(self):
            turned.design_trajectory = (
                np.asarray(self.design_trajectory)[:, :2] @ turn.T
            )
        return turned


def _rotated_bridge_pair(events, axes, turn, system, *, anchor):
    """Rotate one prewinder or rewinder per channel as a single vector waveform.

    Prewinders (``anchor="right"``) end together and rewinders
    (``anchor="left"``) start together; each event holds its end values
    outside its own extent. Raises ValueError if the rotated vector amplitude
    exceeds ``system.max_grad``, so every further rotation stays feasible.
    """
    if not events:
        return ()
    span = max(float(event.tt[-1]) for event in events)
    vertex_times: set[float] = {0.0, span}
    shifted = {}
    for event in events:
        offset = 0.0 if anchor == "left" else span - float(event.tt[-1])
        tt = np.asarray(event.tt, dtype=float) + offset
        shifted[event.channel] = (tt, np.asarray(event.waveform, dtype=float))
        vertex_times.update(tt.tolist())
    times = np.array(sorted(vertex_times))

    columns = np.zeros((times.size, 2))
    for index, axis in enumerate(axes):
        if axis in shifted:
            tt, wave = shifted[axis]
            columns[:, index] = np.interp(times, tt, wave, left=wave[0], right=wave[-1])
    rotated = columns @ turn.T

    peak = float(np.linalg.norm(rotated, axis=1).max())
    if peak > float(system.max_grad) * (1.0 + 1e-6):
        raise ValueError(
            f"rotated prewinder/rewinder reaches {peak:.0f} Hz/m vector amplitude, above the "
            f"{float(system.max_grad):.0f} Hz/m per-axis ceiling a rotation may land it on"
        )

    events_out = []
    for index, axis in enumerate(axes):
        if np.allclose(rotated[:, index], 0.0):
            continue
        events_out.append(
            pp.make_extended_trapezoid(
                channel=axis,
                amplitudes=rotated[:, index],
                times=times,
                system=system,
            )
        )
    return tuple(events_out)


class Arbitrary(NonCartesianGradient):
    """Base interleaf from a caller-supplied 2D or 3D k-space path.

    A path not starting at k = 0 gets prewinders, and one not ending there
    gets rewinders. The dwell is ``1 / readout_bandwidth_hz`` floored to the ADC
    raster, or one raster step where that is longer, and the gradient
    amplitude is capped at the k-space speed that keeps adjacent samples
    within ``1 / (oversampling * fov)`` at that dwell, the field of view being
    ``matrix / (2 kmax)``; the cap slows only the stretches that would exceed
    it. The readout lasts at least ``round(matrix * oversampling)`` dwells. Where
    those samples, spread over the readout, would stay within the step, they
    are what the ADC takes; a longer path, such as a spiral, is sampled at
    the capped dwell over its whole length instead.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    trajectory : array_like
        K-space path ``(n, 2)`` or ``(n, 3)`` (1/m), with ``n >= 4``. Its
        samples set the geometry; the solver sets the timing.
    matrix : int
        Matrix size. The ADC takes at least ``round(matrix * oversampling)``
        samples, rounded down to a multiple of ``system.adc_samples_divisor``.
    readout_bandwidth_hz : float, default=250000.0
        Requested ADC sampling rate ``1 / dwell`` (Hz).
    oversampling : float, default=1.0
        ADC oversampling, at least 1.
    axes : sequence of str, default=None
        Channel of each path component; ``None`` is the first two or three of
        x, y, z.
    solver_oversampling : int, default=8
        Path-resampling factor of the time-optimal solver.
    derate : bool, default=True
        Apply :func:`pypulseqpp.apply_system_derates` to ``system`` first.


    Raises
    ------
    ValueError
        If ``trajectory`` has the wrong shape, ``axes`` does not name one
        distinct channel per component, or a size is out of range.

    Examples
    --------
    A spoke written as a path starts and ends away from k = 0, so it requires
    a prewinder and a rewinder:

    >>> import numpy as np
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> kmax = 64 / (2 * 0.22)
    >>> spoke = np.column_stack([np.linspace(-kmax, kmax, 64), np.zeros(64)])
    >>> path = design.Arbitrary(pp.Opts(), spoke, matrix=64)
    >>> path.has_prewinder, path.has_rewinder, path.n_samples
    (True, True, 64)

    One spoke given as a k-space path, and the waveform the solver traces it
    with. The prewinder and rewinder are solved separately and are not part
    of the readout waveform drawn here:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import numpy as np
       import pypulseqpp as pp
       from pypulseqpp.sequences import Arbitrary

       kmax = 64 / (2 * 0.22)
       spoke = np.column_stack([np.linspace(-kmax, kmax, 64), np.zeros(64)])
       arm = Arbitrary(pp.Opts(), spoke, matrix=64)
       scale = 1e3 / arm.system.gamma
       figure, (path, waveform) = plt.subplots(1, 2, figsize=(8.4, 3.2))
       path.plot(arm.trajectory[:, 0], arm.trajectory[:, 1], lw=1.0)
       path.set_aspect("equal")
       path.set_xlabel("$k_x$ [1/m]")
       path.set_ylabel("$k_y$ [1/m]")
       for gradient in arm.gradients:
           waveform.plot(
               np.asarray(gradient.tt) * 1e3,
               np.asarray(gradient.waveform) * scale,
               lw=1.0,
               label=f"$G_{{{gradient.channel}}}$",
           )
       waveform.set_xlabel("time [ms]")
       waveform.set_ylabel("gradient amplitude [mT/m]")
       waveform.legend(frameon=False)
       figure.tight_layout()
       plt.show()
    """

    def __init__(
        self,
        system,
        trajectory,
        *,
        matrix,
        readout_bandwidth_hz=250e3,
        oversampling=1.0,
        axes=None,
        solver_oversampling=8,
        derate=True,
    ):
        path = np.asarray(trajectory, dtype=float)
        if path.ndim != 2 or path.shape[1] not in (2, 3) or path.shape[0] < 4:
            raise ValueError("trajectory must have shape (n, 2) or (n, 3), with n >= 4")
        n = _as_scalar(matrix, "matrix", int)
        if n < 2 or oversampling < 1 or readout_bandwidth_hz <= 0:
            raise ValueError(
                "matrix must be >= 2, oversampling >= 1, and readout_bandwidth_hz positive"
            )
        axes = tuple(_AXES[: path.shape[1]] if axes is None else axes)
        if (
            len(axes) != path.shape[1]
            or len(set(axes)) != len(axes)
            or any(axis not in _AXES for axis in axes)
        ):
            raise ValueError(
                "axes must contain one distinct gradient channel per trajectory dimension"
            )
        if derate:
            system = pp.apply_system_derates(system)

        k_start = path[0]
        has_pre = not np.allclose(k_start, 0.0, atol=1e-12)
        has_rew = not np.allclose(path[-1], 0.0, atol=1e-12)
        n_adc = max(2, round(n * oversampling))
        # The path's field of view is matrix / (2 kmax): adjacent samples stay
        # within k_step of each other at the dwell the ADC raster allows.
        kmax = float(np.max(np.linalg.norm(path, axis=1)))
        k_step = 2.0 * kmax / (n * float(oversampling)) if kmax > 0 else math.inf
        dwell = _raster_dwell(system, readout_bandwidth_hz)
        gradient = traj2grad(
            path,
            system,
            oversampling=solver_oversampling,
            start_at_zero=not has_pre,
            end_at_zero=not has_rew,
            max_speed=k_step / dwell if kmax > 0 else None,
        )[:, : path.shape[1]]
        gradient = _stretch_gradient(
            gradient,
            n_adc * dwell + 2 * system.adc_dead_time,
            system.grad_raster_time,
        )
        first, last = gradient[0], gradient[-1]
        gradients = _make_grad_events(system, gradient, axes, first=first, last=last)
        actual_end = k_start + np.sum(gradient, axis=0) * system.grad_raster_time
        zero = np.zeros(path.shape[1])

        def prewinding(limits):
            return (
                _moment_bridges(limits, k_start, zero, first, axes) if has_pre else ()
            )

        def rewinding(limits):
            return (
                _moment_bridges(limits, -actual_end, last, zero, axes)
                if has_rew
                else ()
            )

        bridges = _bridge_system(system, gradients, prewinding, rewinding)
        prewinders, rewinders = prewinding(bridges), rewinding(bridges)
        span = _sampled_span(system, gradient.shape[0] * system.grad_raster_time)
        spread = math.floor(span / n_adc / system.adc_raster_time + 1e-10)
        dwell = min(
            spread * system.adc_raster_time,
            _raster_dwell(
                system,
                readout_bandwidth_hz,
                k_speed=float(np.max(np.linalg.norm(gradient, axis=1))),
                k_step=k_step,
            ),
        )
        if dwell < spread * system.adc_raster_time:
            # A path longer than its field of view at the requested sample
            # count, such as a spiral, takes as many samples as fill it.
            n_adc = math.floor(span / dwell + 1e-12)
        adc = pp.make_adc(
            num_samples=_adc_samples(system, n_adc),
            dwell=dwell,
            delay=system.adc_dead_time,
            system=system,
        )
        super().__init__(
            system=system,
            gradients=gradients,
            adc=adc,
            trajectory=path,
            prewinders=prewinders,
            rewinders=rewinders,
            kind="arbitrary",
        )


class Radial(NonCartesianGradient):
    """Full radial spoke on ``ro_axis`` with a prewinder and a rewinder.

    The readout is a constant-amplitude plateau with a requested dwell of
    ``1 / readout_bandwidth_hz``, rounded to the ADC raster. The nominal sample
    count, ``matrix * oversampling``, is rounded up to a multiple of
    ``system.adc_samples_divisor`` if necessary, so the acquired spacing does not
    exceed its target. When extra samples are needed, the plateau amplitude
    and the prewinder and rewinder areas account for ADC dead time and raster
    padding, placing the ADC window exactly between ``-kmax`` and ``+kmax``.
    The imaging matrix and field of view are unchanged.
    """

    def __init__(
        self,
        system,
        fov,
        matrix,
        *,
        readout_bandwidth_hz=250e3,
        oversampling=1.0,
        ro_axis="x",
        derate=True,
    ):
        fov_m, n = _validate_common(fov, matrix, oversampling, readout_bandwidth_hz)
        if derate:
            system = pp.apply_system_derates(system)
        raster = system.grad_raster_time
        kmax = n / (2.0 * fov_m)
        nominal = max(2, round(n * oversampling))
        divisor = int(getattr(system, "adc_samples_divisor", 0) or 1)
        n_adc = math.ceil(max(2, n * float(oversampling)) / divisor - 1e-12) * divisor
        dwell = _raster_dwell(system, readout_bandwidth_hz)
        if n_adc == nominal:
            target_duration = n_adc * dwell
            read_duration = pp.ceil_to_raster(
                max(target_duration, 2.0 * kmax / system.max_grad), raster
            )
            amplitude = 2.0 * kmax / read_duration
            adc = _make_adc(system, n_adc, read_duration)
            pre_area = rew_area = -kmax
        else:
            # Cover the original k-space diameter with the rounded-up sample
            # count. Dead time and gradient raster padding remain outside the
            # acquisition window but contribute to the gradient moment.
            dwell = max(
                dwell,
                pp.ceil_to_raster(
                    2.0 * kmax / (n_adc * system.max_grad), system.adc_raster_time
                ),
            )
            adc = pp.make_adc(
                num_samples=n_adc,
                dwell=dwell,
                delay=system.adc_dead_time,
                system=system,
            )
            read_duration = pp.ceil_to_raster(pp.calc_duration(adc), raster)
            amplitude = 2.0 * kmax / (n_adc * dwell)
            pre_area = -kmax - amplitude * adc.delay
            rew_area = -pre_area - amplitude * read_duration
        grad = pp.make_extended_trapezoid(
            channel=ro_axis,
            times=np.array([0.0, read_duration]),
            amplitudes=np.array([amplitude, amplitude]),
            system=system,
        )
        pre, _, _ = pp.make_extended_trapezoid_area(
            area=pre_area,
            channel=ro_axis,
            grad_start=0.0,
            grad_end=amplitude,
            system=system,
        )
        rew, _, _ = pp.make_extended_trapezoid_area(
            area=rew_area,
            channel=ro_axis,
            grad_start=amplitude,
            grad_end=0.0,
            system=system,
        )
        trajectory = pp.calc_radial_trajectory(fov_m, n, num_points=n_adc)
        super().__init__(
            system=system,
            gradients=(grad,),
            adc=adc,
            trajectory=trajectory,
            recommended_rotations=math.ceil(np.pi * n / 2.0),
            prewinders=(pre,),
            rewinders=(rew,),
            kind="full",
        )


class Spiral(NonCartesianGradient):
    """Constant-, variable- or dual-density spiral base interleaf.

    ``design_interleaves`` and the density parameters set the pitch as in
    :func:`pypulseqpp.calc_spiral_trajectory`; the caller may acquire any
    number of rotated copies. ``direction`` is ``"outward"`` (centre to edge,
    with rewinders), ``"inward"`` (edge to centre, with prewinders) or
    ``"in_out"`` (edge through centre to edge, with both). Each half of an
    ``"in_out"`` arm is designed for twice the interleaf counts, so one arm
    samples like two outward ones.

    The dwell is ``1 / readout_bandwidth_hz`` floored to the ADC raster, or one
    raster step where that is longer. Adjacent samples stay within
    ``1 / (oversampling * fov)`` of each other at that dwell: the arm is designed
    with its gradient amplitude capped at ``1 / (dwell * oversampling * fov)``
    (Hz/m), which slows only the stretches the time-optimal arm would play
    faster, rather than raising the bandwidth. The ADC fills the arm with
    whole samples.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    fov : float
        Isotropic field of view (m).
    matrix : int
        Isotropic matrix size.
    design_interleaves : int
        Interleaf count the pitch is designed for, not the number of arms
        acquired.
    direction : {'outward', 'inward', 'in_out'}, default='outward'
        Traversal, as above.
    density : {'constant', 'variable', 'dual'}, default='constant'
        Pitch constant, rising as a power of the radius, or changing between
        two plateaus by a logistic transition.
    inner_design_interleaves : float, default=None
        Local interleaf count at the centre; defaults to ``design_interleaves``.
    outer_design_interleaves : float, default=None
        Local interleaf count at the edge; defaults to twice the inner count
        for variable density, and is required for dual density.
    variable_density_power : float, default=2.0
        Exponent of the normalised radius, for variable density.
    transition_radius : float, default=0.5
        Normalised radius, in (0, 1), at which a dual-density spiral changes
        pitch.
    transition_speed : float, default=12.0
        Logistic rate per unit normalised radius of that change.
    num_points : int, default=1024
        Path samples given to the solver, not ADC samples.
    readout_bandwidth_hz : float, default=250000.0
        Requested ADC sampling rate ``1 / dwell`` (Hz).
    oversampling : float, default=1.0
        ADC oversampling; tightens the step limit.
    axes : tuple of str, default=('x', 'y')
        Channels of the path's two components.
    solver_oversampling : int, default=8
        Path-resampling factor of the time-optimal solver.
    derate : bool, default=True
        Apply :func:`pypulseqpp.apply_system_derates` first.

    Raises
    ------
    ValueError
        If ``direction`` is unknown, ``axes`` does not name two distinct
        channels, or a size is out of range.

    Examples
    --------
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> arm = design.Spiral(pp.Opts(), 0.22, 64, 8)
    >>> arm.axes, arm.has_prewinder, arm.has_rewinder
    (('x', 'y'), False, True)

    One arm and the waveform that traverses it. The amplitude climbs at the
    slew limit over the first turns and settles once a ceiling is reached:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import numpy as np
       import pypulseqpp as pp
       from pypulseqpp.sequences import Spiral

       arm = Spiral(pp.Opts(), 0.22, 64, 8)
       scale = 1e3 / arm.system.gamma
       figure, (path, waveform) = plt.subplots(1, 2, figsize=(8.4, 3.2))
       path.plot(arm.trajectory[:, 0], arm.trajectory[:, 1], lw=1.0)
       path.set_aspect("equal")
       path.set_xlabel("$k_x$ [1/m]")
       path.set_ylabel("$k_y$ [1/m]")
       for gradient in arm.gradients:
           waveform.plot(
               np.asarray(gradient.tt) * 1e3,
               np.asarray(gradient.waveform) * scale,
               lw=1.0,
               label=f"$G_{{{gradient.channel}}}$",
           )
       waveform.set_xlabel("time [ms]")
       waveform.set_ylabel("gradient amplitude [mT/m]")
       waveform.legend(frameon=False)
       figure.tight_layout()
       plt.show()
    """

    def __init__(
        self,
        system,
        fov,
        matrix,
        design_interleaves,
        *,
        direction="outward",
        density="constant",
        inner_design_interleaves=None,
        outer_design_interleaves=None,
        variable_density_power=2.0,
        transition_radius=0.5,
        transition_speed=12.0,
        num_points=1024,
        readout_bandwidth_hz=250e3,
        oversampling=1.0,
        axes=("x", "y"),
        solver_oversampling=8,
        derate=True,
    ):
        fov_m, n = _validate_common(fov, matrix, oversampling, readout_bandwidth_hz)
        design_interleaves = int(design_interleaves)
        if design_interleaves < 1:
            raise ValueError("design_interleaves must be >= 1")
        if direction not in _SPIRAL_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {_SPIRAL_DIRECTIONS}, got {direction!r}"
            )
        axes = tuple(axes)
        if (
            len(axes) != 2
            or len(set(axes)) != 2
            or any(axis not in _AXES for axis in axes)
        ):
            raise ValueError("axes must contain two distinct gradient channels")
        if derate:
            system = pp.apply_system_derates(system)

        factor = 2 if direction == "in_out" else 1
        k_step = 1.0 / (float(oversampling) * fov_m)
        dwell = _raster_dwell(system, readout_bandwidth_hz)
        path_out = pp.calc_spiral_trajectory(
            fov_m,
            n,
            factor * design_interleaves,
            density=density,
            inner_design_interleaves=(
                None
                if inner_design_interleaves is None
                else factor * inner_design_interleaves
            ),
            outer_design_interleaves=(
                None
                if outer_design_interleaves is None
                else factor * outer_design_interleaves
            ),
            variable_density_power=variable_density_power,
            transition_radius=transition_radius,
            transition_speed=transition_speed,
            num_points=num_points,
        )
        grad_out = traj2grad(
            path_out,
            system,
            oversampling=solver_oversampling,
            start_at_zero=True,
            end_at_zero=False,
            max_speed=k_step / dwell,
        )[:, :2]
        speed = float(np.max(np.linalg.norm(grad_out, axis=1)))
        stretch = max(1.0, speed * dwell / k_step)
        grad_out = _stretch_gradient(
            grad_out,
            stretch * grad_out.shape[0] * system.grad_raster_time,
            system.grad_raster_time,
        )
        out_area = np.sum(grad_out, axis=0) * system.grad_raster_time

        if direction == "outward":
            path = path_out
            gradient = grad_out
            pre_area, rew_area = None, -out_area
        elif direction == "inward":
            path = path_out[::-1]
            gradient = -grad_out[::-1]
            pre_area, rew_area = out_area, None
        else:
            path = np.concatenate((-path_out[:0:-1], path_out), axis=0)
            gradient = np.concatenate((grad_out[::-1], grad_out), axis=0)
            pre_area, rew_area = -out_area, -out_area

        first = gradient[0]
        last = gradient[-1]
        gradients = _make_grad_events(system, gradient, axes, first=first, last=last)

        def prewinding(limits):
            return (
                _moment_bridges(limits, pre_area, np.zeros(2), first, axes)
                if pre_area is not None
                else ()
            )

        def rewinding(limits):
            return (
                _moment_bridges(limits, rew_area, last, np.zeros(2), axes)
                if rew_area is not None
                else ()
            )

        bridges = _bridge_system(system, gradients, prewinding, rewinding)
        prewinders, rewinders = prewinding(bridges), rewinding(bridges)
        read_duration = gradient.shape[0] * system.grad_raster_time
        # Choose the dwell first, then fit whole samples into the arm: the arm's
        # duration is set by the limits, so a dwell derived from a fixed sample
        # count would not honour the requested bandwidth.
        dwell = _raster_dwell(
            system,
            readout_bandwidth_hz,
            k_speed=float(np.max(np.linalg.norm(gradient, axis=1))),
            k_step=k_step,
        )
        n_adc = _adc_samples(
            system,
            max(2, math.floor(_sampled_span(system, read_duration) / dwell + 1e-12)),
        )
        adc = pp.make_adc(
            num_samples=n_adc,
            dwell=dwell,
            delay=system.adc_dead_time,
            system=system,
        )
        super().__init__(
            system=system,
            gradients=gradients,
            adc=adc,
            trajectory=path,
            design_interleaves=design_interleaves,
            prewinders=prewinders,
            rewinders=rewinders,
            kind="spiral",
        )
        self.direction = direction
        self.density = density


class Rosette(NonCartesianGradient):
    """Multi-petal rosette base interleaf, starting and ending at k = 0.

    The readout needs neither a prewinder nor a rewinder. ``trajectory`` is
    the k-space at the ADC
    samples and ``design_trajectory`` the polyline the gradient was solved
    from; ``echo_spacing_s`` is the realised mean petal duration and
    ``requested_echo_spacing_s`` the request. The ADC takes the same number
    of samples in every petal, the total rounded down to
    ``system.adc_samples_divisor``.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits. Tighter limits lengthen the petals but not their reach.
    fov : float or array-like
        Isotropic field of view (m).
    matrix : int or array-like
        Isotropic matrix size.
    petals : int, default=5
        Centre-to-centre lobes within this one interleaf, not rotated shots.
    angular_frequency_ratio : float, default=3.0 / 5.0
        Angular over radial frequency: below one the petals are open, one is
        the circular limit, above one they wind more tightly.
    echo_spacing_s : float, default=None
        Mean centre-to-centre petal duration (s); ``None`` is the minimum the limits
        allow, and a longer value stretches the waveform uniformly.
    readout_bandwidth_hz : float, default=250000.0
        Requested ADC sampling rate ``1 / dwell`` (Hz).
    oversampling : float, default=1.0
        ADC oversampling; tightens the step limit.
    axes : tuple of str, default=('x', 'y')
        Channels of the path's two components.
    solver_oversampling : int, default=8
        Path-resampling factor of the time-optimal solver.
    derate : bool, default=True
        Apply :func:`pypulseqpp.apply_system_derates` to ``system`` first.

    Raises
    ------
    ValueError
        If ``echo_spacing_s`` is below the minimum the limits allow, or a
        parameter is out of range.

    Notes
    -----
    ``fov``: with ``matrix`` it sets ``kmax = matrix / (2 * fov)``, and it bounds the
    k-space step between adjacent ADC samples to ``1 / (oversampling * fov)``.

    ``echo_spacing_s``: the ramps at each end can make the first and last crossing
    intervals differ slightly from the mean.

    ``readout_bandwidth_hz``: the dwell is ``1 / readout_bandwidth_hz`` floored to the ADC raster,
    or one raster step where that is longer, and the gradient amplitude is capped at
    ``1 / (dwell * oversampling * fov)`` (Hz/m), which slows only the stretches that would
    exceed the step limit at that dwell.

    Examples
    --------
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> rosette = design.Rosette(pp.Opts(), 0.22, 64)
    >>> rosette.has_prewinder or rosette.has_rewinder
    False

    One interleaf and the waveform that traverses it. The path passes
    through the centre of k-space once per petal:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import numpy as np
       import pypulseqpp as pp
       from pypulseqpp.sequences import Rosette

       arm = Rosette(pp.Opts(), 0.22, 64)
       scale = 1e3 / arm.system.gamma
       figure, (path, waveform) = plt.subplots(1, 2, figsize=(8.4, 3.2))
       path.plot(arm.trajectory[:, 0], arm.trajectory[:, 1], lw=1.0)
       path.set_aspect("equal")
       path.set_xlabel("$k_x$ [1/m]")
       path.set_ylabel("$k_y$ [1/m]")
       for gradient in arm.gradients:
           waveform.plot(
               np.asarray(gradient.tt) * 1e3,
               np.asarray(gradient.waveform) * scale,
               lw=1.0,
               label=f"$G_{{{gradient.channel}}}$",
           )
       waveform.set_xlabel("time [ms]")
       waveform.set_ylabel("gradient amplitude [mT/m]")
       waveform.legend(frameon=False)
       figure.tight_layout()
       plt.show()
    """

    def __init__(
        self,
        system,
        fov,
        matrix,
        *,
        petals=5,
        angular_frequency_ratio=3.0 / 5.0,
        echo_spacing_s=None,
        readout_bandwidth_hz=250e3,
        oversampling=1.0,
        axes=("x", "y"),
        solver_oversampling=8,
        derate=True,
    ):
        fov_m, n = _validate_common(fov, matrix, oversampling, readout_bandwidth_hz)
        petals = int(petals)
        angular_frequency_ratio = float(angular_frequency_ratio)
        if (
            petals < 1
            or not math.isfinite(angular_frequency_ratio)
            or angular_frequency_ratio <= 0
        ):
            raise ValueError("petals and angular_frequency_ratio must be positive")
        if echo_spacing_s is not None:
            echo_spacing_s = float(echo_spacing_s)
            if not math.isfinite(echo_spacing_s) or echo_spacing_s <= 0:
                raise ValueError("echo_spacing_s must be positive")
        axes = tuple(axes)
        if (
            len(axes) != 2
            or len(set(axes)) != 2
            or any(axis not in _AXES for axis in axes)
        ):
            raise ValueError("axes must contain two distinct gradient channels")
        if derate:
            system = pp.apply_system_derates(system)
        k_step = 1.0 / (float(oversampling) * fov_m)
        path = pp.calc_rosette_trajectory(
            fov_m,
            n,
            petals=petals,
            angular_frequency_ratio=angular_frequency_ratio,
            num_points=2049,
        )
        gradient = traj2grad(
            path,
            system,
            oversampling=solver_oversampling,
            start_at_zero=True,
            end_at_zero=True,
            max_speed=k_step / _raster_dwell(system, readout_bandwidth_hz),
        )[:, :2]
        raster = float(system.grad_raster_time)
        min_read_duration = gradient.shape[0] * raster
        min_echo_spacing = min_read_duration / petals
        if echo_spacing_s is not None:
            requested_duration = petals * echo_spacing_s
            if requested_duration < min_read_duration - 1e-12:
                raise ValueError(
                    f"echo_spacing_s={echo_spacing_s:.9g} is shorter than the minimum feasible {min_echo_spacing:.9g} s"
                )
            gradient = _stretch_gradient(gradient, requested_duration, raster)

        # The sampled time-optimal solve can retain a small numerical zeroth
        # moment even though the ideal rosette ends at k=0.  Remove that
        # constant residual without changing slew or requiring a rewinder.
        gradient = gradient - np.mean(gradient, axis=0, keepdims=True)

        read_duration = gradient.shape[0] * raster
        # Choose the dwell first, on the ADC raster, then fit a whole number of
        # samples into every petal, so the ADC covers every petal even when the
        # gradient and ADC rasters differ.
        dwell = _raster_dwell(
            system,
            readout_bandwidth_hz,
            k_speed=float(np.max(np.linalg.norm(gradient, axis=1))),
            k_step=k_step,
        )
        samples_per_petal = max(
            1,
            math.floor(_sampled_span(system, read_duration) / petals / dwell + 1e-12),
        )
        n_adc = _adc_samples(system, petals * samples_per_petal)
        adc = pp.make_adc(
            num_samples=n_adc,
            dwell=dwell,
            delay=system.adc_dead_time,
            system=system,
        )
        acquired_trajectory = _sample_gradient_trajectory(gradient, raster, adc)
        gradients = _make_grad_events(
            system, gradient, axes, first=np.zeros(2), last=np.zeros(2)
        )
        super().__init__(
            system=system,
            gradients=gradients,
            adc=adc,
            trajectory=acquired_trajectory,
            kind="rosette",
        )
        self.design_trajectory = path
        self.petals = petals
        self.angular_frequency_ratio = angular_frequency_ratio
        self.samples_per_petal = samples_per_petal
        self.min_echo_spacing_s = min_echo_spacing
        self.echo_spacing_s = read_duration / petals
        self.requested_echo_spacing_s = echo_spacing_s
        self.requested_readout_bandwidth_hz = float(readout_bandwidth_hz)
        self.resolution_m = fov_m / n
