"""T2 and joint T1/T2 preparation with longitudinal magnetisation storage."""

from __future__ import annotations

__all__ = ["T1T2Preparation", "T2Preparation"]

import numpy as np

import pypulseqpp as pp

from .._excitation._base import RfModule, adiabatic_fitted, held_sweep, rf_reference
from ._common import spoiler_gradients

_FINAL_TIPS = ("up", "down")


class T2Preparation(RfModule):
    """Adiabatic T2 preparation with tip-down, refocusing and storage pulses.

    Pairs of adiabatic refocusing pulses cancel their B1-dependent phases. The storage
    pulse is the time-reversed, conjugated tip-down half passage. If the peak RF
    amplitude of a half passage or refocusing pulse exceeds
    :data:`~pypulseqpp.MAX_B1_DERATE` times ``system.max_b1``, the duration increases at
    fixed adiabaticity and swept bandwidth, up to ``ADIABATIC_MAX_STRETCH`` (2) times
    the requested duration. Further amplitude reductions are obtained by lowering
    adiabaticity at that duration, subject to a minimum of ``ADIABATICITY_FLOOR`` (0.75)
    times the requested ``adiabaticity``.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    echo_time_s : float
        Preparation echo time (s), from the centre of the tip-down pulse to
        that of the storing pulse.
    final_tip : {'up', 'down'}, default='up'
        Store on ``+z`` (pure T2 weighting) or ``-z``, which starts a T1
        recovery as well -- see :class:`T1T2Preparation`.
    n_refocus : int, default=2
        Adiabatic refocusing pulses, spaced evenly through the echo time; even
        and at least 2.
    half_passage_duration_s : float, default=0.004
        Duration of each half passage (s) while it fits the system's peak B1.
    refocusing_duration_s : float, default=0.01024
        Duration of each refocusing pulse (s) while it fits the system's peak
        B1.
    adiabaticity : float, default=8
        Sweep-rate margin over the adiabatic condition, of every pulse, while
        it fits the system's peak B1.
    dwell_s : float, default=1e-05
        RF raster (s).
    spoiling_cycles : float, default=4.0
        Cycles of dephasing of the closing spoiler on each axis across
        ``voxel_size_m``. Zero omits the spoiler block.
    voxel_size_m : float, default=0.001
        Reference length for the dephasing phase accrual (m).
    labels : sequence of str, default=None
        Labels initialised to 0 in the first RF block, for per-shot updates by the
        caller.

    Attributes
    ----------
    rf_prep : RfEvent
        Tip-down half-passage RF event.
    rf_ref : RfEvent
        Refocusing RF event shared by all refocusing pulses.
    rf_store : RfEvent
        Reverse half passage for longitudinal storage of the surviving transverse
        magnetisation.
    half_passage_duration, refocusing_duration : float
        Durations the half passages and the refocusing pulse were designed at
        (s): the requested ones, or longer under the system's peak B1.
    half_passage_adiabaticity, refocusing_adiabaticity : float
        Adiabaticities they were designed at: ``adiabaticity``, or lower under
        the system's peak B1.
    wait_first, wait_inner, wait_last : DelayEvent
        The gaps before the first refocusing pulse, between refocusing
        pulses, and before ``rf_store``. Each is absent when its gap is zero.
    gx_spoil, gy_spoil, gz_spoil : GradEvent
        Spoiler gradient of each axis; absent when ``spoiling_cycles`` is zero.
    prep_labels : LabelSetEvent or list of LabelSetEvent
        One per name in ``labels``.
    echo_time : float
        Achieved preparation echo time (s), after rounding the gaps to the
        block raster.

    Raises
    ------
    ValueError
        If ``final_tip`` is not ``'up'`` or ``'down'``, ``n_refocus`` is not a
        positive even number, a size is out of range, the echo time is
        shorter than the pulses themselves, or a pulse cannot fit the system's
        peak B1.

    Examples
    --------
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> prep = design.T2Preparation(pp.Opts(), 50e-3)
    >>> round(prep.echo_time * 1e3, 2)
    49.99

    Tip-down, two refocusing pulses and storage. Over the band the
    refocusing pulses cover, the module returns the magnetisation to ``+z``;
    what it lost on the way is the T2 weighting:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import pypulseqpp as pp
       from pypulseqpp.plot import plot_rf
       from pypulseqpp.sequences import T2Preparation

       module = T2Preparation(pp.Opts(), 40e-3)
       module.seq.paper_plot()
       plot_rf(module, whole=True, extent=600, plot_now=False)
       plt.show()
    """

    def init_module(
        self,
        system: pp.Opts,
        echo_time_s: float,
        *,
        final_tip: str = "up",
        n_refocus: int = 2,
        half_passage_duration_s: float = 4e-3,
        refocusing_duration_s: float = 10.24e-3,
        adiabaticity: float = 8,
        dwell_s: float = 10e-6,
        spoiling_cycles: float = 4.0,
        voxel_size_m: float = 1e-3,
        labels: tuple[str, ...] | None = None,
    ) -> None:
        if final_tip not in _FINAL_TIPS:
            raise ValueError(
                f"final_tip must be one of {_FINAL_TIPS}, got {final_tip!r}"
            )
        n_refocus = int(n_refocus)
        if n_refocus < 2 or n_refocus % 2:
            raise ValueError(
                "n_refocus must be a positive even number: an adiabatic full passage leaves "
                "a transmit-dependent phase that only a second one undoes"
            )
        if echo_time_s <= 0:
            raise ValueError("echo_time_s must be positive")
        if spoiling_cycles < 0:
            raise ValueError("spoiling_cycles must be >= 0")
        if voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be positive")

        def half_passages(duration: float, margin: float):
            return pp.make_half_passages(
                duration,
                adiabaticity=margin,
                dwell=dwell_s,
                system=system,
                **held_sweep("hypsec", duration / half_passage_duration_s),
            )

        def refocusing(duration: float, margin: float):
            return pp.make_adiabatic_pulse(
                pulse_type="hypsec",
                duration=duration,
                dwell=dwell_s,
                adiabaticity=margin,
                system=system,
                use="refocusing",
                **held_sweep("hypsec", duration / refocusing_duration_s),
            )

        (
            self.half_passage_duration,
            self.half_passage_adiabaticity,
            (rf_prep, rf_store),
        ) = adiabatic_fitted(
            system, half_passage_duration_s, adiabaticity, half_passages
        )
        self.refocusing_duration, self.refocusing_adiabaticity, rf_ref = (
            adiabatic_fitted(system, refocusing_duration_s, adiabaticity, refocusing)
        )

        # With the refocusing pulses paired, the transverse phase arrives back
        # where the tip-down left it, so the storing pulse needs no phase of its
        # own -- except the half turn that stores on -z instead of +z.
        if final_tip == "down":
            rf_store.phase_offset += np.pi

        # The echo time runs centre to centre, and the refocusing pulses sit at
        # the centre of each of the n equal intervals it is cut into.
        interval = echo_time_s / n_refocus
        lead = pp.calc_duration(rf_prep) - pp.calc_rf_center(rf_prep)[0]
        centre_ref = pp.calc_rf_center(rf_ref)[0]
        span_ref = pp.calc_duration(rf_ref)
        trail = pp.calc_rf_center(rf_store)[0]

        first_gap = pp.round_to_raster(
            0.5 * interval - lead - centre_ref, system.block_duration_raster
        )
        inner_gap = pp.round_to_raster(
            interval - span_ref, system.block_duration_raster
        )
        last_gap = pp.round_to_raster(
            0.5 * interval - (span_ref - centre_ref) - trail,
            system.block_duration_raster,
        )
        if min(first_gap, inner_gap, last_gap) < -1e-12:
            shortest = lead + n_refocus * span_ref + trail
            raise ValueError(
                f"the requested preparation echo time of {echo_time_s * 1e3:.3f} ms is "
                f"shorter than the {shortest * 1e3:.3f} ms its pulses already occupy"
            )

        gx_spoil, gy_spoil, gz_spoil = (
            spoiler_gradients(system, spoiling_cycles, voxel_size_m)
            if spoiling_cycles
            else (None, None, None)
        )
        prep_labels = [
            pp.make_label(type="SET", label=name, value=0) for name in labels or ()
        ]

        wait_first = pp.make_delay(first_gap) if first_gap else None
        wait_inner = pp.make_delay(inner_gap) if inner_gap else None
        wait_last = pp.make_delay(last_gap) if last_gap else None

        self.seq = pp.Sequence(system)
        self.seq.add_block(rf_prep, *prep_labels)
        for index in range(n_refocus):
            _wait = wait_first if index == 0 else wait_inner
            if _wait is not None:
                self.seq.add_block(_wait)
            self.seq.add_block(rf_ref)
        if wait_last is not None:
            self.seq.add_block(wait_last)

        # Read off the sequence rather than re-summed from the parts: the
        # blocks have been rounded onto the block raster by now, and the echo
        # time is where the pulses ended up, not where they were asked for.
        store_start = self.seq.duration()[0]
        self.seq.add_block(rf_store)
        if spoiling_cycles:
            self.seq.add_block(gx_spoil, gy_spoil, gz_spoil)

        self.center = rf_reference(rf_prep)
        self.echo_time = store_start + rf_reference(rf_store) - self.center
        self.final_tip = final_tip


class T1T2Preparation(T2Preparation):
    """T2 preparation with storage on -z to initiate T1 recovery.

    ``final_tip`` is fixed to ``'down'``; passing it raises ``ValueError``.
    The module contains no recovery delay; the caller adds it.

    Examples
    --------
    >>> import pypulseqpp.sequences as design
    >>> import pypulseqpp as pp
    >>> prep = design.T1T2Preparation(pp.Opts(), 50e-3)
    >>> prep.final_tip
    'down'

    The same module storing on ``-z``, so the readout that follows samples
    an inversion recovery as well as a T2 decay:

    .. plot::
       :include-source: false

       import matplotlib.pyplot as plt
       import pypulseqpp as pp
       from pypulseqpp.plot import plot_rf
       from pypulseqpp.sequences import T1T2Preparation

       module = T1T2Preparation(pp.Opts(), 40e-3)
       module.seq.paper_plot()
       plot_rf(module, whole=True, extent=600, plot_now=False)
       plt.show()
    """

    def init_module(self, system: pp.Opts, echo_time_s: float, **kwargs) -> None:
        if "final_tip" in kwargs:
            raise ValueError(
                "T1T2Preparation is the final_tip='down' case; use T2Preparation to choose"
            )
        super().init_module(system, echo_time_s, final_tip="down", **kwargs)
