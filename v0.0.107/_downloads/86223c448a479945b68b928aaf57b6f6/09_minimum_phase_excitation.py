r"""
========================
Minimum-phase excitation
========================

Linear-phase slice-selective SLR pulses have symmetric RF energy deposition
in time. A minimum-phase design concentrates RF energy towards the end of
the waveform and has a nonlinear phase response. The effective RF centre is
therefore chosen near the end of the pulse to shorten the subsequent echo
time.

This Tour implements a minimum-phase RF module and compares its RF envelope,
slice profile, peak amplitude and minimum TE with a linear-phase excitation
of the same duration, slice thickness and flip angle.

**Learning objectives**

- Write an excitation module for a minimum-phase SLR design.
- Compare envelope, slice profile and peak :math:`B_1` with the linear-phase module.
- Read the shortest echo time each excitation reaches.

**Prerequisites:** lessons 1 and 10 of the :doc:`course </examples/course>`.
Lesson 10 writes a custom module, a T2 preparation, by subclassing
:class:`~pypulseqpp.sequences.RfModule`; this Tour uses the same interface.

The module concept, and the events a module publishes, are described in
:doc:`/explanations/sequence-modules`.
"""

# sphinx_gallery_start_ignore
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
warnings.filterwarnings("ignore", message="Specified RF delay")


def design_figure(designs, thickness_m):
    """Pulse envelopes beside the slice profiles they produce."""
    figure, (envelope_axis, profile_axis) = plt.subplots(
        1, 2, figsize=(PAGE_WIDTH, 3.4), layout="constrained"
    )
    for label, entry in designs.items():
        envelope_axis.plot(1e3 * entry["time"], entry["envelope"], lw=1.2, label=label)
        profile_axis.plot(1e3 * entry["position"], entry["profile"], lw=1.2)
    envelope_axis.set_xlabel("time (ms)")
    envelope_axis.set_ylabel("$|B_1|$ (Hz)")
    figure.legend(*envelope_axis.get_legend_handles_labels(), loc="outside right upper")
    profile_axis.axvspan(
        -0.5e3 * thickness_m,
        0.5e3 * thickness_m,
        color="0.5",
        alpha=0.15,
        lw=0,
        zorder=0,
    )
    profile_axis.set_xlim(-10, 10)
    profile_axis.set_xlabel("position (mm)")
    profile_axis.set_ylabel(r"$|M_{xy}|$, normalised")
    profile_axis.set_title("nominal slice in grey")
    return figure


# sphinx_gallery_end_ignore

# %%
# Excitation module
# -----------------
#
# The custom :class:`~pypulseqpp.sequences.RfModule` constructs ``self.seq``
# and assigns ``self.center``. Its
# :meth:`~pypulseqpp.sequences.RfModule.sim_rf` method simulates the RF pulse
# versus frequency offset.
#
# :func:`~pypulseqpp.make_slr_pulse` generates a minimum-phase pulse with
# ``filter_type="min"``. The ``center_pos`` parameter specifies the effective
# RF centre as a fraction of pulse duration and determines both the
# slice-rephasing area and the timing reference for TE. This example uses
# ``center_pos=1.0``.

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences


class MinimumPhaseExcitation(sequences.RfModule):
    """Slice-selective excitation whose energy is concentrated at its end.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    flip_angle_deg : float
        Nominal flip angle (degrees).
    thickness_m : float
        Slice thickness (m).
    duration_s : float, optional
        Pulse duration (s).
    time_bw_product : float, optional
        Time-bandwidth product of the SLR sequences.
    center_pos : float, optional
        Effective centre of the pulse, as a fraction of its duration.
    axis : {'z', 'x', 'y'}, optional
        Selection axis.

    Attributes
    ----------
    rf : RfEvent
        The pulse.
    gz : GradEvent
        Its selection gradient.
    gz_reph : GradEvent
        The rephaser that unwinds the selection played after the effective
        centre.
    selection_amplitude : float
        Selection gradient amplitude (Hz/m).
    slice_thickness : float
        Thickness the pulse and its selection gradient produce (m): the
        pulse's measured bandwidth over the gradient amplitude.
    """

    def init_module(
        self,
        system: pp.Opts,
        flip_angle_deg: float,
        thickness_m: float,
        duration_s: float = 3e-3,
        *,
        time_bw_product: float = 4.0,
        center_pos: float = 1.0,
        axis: str = "z",
    ) -> None:
        rf, gz, gz_reph = pp.make_slr_pulse(
            np.deg2rad(flip_angle_deg),
            duration=duration_s,
            slice_thickness=thickness_m,
            time_bw_product=time_bw_product,
            filter_type="min",
            center_pos=center_pos,
            return_gz=True,
            use="excitation",
            system=system,
        )
        gz.channel = axis
        gz_reph.channel = axis

        self.seq = pp.Sequence(system)
        self.seq.add_block(rf, gz)
        self.seq.add_block(gz_reph)

        self.center = float(rf.delay) + float(rf.center)
        self.selection_amplitude = float(gz.amplitude)
        self.slice_thickness = float(pp.calc_rf_bandwidth(rf) / abs(gz.amplitude))


# %%
# Linear and minimum phase
# ------------------------
#
# Both modules use the same nominal pulse duration, flip angle and slice
# thickness. Compare the effective RF centre times and slice-rephasing
# gradient areas.

system = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=20e-6,
    adc_raster_time=2e-6,
    block_duration_raster=20e-6,
    rf_dead_time=100e-6,
    rf_ringdown_time=30e-6,
    adc_dead_time=10e-6,
)

FLIP_ANGLE_DEG = 20.0
THICKNESS_M = 5e-3
DURATION_S = 3e-3

minimum_phase = MinimumPhaseExcitation(system, FLIP_ANGLE_DEG, THICKNESS_M, DURATION_S)
linear_phase = sequences.SpatialSelectiveExcitation(
    system, FLIP_ANGLE_DEG, THICKNESS_M, DURATION_S
)

print("events:", ", ".join(sorted(vars(minimum_phase.events))))
for name, module in (("linear", linear_phase), ("minimum", minimum_phase)):
    print(
        f"{name}-phase: center at {module.center * 1e3:.3f} ms of "
        f"{module.duration * 1e3:.3f} ms, rephaser area "
        f"{module.gz_reph.area:.1f} 1/m"
    )

# %%
# The rephaser compensates for the slice-selection moment following the
# specified RF centre. With ``center_pos=1.0``, only the selection gradient
# fall ramp contributes to that moment.
#
# Pulse envelope and slice profile
# --------------------------------
#
# The slice profile is obtained by dividing the simulated frequency offsets
# by the selection gradient amplitude (Hz/m). The minimum-phase design
# concentrates amplitude near the end of the RF pulse; its peak amplitude is
# greater than the linear-phase design's.

designs = {}
for name, module in (("linear phase", linear_phase), ("minimum phase", minimum_phase)):
    _, mz_xy, frequency = module.sim_rf()[:3]
    designs[name] = {
        "time": module.rf.t,
        "envelope": np.abs(module.rf.signal),
        "position": frequency / module.selection_amplitude,
        "profile": np.abs(mz_xy) / np.abs(mz_xy).max(),
    }
    print(
        f"{name}: peak B1 {np.abs(module.rf.signal).max():.0f} Hz, "
        f"slice {module.slice_thickness * 1e3:.2f} mm"
    )

# sphinx_gallery_start_ignore
design_figure(designs, THICKNESS_M)
# sphinx_gallery_end_ignore

# %%
# Echo time
# ---------
#
# The same Cartesian readout follows both excitations, so the TE difference
# reflects the RF centre and required slice rephasing. Setting ``te=None``
# and ``tr=None`` selects the minimum feasible echo and repetition times.

readouts = {
    name: sequences.LineReadout2D(
        system,
        module.rf,
        module.gz,
        module.gz_reph,
        fov=(220e-3, 220e-3),
        matrix=(192, 192),
        te=None,
        tr=None,
    )
    for name, module in (
        ("linear phase", linear_phase),
        ("minimum phase", minimum_phase),
    )
}
for name, readout in readouts.items():
    print(
        f"{name}: shortest TE {readout.echo_time * 1e3:.3f} ms, "
        f"repetition {readout.duration * 1e3:.3f} ms"
    )

# %%
# Sequence diagram of one minimum-phase excitation and readout.

seq = pp.Sequence(system=system)
for block in readouts["minimum phase"].blocks:
    seq.add_block(*block)
seq.paper_plot(tr=1)

# %%
# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a pypulseqpp RfModule MinimumPhaseExcitation(system,
#    flip_angle_deg, thickness_m, duration_s=3e-3, time_bw_product=4,
#    center_pos=1.0, axis="z") that designs its pulse with
#    make_slr_pulse(filter_type="min", center_pos=center_pos,
#    return_gz=True, use="excitation"), plays the pulse with its
#    selection gradient and then the rephaser, sets center to the
#    effective RF centre, and reports the slice thickness from the
#    pulse bandwidth over the selection amplitude. For 40 mT/m and
#    150 T/m/s, 20 degrees, 5 mm and 3 ms, compare it with
#    sequences.SpatialSelectiveExcitation: the envelope, the simulated
#    slice profile against position, the peak B1, and the shortest echo
#    time of a 192x192 LineReadout2D (te=None, tr=None) behind each.
