r"""
=============================
7. Hardware and safety checks
=============================

Timing checks establish whether event timing satisfies the configured
rasters and dead times. They do not determine the acceptability of a
sequence on a scanner. The full sequence also requires gradient
amplitude, slew-rate and continuity checks, peripheral nerve stimulation
estimates, mechanical-resonance checks and SAR estimates. The lesson
applies these checks to the radial MPRAGE.
A passing check does not establish that a sequence is safe to run on a
scanner or on a subject. The PNS, mechanical-resonance and SAR models used
here are synthetic demonstrations. Scanner-specific checks and hardware
monitoring are separate.

**Learning objectives**

- Check gradient amplitude, slew rate and continuity on the played
  (rotated) waveforms.
- Compute the peripheral nerve stimulation response, see where it peaks, and
  bring it under the threshold through ``system``.
- Compare the gradient spectrum with the coil's forbidden bands.
- Estimate SAR with a set of virtual observation points.

Previous: :doc:`06_radial_mprage`. Next: :doc:`08_sequence_functions`, where
your MPRAGE becomes a function of its protocol.
"""

# sphinx_gallery_start_ignore
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import MUTED, SERIES

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
warnings.filterwarnings("ignore", message="Specified RF delay")


def summary(rows):
    """Print a check, its verdict and the reading it turned on."""
    for name, ok, reading in rows:
        print(f"{name:30} {'pass' if ok else 'FAIL':6} {reading}")


# sphinx_gallery_end_ignore

# %%
# Test sequence
# -------------
#
# The MPRAGE you built in lesson 6 is the shipped
# :func:`~pypulseqpp.sequences.mprage_stack_of_stars3D_sequence`. You call it
# with your scanner and your protocol: 220 mm and 128 in-plane, 16 partitions
# over 80 mm, 9 degrees, TI 900 ms, one inversion every 3 s. ``ry=3`` plays
# every third spoke of the 202 a fully sampled plane needs, which keeps the
# checks below quick. How a shipped sequence takes its protocol is the
# subject of the next lesson.
import pypulseqpp as pp
from pypulseqpp import safety, sequences

system = pp.Opts(
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=200.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
protocol = {
    "fov": 220e-3,
    "n": 128,
    "fov_z": 80e-3,
    "n_z": 16,
    "ry": 3,
    "ti": 0.9,
    "tr": 3.0,
    "flip_angle_deg": 9.0,
    "n_dummy": 0,
}
seq = sequences.mprage_stack_of_stars3D_sequence(system, **protocol)
ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

# %%
# Gradient amplitude, slew rate, continuity
# -----------------------------------------
#
# Rotation extensions determine the logical gradient waveform on each
# axis. The checks compare the largest per-axis amplitude and slew-rate
# magnitudes with the supplied limits; the largest simultaneous vector
# magnitudes are reported separately. A vector peak is not the norm of
# independently attained per-axis peaks. Boundary continuity is assessed
# separately from within-block slew rate.
grad_ok, grad = safety.check_max_grad(seq)
slew_ok, slew = safety.check_max_slew(seq)
cont_ok, cont = safety.check_grad_continuity(seq)

mT_per_m = 1e3 / system.gamma
print(
    f"amplitude: largest {grad.per_axis.value * mT_per_m:.1f} mT/m on "
    f"{grad.per_axis.axis}, vector {grad.vector.value * mT_per_m:.1f} mT/m, "
    f"limit {grad.limit * mT_per_m:.0f} mT/m"
)
print(
    f"slew rate: largest {slew.per_axis.value / system.gamma:.0f} T/m/s, "
    f"limit {slew.limit / system.gamma:.0f} T/m/s"
)
print(f"continuity: {len(cont.discontinuities)} jumps")

# %%
# Peripheral nerve stimulation
# ----------------------------
#
# A switching gradient induces an electric field in the body, which can
# stimulate peripheral nerves. The nerve model turns the slew rate on each
# axis into a response, as a fraction of the stimulation threshold; the axes
# are combined as a root sum of squares, and the check passes while the
# combined response stays below 1.
#
# The model here is a *chronaxie* model with three textbook coefficients. A
# scanner supplies its own model, which you read from its file.
model = safety.ChronaxieModel(chronaxie=334e-6, rheobase=23.4, alpha=0.333)
pns_ok, pns = safety.check_pns(seq, model, trace=True)
print(
    f"peak {pns.peak.value:.2f} of threshold at {pns.peak.time:.3f} s, "
    f"in block {pns.peak.block}"
)

# %%
# Under the synthetic model, the initial peak exceeds the threshold.
# The response depends on the switching pattern, including the partition
# rewinder followed by the fixed z spoiler. Compare the estimate at the
# initial slew-rate ceiling with a second design at 150 T/m/s. The lower
# ceiling lengthens the gradient ramps; the recovery delay is recalculated
# so the inversion-to-inversion TR stays fixed if the train fits.
system = pp.cap_system(system, max_slew=150.0)
seq = sequences.mprage_stack_of_stars3D_sequence(system, **protocol)
pns_ok, pns = safety.check_pns(seq, model, trace=True)
print(
    f"peak {pns.peak.value:.2f} of threshold at {pns.peak.time:.3f} s, "
    f"scan time {seq.duration()[0]:.1f} s"
)

# %%
# With ``trace=True`` the check also returns the response over time, so you
# can see where the peak comes from. The figure shows the spokes around it.

# sphinx_gallery_start_ignore
window = (pns.time > pns.peak.time - 10e-3) & (pns.time < pns.peak.time + 10e-3)
figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.0), layout="constrained")
for i, entry in enumerate(pns.axes):
    axis.plot(
        1e3 * pns.time[window],
        entry.response[window],
        lw=0.9,
        color=SERIES[i],
        label=f"$G_{entry.axis}$",
    )
axis.plot(
    1e3 * pns.time[window],
    pns.response[window],
    lw=1.6,
    color=MUTED,
    label="combined",
)
axis.axhline(1.0, color=SERIES[3], ls="--", lw=1.0, label="threshold")
axis.set_xlabel("time (ms)")
axis.set_ylabel("fraction of threshold")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# With the lower slew ceiling the peak response decreases from about 1.25
# to 1.08 of the synthetic threshold. This still fails the check. The
# remaining checks use this redesign to illustrate evaluation, not to
# establish safety.
#
# Mechanical resonance
# --------------------
#
# A gradient coil is a mechanical structure, and it has resonances: frequency
# bands where a gradient waveform makes it vibrate strongly. Scanners forbid
# those bands, each with a tolerance on the gradient amplitude it may carry.
#
# In this example the coil has two, 550 to 650 Hz at 6 mT/m and 1100 to 1300 Hz at
# 4 mT/m. The check computes the spectrum of the gradients in windows of 50 ms
# along the scan, and counts the windows where a band exceeds its tolerance:
bands = [
    safety.ForbiddenBand(axis=None, f_min=550.0, f_max=650.0, tolerance=6.0),
    safety.ForbiddenBand(axis=None, f_min=1100.0, f_max=1300.0, tolerance=4.0),
]
mech_ok, mech = safety.check_mech_resonance(seq, bands, window_width=50e-3)
for band in mech.bands:
    print(
        f"{band.peak:.1f} mT/m at {band.frequency:.0f} Hz, "
        f"{band.violations} windows over the tolerance"
    )

# %%
# The spectrum of the window where the first band peaks:

# sphinx_gallery_start_ignore
spectrum = safety.mech_resonance_spectrum(
    seq, window=mech.bands[0].window, window_width=50e-3
)
figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.0), layout="constrained")
axis.plot(
    spectrum.frequency,
    abs(spectrum.amplitude).max(axis=0),
    lw=1.0,
    color=SERIES[0],
    label="largest axis",
)
for i, entry in enumerate(bands):
    axis.axvspan(
        entry.f_min,
        entry.f_max,
        color=SERIES[3],
        alpha=0.15,
        lw=0,
        label="forbidden band" if i == 0 else None,
    )
    axis.hlines(entry.tolerance, entry.f_min, entry.f_max, color=SERIES[3], ls="--")
axis.set_xlim(0, 2000)
axis.set_xlabel("frequency (Hz)")
axis.set_ylabel("amplitude (mT/m)")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Each spoke points in a different direction, so the train does not repeat
# the same waveform on any one axis, and its energy is spread over the
# spectrum rather than concentrated in a few lines. A Cartesian or EPI train
# repeats the same gradients every TR or every echo, and its spectrum is a
# spectrum with components at the repetition frequency and its harmonics.
# Changing the echo spacing can shift those components relative to forbidden
# bands; the redesigned waveform must still be checked.
#
# Specific absorption rate
# ------------------------
#
# The RF pulses deposit power in the subject, measured as the specific
# absorption rate, in W/kg. The check uses *virtual observation points*
# (VOPs), a compressed model of the local SAR of a coil, and averages the
# power over the sequence's repeating unit. The inversion pulse dominates it:
# 10 ms of adiabatic sweep, against the 9 degree excitations.
#
# :func:`~pypulseqpp.safety.example_vops` is a **synthetic** model: it has the
# shape of a real one, and its numbers mean nothing about any coil or any
# subject. A real one is read from a file with
# :func:`~pypulseqpp.safety.read_vops`.
demonstration = safety.example_vops()
sar_ok, sar = safety.check_sar(
    seq,
    demonstration.model,
    drive_per_hz=demonstration.drive_per_hz,
    default_shim=demonstration.cp_shim,
)
print(
    f"local {sar.worst_local.sar:.2f} W/kg (limit {sar.local_limit}), "
    f"global {sar.worst_global.sar:.2f} W/kg (limit {sar.global_limit})"
)

# %%
# Check summary
# -------------

# sphinx_gallery_start_ignore
ok, errors = seq.check_timing()
grad_ok, grad = safety.check_max_grad(seq)
slew_ok, slew = safety.check_max_slew(seq)
cont_ok, cont = safety.check_grad_continuity(seq)
summary(
    [
        ("timing", ok, f"{len(errors)} errors"),
        ("gradient amplitude", grad_ok, f"{grad.per_axis.value * mT_per_m:.1f} mT/m"),
        ("slew rate", slew_ok, f"{slew.per_axis.value / system.gamma:.0f} T/m/s"),
        ("gradient continuity", cont_ok, f"{len(cont.discontinuities)} jumps"),
        ("nerve stimulation", pns_ok, f"{pns.peak.value:.2f} of threshold"),
        (
            "mechanical resonance",
            mech_ok,
            f"{sum(b.violations for b in mech.bands)} windows over",
        ),
        ("SAR", sar_ok, f"{sar.worst_local.sar:.2f} W/kg local"),
    ]
)
# sphinx_gallery_end_ignore

# %%
# How each model works is explained in :doc:`/explanations/safety-checks`.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Run pypulseqpp's checks on mprage_stack_of_stars3D_sequence (220 mm,
#    128 matrix, 16 partitions over 80 mm, ry=3, TI 900 ms, TR 3 s, 9
#    degrees) with the lesson-1 system (50 mT/m, 200 T/m/s): check_timing,
#    check_max_grad,
#    check_max_slew, check_grad_continuity, check_pns with a chronaxie model
#    (334 us, 23.4 T/s, 0.333), comparing 200 and 150 T/m/s slew-rate ceilings, check_mech_resonance against 550-650 Hz at
#    6 mT/m and 1100-1300 Hz at 4 mT/m in 50 ms windows, and check_sar with
#    example_vops. Plot the gradient spectrum against the bands, and print
#    every verdict.
