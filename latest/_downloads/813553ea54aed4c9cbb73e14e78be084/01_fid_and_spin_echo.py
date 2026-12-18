r"""
=================
FID and spin echo
=================

This Tour compares a non-selective free induction decay (FID) acquisition
with a spin echo. A Bloch simulation relates the excitation flip angle to
transverse magnetisation. A refocusing pulse and crusher gradients are then
added to form a spin echo. The example determines the echo time from RF
pulse centres and ADC sampling times, and examines how crusher area
constrains the minimum echo time.

**Learning objectives**

- Build an FID acquisition and check its flip angle with a Bloch simulation.
- Time a spin echo from pulse centres, not block edges.
- Find how the crushers set the shortest echo time.

**Prerequisites:** lesson 1 of the :doc:`course </examples/course>`.

The representation these objects belong to is described in
:doc:`/explanations/pulseq-file`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Free induction decay
# --------------------
#
# A non-selective FID acquisition requires an excitation pulse and an ADC
# event. The system specifies the gradient amplitude and slew-rate limits, RF
# and ADC dead times, and event rasters. See :doc:`lesson 1 </generated/gallery/01-course/01_first_gradient_echo>`. This example uses 2
# µs RF and ADC rasters and 20 µs gradient and block-duration rasters.
import numpy as np

import pypulseqpp as pp

system = pp.Opts(
    max_grad=32.0,
    grad_unit="mT/m",
    max_slew=130.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=20e-6,
    adc_raster_time=2e-6,
    block_duration_raster=20e-6,
    rf_dead_time=100e-6,
    rf_ringdown_time=20e-6,
    adc_dead_time=10e-6,
)

# %%
# A block pulse has constant RF amplitude; the duration here is 200 µs. Four
# flip angles (10°, 30°, 60° and 90°) determine the corresponding RF
# amplitudes. The RF delay accounts for the specified RF dead time.
# ``use="excitation"`` identifies the excitation for the interpreter and
# k-space analysis.
FLIP_ANGLES_DEG = (10.0, 30.0, 60.0, 90.0)

pulses = [
    pp.make_block_pulse(
        flip_angle=np.deg2rad(flip_angle),
        duration=200e-6,
        delay=system.rf_dead_time,
        system=system,
        use="excitation",
    )
    for flip_angle in FLIP_ANGLES_DEG
]

# %%
# The ADC event specifies 8192 samples with a requested dwell time of 32 µs.
# The receiver bandwidth is the reciprocal of the dwell time.
# :func:`~pypulseqpp.calc_adc_timing` chooses an ADC-raster dwell for which
# the acquisition duration is a multiple of the gradient raster.
dwell, acquisition = pp.calc_adc_timing(
    8192,
    32e-6,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
)
adc = pp.make_adc(
    num_samples=8192, dwell=dwell, delay=system.adc_dead_time, system=system
)

print(
    f"dwell {dwell * 1e6:.0f} us, receiver bandwidth {1e-3 / dwell:.1f} kHz, "
    f"acquisition {acquisition * 1e3:.1f} ms"
)

# %%
# Each repetition comprises the RF block and the ADC block. The latter is
# extended to 500 ms with a delay event; repetition duration includes the RF
# block as well.
seq = pp.Sequence(system=system)
for pulse in pulses:
    seq.add_block(pulse)
    seq.add_block(adc, pp.make_delay(500e-3))

ok, errors = seq.check_timing()
print(f"timing {ok}, {seq.num_blocks} blocks, {seq.duration()[0]:.2f} s")

# %%
# The solid trace of the diagram is the first repetition; the shaded traces are
# the other three, which differ only in the pulse amplitude.
seq.paper_plot()

# %%
# Flip angle
# ----------
#
# :func:`~pypulseqpp.sim_rf` simulates each stored RF event using the Bloch
# equations. For an on-resonance spin initially at equilibrium, the
# normalised transverse magnetisation after a block pulse of flip angle
# :math:`\alpha` is :math:`|M_{xy}| = \sin\alpha` for these angles:
on_resonance = []
for pulse in pulses:
    mxy, frequency = pp.sim_rf(pulse)[1:3]
    on_resonance.append(abs(mxy[np.argmin(abs(frequency))]))

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.7, 3.0), layout="constrained")
angles = np.linspace(0.0, 95.0, 200)
axis.plot(angles, np.sin(np.deg2rad(angles)), lw=1.2, label=r"$\sin\alpha$")
axis.plot(FLIP_ANGLES_DEG, on_resonance, "o", ms=6, label="simulated")
axis.set_xlabel("flip angle (degrees)")
axis.set_ylabel("$|M_{xy}|$")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The four simulated values agree with the analytical sine dependence.

# %%
# Spin echo
# ---------
#
# Static off-resonance causes transverse spins to accumulate different phases
# after excitation; the FID therefore decays with :math:`T_2^*`, which can be
# shorter than :math:`T_2`. An ideal 180° refocusing pulse applied at
# :math:`\mathrm{TE}/2` reverses the relative phase evolution from static
# off-resonance. The spins rephase at :math:`\mathrm{TE}`, where the
# acquisition is centred.
#
# The refocusing pulse has twice the amplitude of the 90° excitation at the
# same duration. Its ``use`` tag identifies refocusing for the interpreter
# and k-space analysis.
ECHO_TIME = 24e-3
VOXEL = 5e-3
CRUSHER_CYCLES = 4.0

excitation = pp.make_block_pulse(
    flip_angle=np.pi / 2,
    duration=200e-6,
    delay=system.rf_dead_time,
    system=system,
    use="excitation",
)
refocusing = pp.make_block_pulse(
    flip_angle=np.pi,
    duration=200e-6,
    delay=system.rf_dead_time,
    system=system,
    use="refocusing",
)

print(
    f"peak B1: excitation {abs(excitation.signal).max():.0f} Hz, "
    f"refocusing {abs(refocusing.signal).max():.0f} Hz"
)

# %%
# Crusher gradients
# -----------------
#
# Imperfect refocusing generates unwanted transverse coherence. Two crusher
# gradients of equal area and polarity surround the refocusing pulse. Their
# gradient moments cancel for the refocused pathway; unwanted pathways
# experience residual spatial phase dispersion.
#
# A gradient area :math:`A` (1/m) produces :math:`A\,\Delta x` cycles of
# phase dispersion across a voxel of width :math:`\Delta x` (m).
# :func:`~pypulseqpp.make_crusher` designs the minimum-duration gradient for
# the specified area within the gradient amplitude and slew-rate limits.
crusher = pp.make_crusher(CRUSHER_CYCLES, VOXEL, channel="z", system=system)[0]

print(
    f"crusher: {1e3 * pp.calc_duration(crusher):.2f} ms for "
    f"{CRUSHER_CYCLES:.0f} cycles across {1e3 * VOXEL:.0f} mm"
)

# %%
# Echo timing
# -----------
#
# TE is measured from the excitation RF centre to the echo. The two delays
# compensate for the RF and crusher block durations and position the
# refocusing pulse at TE/2 and the ADC midpoint at TE.
# :func:`~pypulseqpp.round_to_raster` quantises each delay to the nearest
# block-duration raster period. The rasters are described in
# :doc:`/explanations/pulseq-file`.
SAMPLES = 512

dwell, acquisition = pp.calc_adc_timing(
    SAMPLES,
    20e-6,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
)
adc = pp.make_adc(
    num_samples=SAMPLES, dwell=dwell, delay=system.adc_dead_time, system=system
)

print(
    f"dwell {dwell * 1e6:.0f} us, acquisition {acquisition * 1e3:.2f} ms, "
    f"half of it {acquisition * 5e2:.2f} ms"
)


def centre(pulse):
    """Time from the start of a block to the centre of the pulse in it."""
    return pulse.delay + pulse.shape_dur / 2


def delays(echo_time, crusher_event):
    """The two delay blocks, on either side of the refocusing pulse."""
    crusher_duration = pp.calc_duration(crusher_event)
    before = (
        pp.calc_duration(excitation)
        - centre(excitation)
        + crusher_duration
        + centre(refocusing)
    )
    # The acquisition is centred on the echo, so what has to fit after the
    # refocusing pulse is the dead time and half the acquisition window.
    after = (
        pp.calc_duration(refocusing)
        - centre(refocusing)
        + crusher_duration
        + system.adc_dead_time
        + acquisition / 2
    )
    raster = system.block_duration_raster
    return (
        pp.round_to_raster(echo_time / 2 - before, raster),
        pp.round_to_raster(echo_time / 2 - after, raster),
    )


def spin_echo(echo_time, crusher_event):
    """One repetition of the spin echo, at the given echo time."""
    first, second = delays(echo_time, crusher_event)
    seq = pp.Sequence(system=system)
    seq.add_block(excitation)
    seq.add_block(pp.make_delay(first))
    seq.add_block(crusher_event)
    seq.add_block(refocusing)
    seq.add_block(crusher_event)
    seq.add_block(pp.make_delay(second))
    seq.add_block(adc)
    return seq


seq = spin_echo(ECHO_TIME, crusher)

ok, errors = seq.check_timing()
print(f"timing {ok}, {seq.num_blocks} blocks, {1e3 * seq.duration()[0]:.2f} ms")

# %%
# The k-space analysis returns RF centre times and individual ADC sample
# times. The acquisition midpoint is the average of the first and last sample
# times; it should be TE after the excitation centre.
_, _, t_excitation, t_refocusing, t_adc = seq.calculate_kspace()
window_centre = (t_adc[0] + t_adc[-1]) / 2

print(
    f"prescribed TE/2 {1e3 * ECHO_TIME / 2:.3f} ms, "
    f"refocusing centre {1e3 * (t_refocusing[0] - t_excitation[0]):.3f} ms\n"
    f"prescribed TE   {1e3 * ECHO_TIME:.3f} ms, "
    f"acquisition midpoint {1e3 * (window_centre - t_excitation[0]):.3f} ms"
)

# %%
# The difference between prescribed and achieved TE is limited by the raster
# quantisation of the delays. The sequence diagram shows both crusher
# gradients on the z channel, which is otherwise unused in this non-selective
# acquisition.
seq.paper_plot()

# %%
# Minimum echo time
# -----------------
#
# The minimum TE occurs when either delay reaches zero. Increasing crusher
# area increases gradient duration and therefore the minimum TE. The example
# evaluates this relationship and checks the sequence timing at each minimum.
CYCLES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def shortest_echo_time(crusher_event):
    """The smallest echo time at which neither delay block is negative."""
    raster = system.block_duration_raster
    before, after = (-delay for delay in delays(0.0, crusher_event))
    return raster * np.ceil(2 * max(before, after) / raster)


shortest = []
for cycles in CYCLES:
    event = pp.make_crusher(cycles, VOXEL, channel="z", system=system)[0]
    echo_time = shortest_echo_time(event)
    ok, _ = spin_echo(echo_time, event).check_timing()
    shortest.append(
        {
            "cycles": cycles,
            "crusher": pp.calc_duration(event),
            "echo_time": echo_time,
            "timing": ok,
        }
    )

# sphinx_gallery_start_ignore
print(f"\n{'cycles':>7}  {'crusher':>11}  {'shortest TE':>13}  {'timing':>7}")
for row in shortest:
    print(
        f"{row['cycles']:7.0f}  {1e3 * row['crusher']:8.2f} ms  "
        f"{1e3 * row['echo_time']:10.2f} ms  {row['timing']!s:>7}"
    )

figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.2), layout="constrained")
axis.plot(
    [row["cycles"] for row in shortest],
    [1e3 * row["echo_time"] for row in shortest],
    "o-",
    lw=1.2,
    ms=5,
    label="shortest echo time",
)
axis.plot(
    [row["cycles"] for row in shortest],
    [2e3 * row["crusher"] for row in shortest],
    "s--",
    lw=1.2,
    ms=5,
    label="the crusher pair",
)
axis.set_xscale("log", base=2)
axis.set_xticks(CYCLES)
axis.set_xticklabels([f"{c:.0f}" for c in CYCLES])
axis.set_xlabel(f"dephasing across {1e3 * VOXEL:.0f} mm (cycles)")
axis.set_ylabel("duration (ms)")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The time from the refocusing pulse centre to the echo must accommodate the
# second crusher and half the acquisition duration. For a slew-limited
# triangular crusher, its duration increases with the square root of the
# area; once the gradient amplitude limit is reached, duration increases
# linearly with area. The increase in minimum TE is consequently larger at
# high crusher areas.

# Specification
# -------------
#
# Design specification for reproducing this example:
#
# .. code-block:: text
#
#    Write a pypulseqpp pulse-acquire sequence for a scanner with
#    32 mT/m and 130 T/m/s, 100 us RF dead time, 20 us ringdown and
#    10 us ADC dead time. Play four 200 us block pulses at 10, 30, 60
#    and 90 degrees, each followed by an 8192-sample ADC with a
#    requested 32 us dwell,
#    with an acquisition block of 500 ms, and verify the flip angles with sim_rf against
#    sin(alpha). Then write a spin echo: a 90 degree excitation and a
#    180 degree refocusing block pulse of 200 us, a z crusher of 4
#    cycles across 5 mm on either side of the refocusing pulse, and a
#    512-sample ADC at about 20 us dwell centred on TE = 24 ms. Put the
#    two delays on the block raster, check the timing, read the pulse
#    centres back with calculate_kspace, and find the shortest TE for
#    1 to 32 crusher cycles.
