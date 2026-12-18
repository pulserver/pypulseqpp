r"""
================
6. Radial MPRAGE
================

MPRAGE produces T1-weighted contrast by acquiring a fast gradient-echo
train during longitudinal recovery after an inversion pulse, followed
by a recovery delay. Tissues with different T1 values have different
longitudinal magnetisation at the start and throughout the train.

Use the radial gradient echo of lesson 5 in a stack-of-stars acquisition,
with in-plane spokes and Cartesian partition encoding along z, as in
:func:`~pypulseqpp.sequences.mprage_stack_of_stars3D_sequence`.
Each spoke crosses the centre of its partition plane, and its signal
depends on the acquisition time after inversion.

**Learning objectives**

- Add an adiabatic inversion pulse and its crusher, and set the inversion
  time.
- Excite a slab, and add a partition encoding and its rewinder around the
  spoke's plateau.
- Play every spoke of one partition after each inversion, in a golden order,
  turning each partition's spokes by a further golden fraction of a turn.
- Label every readout with its spoke and partition, and see how the signal
  evolves along the train.

Previous: :doc:`05_radial_sampling`. Next: :doc:`07_hardware_and_safety_checks`,
where you check your MPRAGE against the scanner's limits.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import SERIES

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Inversion-recovery train
# ------------------------
#
# Each inversion is one period of the scan, and it plays, in order:
#
# 1. the inversion pulse, then a crusher that dephases whatever it left in the
#    transverse plane;
# 2. a wait, so the first spoke comes at the inversion time (TI) after the
#    inversion;
# 3. the train: one gradient echo per spoke, all spokes of one partition;
# 4. a recovery delay, until the next inversion.
#
# Your protocol: a 220 mm field of view in-plane and a 128 matrix, a 80 mm
# slab of 16 partitions, a 9 degree flip angle, TI 900 ms and an inversion
# every 3 s.
import math

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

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
raster = system.block_duration_raster
grad = system.grad_raster_time

FOV = 220e-3
MATRIX = 128
FOV_Z = 80e-3
PARTITIONS = 16
FLIP_ANGLE_DEG = 9.0
TI = 900e-3
TR = 3.0
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
SPOILING_CYCLES = 4.0
RF_SPOILING_INCREMENT_DEG = 117.0

# %%
# Inversion pulse
# ---------------
#
# Adiabatic inversion is less sensitive to B1 amplitude variations than
# a nominal 180° hard pulse when the adiabatic condition is satisfied. :func:`~pypulseqpp.make_adiabatic_pulse` designs
# a 10 ms hyperbolic secant, sweeping 40 kHz. The crusher after it is a
# 4-cycle inversion crusher, designed for the smallest voxel side and
# played on z. The readout spoiler below instead uses the partition thickness.
rf_inv = pp.make_adiabatic_pulse(
    pulse_type="hypsec",
    duration=10e-3,
    bandwidth=40e3,
    adiabaticity=4,
    use="inversion",
    system=system,
)
voxel = min(FOV / MATRIX, FOV_Z / PARTITIONS)
gz_crush = pp.make_crusher(SPOILING_CYCLES, voxel, "z", system=system)[0]
inversion_span = pp.ceil_to_raster(
    pp.calc_duration(rf_inv), raster
) + pp.ceil_to_raster(pp.calc_duration(gz_crush), raster)

# %%
# Slab excitation
# ---------------
#
# The excitation selects the slab of thickness ``FOV_Z`` using the
# two-pass SLR design of lesson 1. Join the slab rephaser to the selection
# gradient to leave the readout's z channel available for partition encoding:
# :func:`~pypulseqpp.add_gradients` adds the two, the rephaser delayed to
# start where the selection lobe ends, and the excitation is one block.


def slr_excitation(thickness):
    """SLR pulse, selection gradient and rephaser for ``thickness`` (m)."""
    return pp.make_slr_pulse(
        np.deg2rad(FLIP_ANGLE_DEG),
        duration=PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        slice_thickness=thickness,
        delay=system.rf_dead_time,
        use="excitation",
        return_gz=True,
        system=system,
    )


rf, gz, _ = slr_excitation(FOV_Z)
nominal = abs(gz.amplitude) * FOV_Z
rf, gz, gz_reph = slr_excitation(FOV_Z * nominal / pp.calc_rf_bandwidth(rf))
gz_reph.delay = pp.calc_duration(gz)
gz = pp.add_gradients([gz, gz_reph], system=system)

# %%
# Spoke and partition encoding
# ----------------------------
#
# The spoke is lesson 5's: one extended trapezoid, the prewinder climbing to
# the plateau and the rewinder leaving from it.
n_samples = OVERSAMPLING * MATRIX
readout_area = MATRIX / FOV
dwell, readout_time = pp.calc_adc_timing(
    n_samples,
    1 / READOUT_BANDWIDTH,
    grad_raster_time=grad,
    adc_raster_time=system.adc_raster_time,
    min_readout_duration=readout_area / (0.8 * system.max_grad),
)
amplitude = readout_area / readout_time
_, pre_times, pre_amplitudes = pp.make_extended_trapezoid_area(
    area=-0.5 * readout_area,
    channel="x",
    grad_start=0.0,
    grad_end=amplitude,
    system=system,
)
_, rew_times, rew_amplitudes = pp.make_extended_trapezoid_area(
    area=-0.5 * readout_area,
    channel="x",
    grad_start=amplitude,
    grad_end=0.0,
    system=system,
)
pre_span = pre_times[-1]
plateau_end = pre_span + readout_time
gx = pp.make_extended_trapezoid(
    "x",
    times=np.concatenate([pre_times, [plateau_end], plateau_end + rew_times[1:]]),
    amplitudes=np.concatenate([pre_amplitudes, [amplitude], rew_amplitudes[1:]]),
    system=system,
)
ramp_in = pp.ceil_to_raster(
    pre_span - np.interp(0.0, pre_amplitudes[-2:], pre_times[-2:]), grad
)
ramp_out = pp.ceil_to_raster(np.interp(0.0, -rew_amplitudes[:2], rew_times[:2]), grad)

# %%
# Partition :math:`p` has coordinate :math:`k_z = (p - P/2)\,\Delta k_z`, with
# :math:`\Delta k_z = 1/\mathrm{FOV}_z`. The encoding is a z lobe at the
# largest :math:`k_z`, scaled per partition as in lesson 1.
# :func:`~pypulseqpp.make_trapezoid` designs it at 90% of the slew-rate
# limit to allow for rescaling after interpolation onto the gradient raster.
# The simultaneous slew rates are assessed separately by the gradient checks.
lobe = pp.make_trapezoid(
    "z", area=0.5 * PARTITIONS / FOV_Z, max_slew=0.9 * system.max_slew, system=system
)

# %%
# The lobe has to end before the spoke climbs to its plateau, and a rewinder
# of the opposite sign has to start after the spoke leaves it, so that
# :math:`k_z` is constant over every sample and back to zero at the end. Both
# also keep one gradient raster clear of the ADC. The ADC therefore starts
# where the later of the two needs: the spoke's prewinder, or the lobe and
# its guard rasters before the climb.
#
# The encoding and its rewinder are written as one gradient, sampled at the
# centres of the gradient raster with a zero sample at each end, so every
# partition scales one and the same waveform and its net area stays zero.
# Piecewise-linear interpolation between the raster-centred samples changes
# the area relative to the trapezoid. Rescale the sampled waveform to recover
# the prescribed partition moment before acquisition.
lead = max(pre_span, pp.calc_duration(lobe) + 2 * grad + ramp_in)
gx.delay = lead - pre_span
adc = pp.make_adc(n_samples, dwell=dwell, delay=lead, system=system)

encode_end = min(
    grad * math.floor((lead - ramp_in) / grad + 1e-9),
    grad * math.floor(lead / grad + 1e-9) - grad,
)
rewind_start = max(
    pp.ceil_to_raster(lead + readout_time + ramp_out, grad),
    pp.ceil_to_raster(lead + readout_time, grad) + grad,
)
lobe_start = encode_end - pp.calc_duration(lobe)
first = lobe_start - grad
corners = np.array(
    [
        lobe_start,
        lobe_start + lobe.rise_time,
        encode_end - lobe.fall_time,
        encode_end,
        rewind_start,
        rewind_start + lobe.rise_time,
        rewind_start + lobe.rise_time + lobe.flat_time,
        rewind_start + pp.calc_duration(lobe),
    ]
)
values = lobe.amplitude * np.array([0, 1, 1, 0, 0, -1, -1, 0])
n_points = round((corners[-1] + grad - first) / grad)
centres = first + (np.arange(n_points) + 0.5) * grad
samples = np.interp(centres, corners, values)
played_times = np.concatenate([[first], centres, [first + n_points * grad]])
played = np.concatenate([[0.0], samples, [0.0]])
grid = np.concatenate([played_times[played_times < lead], [lead]])
samples *= lobe.area / np.trapezoid(np.interp(grid, played_times, played), grid)
gz_enc = pp.make_arbitrary_grad(
    "z", samples, first=0.0, last=0.0, delay=first, system=system
)

# %%
# The zero-amplitude y gradient follows the shipped radial template
# convention. The spoiler stays on z, never rotated, and induces four
# phase cycles across one partition thickness. Its sign matches the
# rewinder at the largest :math:`k_z`, so the strongest switch of the scan,
# rewinder into spoiler of opposite sign, falls on the first partition.
gy = pp.scale_grad(gx, 0.0)
gy.channel = "y"
gz_spoil = pp.scale_grad(
    pp.make_crusher(SPOILING_CYCLES, FOV_Z / PARTITIONS, "z", system=system)[0],
    -1.0,
)

# Net area of each in-plane spoke is zero, independent of its rotation.
np.testing.assert_allclose(np.trapezoid(gx.waveform, gx.tt), 0, atol=1e-3 / FOV)
np.testing.assert_allclose(gy.waveform, 0)
if gz_spoil.channel != "z":
    raise AssertionError("Spoiler must be on the fixed z axis")
np.testing.assert_allclose(
    np.trapezoid(gz_enc.waveform, gz_enc.tt), 0, atol=1e-3 / FOV_Z
)


rf_block = pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
esp = (
    rf_block
    + pp.ceil_to_raster(pp.calc_duration(gx, gy, gz_enc, adc), raster)
    + pp.ceil_to_raster(pp.calc_duration(gz_spoil), raster)
)
echo_time = rf_block - (rf.delay + rf.center) + lead + 0.5 * readout_time
print(f"TE {1e3 * echo_time:.2f} ms, spoke spacing {1e3 * esp:.2f} ms")

# %%
# Stack of stars
# --------------
#
# Every partition is read with the Nyquist set of lesson 5, all of its spokes
# after one inversion. Played in angle order, the spokes of a part of the
# train would bunch on one side of the plane;
# :func:`~pypulseqpp.make_loop_order` with ``"golden"`` plays them in a golden
# order, so every run of consecutive spokes covers the plane nearly evenly.
#
# Rotate successive partitions by a further golden fraction of a
# half-turn so neighbouring partitions have different spoke angles.
# Precompute the rotation events for all angles and partition
# encoding amplitudes before adding any sequence blocks.
n_nyquist = math.ceil(np.pi / 2 * MATRIX)
angles = np.pi * np.arange(n_nyquist) / n_nyquist
spokes = pp.make_loop_order(len(angles), "golden").tolist()
shift = 2 / (1 + math.sqrt(5)) * np.pi
rotations = [
    [pp.make_rotation(float((angle + partition * shift) % np.pi)) for angle in angles]
    for partition in range(PARTITIONS)
]
encoding = [
    pp.scale_grad(gz_enc, (z - PARTITIONS // 2) / (PARTITIONS / 2))
    for z in range(PARTITIONS)
]
print(f"{len(spokes)} spokes per inversion, first {spokes[:6]}")

# %%
# Inversion time
# --------------
#
# TI runs from the centre of the inversion pulse to the centre of the first
# excitation. The wait after the crusher is what the rest of the inversion
# block, the crusher and the excitation's lead-in do not fill; the recovery is
# what the inversion, the wait and the train leave of the TR. Both are made
# once.
inversion_tail = inversion_span - (rf_inv.delay + rf_inv.center)
ti_floor = inversion_tail + rf.delay + rf.center
wait_ti = pp.make_delay(pp.round_to_raster(TI - ti_floor, raster))
body = inversion_span + wait_ti.delay + len(spokes) * esp
wait_recovery = pp.make_delay(pp.round_to_raster(TR - body, raster))
print(
    f"train {1e3 * len(spokes) * esp:.0f} ms, recovery {1e3 * wait_recovery.delay:.0f} ms"
)

# %%
# Scan loop
# ---------
#
# One inversion per partition, after one dummy shot at the centre partition
# that reads nothing. The inversion block carries the partition labels,
# ``PAR``; the spoke block carries ``LIN``, the spoke. The RF spoiling
# schedule runs on across the whole scan.
N_DUMMY = 1
played = [None] * N_DUMMY + list(range(PARTITIONS))
schedule = pp.make_rf_spoiling_schedule(
    len(played) * len(spokes), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
).reshape(len(played), len(spokes))

seq = pp.Sequence(system)
labels = sequences.Labels()
for partition, phases in zip(played, schedule, strict=True):
    z = PARTITIONS // 2 if partition is None else partition
    encode = encoding[z]
    flags = {"ONCE": 1} if partition is None else {"ONCE": 0, "PAR": z, "IMA": False}
    seq.add_block(rf_inv, *labels(**flags))
    seq.add_block(gz_crush)
    seq.add_block(wait_ti)
    for spoke, phase in zip(spokes, phases, strict=True):
        rf.phase_offset = phase
        adc.phase_offset = phase
        seq.add_block(rf, gz)
        if partition is None:
            seq.add_block(gx, gy, encode, rotations[z][spoke])
        else:
            seq.add_block(gx, gy, encode, adc, *labels(LIN=spoke), rotations[z][spoke])
        seq.add_block(gz_spoil)
    seq.add_block(wait_recovery)

ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

# RF inversion and its crusher precede the train. Within each train,
# the spoiler is the third block of every gradient-echo repetition.
rotation_ids = np.asarray(seq.block_rotations()).reshape(len(played), -1)
np.testing.assert_array_equal(rotation_ids[:, 5:-1:3], 0)
np.testing.assert_allclose(gz_spoil.area, -SPOILING_CYCLES * PARTITIONS / FOV_Z)

# %%
# One inversion period: the inversion, the wait, the train and the recovery.
seq.paper_plot(time_range=(TR, 2 * TR))

# %%
# And the first spokes of an acquired train, where you can see the slab
# rephaser, the partition encoding on z either side of the plateau, and the
# spoiler:
start = TR + inversion_span + wait_ti.delay
seq.paper_plot(time_range=(start, start + 3 * esp))

# %%
# Verify the readout labels and their k-space sampling coordinates:
counters = seq.evaluate_labels(evolution="adc")
print(f"{len(counters['LIN'])} readouts")
print("PAR of the first train:", np.unique(counters["PAR"][: len(spokes)]))
print("LIN of the first train:", counters["LIN"][:6], "...")
np.testing.assert_array_equal(
    counters["PAR"], np.repeat(np.arange(PARTITIONS), len(spokes))
)
np.testing.assert_array_equal(counters["LIN"], np.tile(spokes, PARTITIONS))
k = seq.adc_kspace().reshape(3, PARTITIONS, len(spokes), n_samples)
expected_kz = (np.arange(PARTITIONS) - PARTITIONS // 2) / FOV_Z
np.testing.assert_allclose(
    k[2], np.broadcast_to(expected_kz[:, None, None], k[2].shape), atol=1e-3 / FOV_Z
)
theta = (
    angles[np.asarray(spokes)][None, :] + np.arange(PARTITIONS)[:, None] * shift
) % np.pi
expected = (np.arange(n_samples) + 0.5 - n_samples / 2) / (OVERSAMPLING * FOV)
np.testing.assert_allclose(k[0], np.cos(theta)[:, :, None] * expected, atol=1e-3 / FOV)
np.testing.assert_allclose(k[1], np.sin(theta)[:, :, None] * expected, atol=1e-3 / FOV)
np.testing.assert_allclose(
    seq.duration()[0], len(played) * TR, atol=len(played) * raster
)

# %%
# Shipped sequence
# ----------------
#
# Compare the acquisition labels, duration and gradient waveforms with
# :func:`~pypulseqpp.sequences.mprage_stack_of_stars3D_sequence` at the same
# protocol and system limits:
shipped = sequences.mprage_stack_of_stars3D_sequence(
    system,
    fov=FOV,
    n=MATRIX,
    fov_z=FOV_Z,
    n_z=PARTITIONS,
    flip_angle_deg=FLIP_ANGLE_DEG,
    ti=TI,
    tr=TR,
)
reference = shipped.evaluate_labels(evolution="adc")
print(
    "same counters:",
    all(np.array_equal(counters[n], reference[n]) for n in ("PAR", "LIN")),
)
print(
    f"scan time: yours {seq.duration()[0]:.3f} s, shipped {shipped.duration()[0]:.3f} s"
)
shot_blocks = 4 + 3 * len(spokes)
same = all(
    np.allclose(
        getattr(seq.get_block(i), axis).waveform,
        getattr(shipped.get_block(i), axis).waveform,
    )
    for i in range(shot_blocks + 1, 2 * shot_blocks + 1)
    for axis in ("gx", "gz")
    if getattr(seq.get_block(i), axis) is not None
    and getattr(seq.get_block(i), axis).type == "grad"
)
print("same gradient waveforms over the first acquired shot:", same)
if not same:
    raise AssertionError("Gradient waveforms differ from the shipped sequence")
for name in ("PAR", "LIN"):
    np.testing.assert_array_equal(counters[name], reference[name])
np.testing.assert_allclose(seq.duration()[0], shipped.duration()[0], atol=raster)

# %%
# Signal evolution
# ----------------
#
# `blochsim <https://pulserver.github.io/blochsim/latest/>`_ simulates the
# signal evolution of three idealised tissues during one inversion-recovery
# train from equilibrium. The MPRAGE model with every shot sampled uses ideal inversion and spoiled
# excitation, samples at excitation and omits T2* decay and inter-train
# recovery; this is not a full steady-state simulation of the ADC signal.
from blochsim.simulators import MPRAGESimulator

TISSUES = {"white matter": 850.0, "grey matter": 1350.0, "CSF": 4000.0}  # T1, ms
train = MPRAGESimulator(
    nshots=len(spokes),
    flip=FLIP_ANGLE_DEG,
    TR=1e3 * esp,
    TI=1e3 * TI,
    reference=0,
    sampled="all",
)
signals = {name: np.abs(train.simulate(T1=t1).numpy()) for name, t1 in TISSUES.items()}

# sphinx_gallery_start_ignore
BINS = 4
spoke_times = 1e3 * (TI + np.arange(len(spokes)) * esp)
figure, axis = plt.subplots(figsize=(PAGE_WIDTH * 0.8, 3.2), layout="constrained")
for i, (name, signal) in enumerate(signals.items()):
    axis.plot(spoke_times, signal, lw=1.6, color=SERIES[i], label=name)
edges = np.linspace(spoke_times[0], spoke_times[-1] + 1e3 * esp, BINS + 1)
for b in range(BINS):
    axis.axvspan(edges[b], edges[b + 1], color=SERIES[4 + b % 2], alpha=0.10, lw=0)
    axis.annotate(
        f"bin {b + 1}",
        ((edges[b] + edges[b + 1]) / 2, 1.0),
        xycoords=("data", "axes fraction"),
        ha="center",
        va="bottom",
        color=SERIES[4 + b % 2],
    )
axis.set_xlabel("time after the inversion (ms)")
axis.set_ylabel(r"signal magnitude ($M_0 = 1$)")
axis.set_ylim(bottom=0.0)
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# In Cartesian MPRAGE, contrast depends strongly on the timing of the central
# k-space encodes, although the entire train affects the image. Here the
# signal evolves at every spoke. Temporal bins group spokes acquired over
# successive intervals after inversion; the golden ordering distributes the
# spokes within each bin across the plane. Each bin is angularly undersampled
# and would require an appropriate constrained reconstruction, or all bins
# could be reconstructed jointly with a subspace model.
#
# %%
# The function also offers a non-selective or a water-selective excitation,
# undersampling along both axes, and navigators in the recovery. In lesson 9
# you rebuild it from modules.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Write mprage_stack_of_stars3D_sequence's scan by hand: 220 mm, 128
#    in-plane, 80 mm slab of 16 partitions, 9 degree two-pass SLR slab
#    excitation with its rephaser joined by add_gradients; a 10 ms hypsec
#    inversion (40 kHz, adiabaticity 4) and a 4-cycle z crusher; lesson 5's
#    balanced spoke, a z partition lobe at 90 % slew ending before the climb
#    to the plateau and its rewinder after it, one raster clear of the ADC,
#    sampled on the gradient raster centres and rescaled to the lobe area,
#    scaled per partition; a negated 4-cycle z spoiler across the
#    partition thickness. All ceil(pi/2 N)
#    spokes per inversion in make_loop_order golden order, each partition
#    turned by a further golden fraction of a half turn, rotations made
#    once per angle. TI 900 ms to the first excitation centre, TR 3 s,
#    one dummy shot, PAR/ONCE/IMA on the inversion, LIN on the ADC block,
#    117 degree RF spoiling across the scan. Compare with the shipped
#    function; simulate the train with blochsim's MPRAGESimulator,
#    every spoke sampled (sampled="all", reference=0).
