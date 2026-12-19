r"""
======================
4. Labels and metadata
======================

Reconstruction requires the acquisition indices (line, slice and
calibration flag) and image geometry (FOV and matrix). Pulseq stores
per-block encoding information as labels and sequence-level metadata
as definitions.

This lesson extends the gradient echo to interleaved multi-slice
acquisition in packets, with undersampled phase encoding and
calibration lines, as in :func:`~pypulseqpp.sequences.gre2D_sequence`.

**Learning objectives**

- Excite several slices by shifting the frequency of the pulse, and group
  them into packets that fit the TR.
- Undersample the phase encoding, with fully sampled calibration lines
  acquired first.
- Label each excitation with its slice, line and role, with
  :func:`~pypulseqpp.make_label` and with the
  :class:`~pypulseqpp.sequences.Labels` helper.
- Write the definitions a reconstruction reads, and read the labels back the
  way a reconstruction sees them.

Previous: :doc:`03_spoiling`. Next: :doc:`05_radial_sampling`, where you
replace the phase encoding with a rotating readout.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore

# %%
# Events
# ------
#
# The spoiled gradient echo of lesson 3, with a 32 by 32 matrix so the
# figures stay readable.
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

FOV = 220e-3
MATRIX = 32
THICKNESS = 5e-3
FLIP_ANGLE_DEG = 12.0
TE = 8e-3
OVERSAMPLING = 2
READOUT_BANDWIDTH = 250e3
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
SPOILING_CYCLES = 4.0
RF_SPOILING_INCREMENT_DEG = 117.0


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


rf, gz, _ = slr_excitation(THICKNESS)
nominal = abs(gz.amplitude) * THICKNESS
rf, gz, gz_reph = slr_excitation(THICKNESS * nominal / pp.calc_rf_bandwidth(rf))

delta_kx = 1 / (OVERSAMPLING * FOV)
n_samples = OVERSAMPLING * MATRIX
n_pre = n_post = n_samples // 2
dwell, readout_time = pp.calc_adc_timing(
    n_samples,
    1 / READOUT_BANDWIDTH,
    grad_raster_time=system.grad_raster_time,
    adc_raster_time=system.adc_raster_time,
    min_readout_duration=n_samples * delta_kx / (0.8 * system.max_grad),
)
gx = pp.make_trapezoid(
    "x", flat_area=n_samples * delta_kx, flat_time=readout_time, system=system
)
adc = pp.make_adc(n_samples, dwell=dwell, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid(
    "x", area=-n_pre * delta_kx - 0.5 * gx.rise_time * gx.amplitude, system=system
)
gy_pre = pp.make_phase_encoding("y", FOV / MATRIX, system=system)
pre_span = pp.ceil_to_raster(pp.calc_duration(gx_pre, gy_pre), raster)

sampled = gx.rise_time + readout_time
hold = pp.ceil_to_raster(sampled + system.adc_dead_time, raster) - sampled
gx_spoil = pp.make_extended_trapezoid_area(
    area=-n_post * delta_kx + SPOILING_CYCLES * MATRIX / FOV - hold * gx.amplitude,
    channel="x",
    grad_start=gx.amplitude,
    grad_end=0.0,
    system=system,
)[0]
gx_spoil, gy_rew = pp.align(left=[gx_spoil, pp.scale_grad(gy_pre, -1.0)])
gx = pp.make_extended_trapezoid(
    "x",
    amplitudes=np.array([0.0, gx.amplitude, gx.amplitude]),
    times=np.array([0.0, gx.rise_time, sampled + hold]),
    system=system,
)
gx_pre, gy_pre = pp.align(right=[gx_pre, gy_pre, pp.make_delay(pre_span)])[:2]

rf_tail = (
    pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
    - rf.delay
    - pp.calc_rf_center(rf)[0]
)
wait_te = pp.make_delay(
    pp.round_to_raster(TE - rf_tail - pre_span - adc.delay - n_pre * dwell, raster)
)
shot = sum(
    pp.ceil_to_raster(pp.calc_duration(*block), raster)
    for block in ((rf, gz), (wait_te,), (gx_pre, gy_pre), (gx, adc), (gx_spoil, gy_rew))
)
print(f"one excitation lasts {1e3 * shot:.2f} ms")

# %%
# Multi-slice acquisition
# -----------------------
#
# During the pulse, the slice-selection gradient makes the resonance frequency
# a function of z: a spin at position :math:`z` resonates
# :math:`\gamma G_z z` away from the centre. So to excite a slice at :math:`z`
# you play the *same* pulse and gradient with the pulse's frequency shifted by
# that amount. ``gz.amplitude`` is already in Hz/m, so the offset is
# ``gz.amplitude * z``.
#
# A frequency offset also winds the phase of the pulse. Subtracting the phase
# it has wound by the pulse's centre, ``rf.center``, keeps every slice in
# phase; the RF spoiling phase of lesson 3 adds to it.
#
# You acquire five contiguous slices. They are centred on the isocentre, one
# thickness plus the gap apart:
N_SLICES = 5
SLICE_SPACING = 0.0  # gap between slices (m)
positions = (np.arange(N_SLICES) - (N_SLICES - 1) / 2) * (THICKNESS + SLICE_SPACING)
print(f"slices at {np.round(1e3 * positions, 1)} mm")

# %%
# Slice packets
# -------------
#
# The TR is the time between two excitations of the same slice. Within one TR
# the other slices are excited in turn, as many as fit. With a TR of 30 ms
# and an excitation of about 10 ms, two fit, so the five slices are played in
# *packets*, one after the other, each a full scan of its slices.
# :func:`~pypulseqpp.make_slice_packets` deals the slices round-robin into the
# packets, so the slices of a packet are never neighbours, and orders each
# packet with the even slices before the odd ones.
TR = 30e-3
per_packet = max(1, int(TR / (shot + raster) + 1e-9))
packets = pp.make_slice_packets(N_SLICES, per_packet)
print(f"{per_packet} slices per TR, packets {packets}")

# %%
# Every excitation closes with a one-raster delay, and the last slice of a
# packet with whatever is left of the TR. The delays are made once, one per
# packet size:
pads = {
    size: pp.make_delay(
        pp.round_to_raster(TR - size * (shot + raster), raster) + raster
    )
    for size in {len(packet) for packet in packets}
}
close = pp.make_delay(raster)

# %%
# Undersampling and calibration
# -----------------------------
#
# With an acceleration factor RY, sample every RY-th imaging line
# outside the fully sampled autocalibration region. The extra calibration
# lines reduce the actual acceleration relative to RY. Parallel-imaging
# reconstruction uses coil information estimated from that region.
# :func:`~pypulseqpp.make_cartesian_axis_sampling` returns the calibration
# indices and remaining imaging indices separately, allowing calibration
# to be acquired first.
RY = 2
N_ACS = 8
calibrating, imaging = pp.make_cartesian_axis_sampling(MATRIX, RY, N_ACS)
lines = [*calibrating, *imaging]
print("calibration", list(calibrating))
print("imaging    ", list(imaging))

# %%
# Labels
# ------
#
# A label is an event that sets a counter. Pulseq defines the counters a
# reconstruction understands, among them ``LIN`` (the phase-encoding line),
# ``PAR`` (the partition, in 3D), ``SLC`` (the slice), ``AVG``, ``REP`` and
# ``ECO``, and flags: ``IMA`` (a calibration line that is also part of the
# image), ``SEG``, ``NAV`` (a navigator), or ``ONCE``, which marks blocks
# that play only once, such as dummies. A label keeps its value until another
# label event changes it, so you add one only where the value changes, in the
# block where it does.
#
# :func:`~pypulseqpp.make_label` makes one, exactly as in PyPulseq:
label = pp.make_label("LIN", "SET", 5)
print(label.label, label.type, label.value)

# %%
# Writing ``make_label`` for every counter in every block works, but adds an
# event that changes nothing whenever the value is the same.
# :class:`~pypulseqpp.sequences.Labels` tracks the current values: called
# with the values a block needs, it returns only the label events that change.
# An increment that repeats can use the Pulseq ``INC`` representation.
labels = sequences.Labels()
for line, slc in [(0, 0), (0, 1), (0, 2), (1, 0)]:
    events = labels(LIN=line, SLC=slc)
    print(f"LIN={line} SLC={slc}:", [(e.label, e.type, e.value) for e in events])

# %%
# Labelled scan loop
# ------------------
#
# The loop runs over the packets; in each, over the dummies and then the
# lines; and for each line, over the slices of the packet. Each excitation
# shifts the pulse to its slice, sets the RF spoiling phase, and puts the
# labels in the excitation block. Every slice sees the same line order, so the
# spoiling phase of a slice's ``k``-th excitation is the schedule's ``k``-th
# entry.
n_dummy = sequences.steady_state_dummies(TR, FLIP_ANGLE_DEG)
played = [None] * n_dummy + lines
phases = pp.make_rf_spoiling_schedule(
    len(played), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
)

phase_gradients = {
    line: (
        pp.scale_grad(
            gy_pre, (line - MATRIX // 2) / (MATRIX / 2) if line is not None else 0.0
        ),
        pp.scale_grad(
            gy_rew, (line - MATRIX // 2) / (MATRIX / 2) if line is not None else 0.0
        ),
    )
    for line in [None, *lines]
}

seq = pp.Sequence(system)
labels = sequences.Labels()
for packet in packets:
    for line, phase in zip(played, phases, strict=True):
        for i, s in enumerate(packet):
            rf.freq_offset = gz.amplitude * positions[s]
            rf.phase_offset = phase - 2 * np.pi * rf.freq_offset * rf.center
            adc.phase_offset = phase
            if line is None:
                label_events = labels(SLC=s, ONCE=1)
            else:
                calibration = line in calibrating
                label_events = labels(
                    SLC=s, LIN=line, IMA=calibration, SEG=not calibration, ONCE=0
                )
            seq.add_block(rf, gz, *label_events)
            seq.add_block(wait_te, gz_reph)
            seq.add_block(gx_pre, phase_gradients[line][0])
            seq.add_block(*([gx] if line is None else [gx, adc]))
            seq.add_block(gx_spoil, phase_gradients[line][1])
            seq.add_block(pads[len(packet)] if i == len(packet) - 1 else close)

ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, {seq.num_blocks} blocks, scan time {seq.duration()[0]:.2f} s")

# %%
# Definitions
# -----------
#
# Labels specify per-acquisition indices; definitions describe the sequence
# and image geometry. They are name and value pairs written in the header of the
# ``.seq`` file. ``FOV`` (in metres), ``Name``, ``TE`` and ``TR`` are read by
# most reconstructions and interpreters; the shipped gradient echo adds the
# matrix, the k-space centre, the slices, and
# ``NumGainCalibrationReadouts``, how many readouts a receive-gain prescan
# plays (:func:`~pypulseqpp.sequences.gain_calibration_readouts`).
definitions = {
    "FOV": [FOV, FOV, N_SLICES * (THICKNESS + SLICE_SPACING) - SLICE_SPACING],
    "Matrix": [MATRIX, MATRIX, N_SLICES],
    "Name": "gre_2d",
    "TE": TE,
    "TR": TR,
    "kSpaceCenterLine": MATRIX // 2,
    "kSpaceCenterSample": n_pre,
    "SlicePositions": positions.tolist(),
    "SliceThickness": THICKNESS,
    "SliceGap": SLICE_SPACING,
}
for key, value in definitions.items():
    seq.set_definition(key, value)
seq.set_definition(
    "NumGainCalibrationReadouts", sequences.gain_calibration_readouts(seq)
)
for name, value in seq.definitions.items():
    print(f"{name}: {value}")

# %%
# Acquisition metadata
# --------------------
#
# :meth:`~pypulseqpp.Sequence.evaluate_labels` replays the label events in
# block order and, with ``evolution="adc"``, records every counter's value at
# each readout. That is the table a reconstruction reads: for every readout,
# its line, its slice, and whether it is a calibration line.
counters = seq.evaluate_labels(evolution="adc")
print(f"{len(counters['LIN'])} readouts")
for name in ("SLC", "LIN", "IMA"):
    print(f"{name}:", counters[name][:12], "...")

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 2.8), layout="constrained")
readouts = np.arange(len(counters["LIN"]))
axis.step(readouts, counters["LIN"], where="post", lw=1.2, label="LIN")
axis.step(readouts, counters["SLC"] * 4, where="post", lw=1.2, label="SLC x 4")
axis.step(readouts, counters["IMA"] * 30, where="post", lw=1.2, label="IMA x 30")
axis.set_xlabel("readout")
axis.set_ylabel("counter value")
axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Each packet plays its calibration lines first, then the imaging lines, and
# ``SLC`` alternates between the slices of the packet within each line. Each
# readout is fully described by these counters, so a reconstruction can sort
# the stream into five k-spaces without knowing how you wrote the loop.
#
# The same counters colour the k-space plot by acquisition order, read from
# the sequence:
pp.plot.plot_kspace(seq, plane="xy", color_by="order", show_trajectory=False)

# %%
# Shipped sequence
# ----------------
#
# Your loop is the scan :func:`~pypulseqpp.sequences.gre2D_sequence` plays
# for this protocol. It reads the same readouts with the same counters:
shipped = sequences.gre2D_sequence(
    system,
    n_x=MATRIX,
    n_y=MATRIX,
    n_slices=N_SLICES,
    te=TE,
    tr=TR,
    ry=RY,
    n_acs_y=N_ACS,
)
reference = shipped.evaluate_labels(evolution="adc")
print(
    "same counters:",
    all(np.array_equal(counters[n], reference[n]) for n in ("SLC", "LIN", "IMA")),
)
print(
    f"scan time: yours {seq.duration()[0]:.3f} s, shipped {shipped.duration()[0]:.3f} s"
)

# %%
# The shipped function also plays optional saturation bands before each
# excitation and accepts a partial Fourier fraction for the phase encoding;
# both are options of the same loop. pulserver turns these counters into the
# encoding counters of each MRD acquisition, which is how its reconstruction
# receives your labels.
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Turn the lesson-3 spoiled gradient echo (32x32) into gre2D_sequence's
#    multi-slice scan: 5 contiguous 5 mm slices centred on the isocentre,
#    TR 30 ms, as many slices per TR as fit, dealt with make_slice_packets;
#    rf.freq_offset = gz.amplitude * z and phase_offset = spoiling phase -
#    2 pi f rf.center. ry=2 with 8 calibration lines from
#    make_cartesian_axis_sampling, calibration first. Per packet: dummies
#    (ONCE=1, no ADC), then lines, slices innermost; each excitation ends
#    with a one-raster delay, the packet's last with the rest of the TR.
#    Labels SLC, LIN, IMA, SEG, ONCE through sequences.Labels; definitions
#    as gre2D_sequence, NumGainCalibrationReadouts included. Compare the
#    counters with gre2D_sequence.
