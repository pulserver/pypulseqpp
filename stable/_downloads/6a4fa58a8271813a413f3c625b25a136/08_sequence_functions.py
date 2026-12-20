r"""
=====================
8. Sequence functions
=====================

Convert the radial MPRAGE script of lesson 6 into a sequence function
with system parameters and an explicit acquisition protocol. This is
the interface of the shipped sequence functions. A console or command-line
interface obtains the protocol fields from the function signature and
docstring, and calls the function with the prescribed parameters.

**Learning objectives**

- Write a sequence as ``sequence(system, **protocol)``, with the protocol as
  keyword parameters documented in a NumPy ``Parameters`` section.
- Read the protocol back with :func:`~pypulseqpp.sequences.protocol_parameters`.
- Raise an error that names the limit when a protocol cannot be played.
- Run the function from the command line with :func:`pypulseqpp.cli.run`, and
  write what it returns with :func:`~pypulseqpp.io.write`.

Previous: :doc:`07_hardware_and_safety_checks`. Next:
:doc:`09_sequence_modules`, where the same function is built from sequence
modules.
"""

# %%
# Sequence function
# -----------------
#
# The first argument is the system configuration. Keyword arguments
# specify the protocol and have documented defaults and units in the
# NumPy-style Parameters section.
#
# Replace lesson 6's constants with these parameters, preserving the
# order of the blocks. Apply the sequence-specific gradient limits,
# precompute the events and check that TI and TR can accommodate the
# inversion and readout train. If no system is supplied, use the package
# defaults; the course examples supply their illustrative system explicitly.
import math

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

NAME = "radial_mprage"
MAX_GRAD = 80.0
MAX_SLEW = 200.0
PULSE_DURATION = 3e-3
TIME_BW_PRODUCT = 4.0
SPOILING_CYCLES = 4.0
RF_SPOILING_INCREMENT_DEG = 117.0
GOLDEN_SHIFT = 2 / (1 + math.sqrt(5))  # of a half turn, per partition


def radial_mprage(
    system: pp.Opts | None = None,
    *,
    fov: float = 220e-3,
    n: int = 128,
    fov_z: float = 80e-3,
    n_z: int = 16,
    flip_angle_deg: float = 9.0,
    ti: float = 900e-3,
    tr: float = 3.0,
    ry: int = 1,
    n_dummy: int = 1,
) -> pp.Sequence:
    """3D MPRAGE on a stack of stars: one inversion per partition, then its spokes.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under 80 mT/m and 200 T/m/s. ``None`` is
        ``pypulseqpp.Opts()``.
    fov : float, default=0.22
        Isotropic in-plane field of view (m).
    n : int, default=128
        In-plane matrix size.
    fov_z : float, default=0.08
        Field of view along the partitions (m); the slab excited.
    n_z : int, default=16
        Number of partitions.
    flip_angle_deg : float, default=9.0
        Readout excitation flip angle (degrees).
    ti : float, default=0.9
        Inversion time (s), from the inversion centre to the first
        excitation's centre.
    tr : float, default=3.0
        Inversion-to-inversion interval (s).
    ry : int, default=1
        Angular undersampling: one spoke in every ``ry`` of the Nyquist set.
    n_dummy : int, default=1
        Whole shots played without acquiring before the first.

    Returns
    -------
    pypulseqpp.Sequence
        The designed sequence.

    Raises
    ------
    ValueError
        If the TI is shorter than the inversion takes, or the TR shorter
        than one shot.
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
    raster = system.block_duration_raster
    grad = system.grad_raster_time

    # Inversion and crusher.
    rf_inv = pp.make_adiabatic_pulse(
        pulse_type="hypsec",
        duration=10e-3,
        bandwidth=40e3,
        adiabaticity=4,
        use="inversion",
        system=system,
    )
    voxel = min(fov / n, fov_z / n_z)
    gz_crush = pp.make_crusher(SPOILING_CYCLES, voxel, "z", system=system)[0]
    inversion_span = pp.ceil_to_raster(
        pp.calc_duration(rf_inv), raster
    ) + pp.ceil_to_raster(pp.calc_duration(gz_crush), raster)

    # Slab excitation, two-pass SLR, rephaser joined to the selection.
    def slr_excitation(thickness):
        return pp.make_slr_pulse(
            np.deg2rad(flip_angle_deg),
            duration=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
            slice_thickness=thickness,
            delay=system.rf_dead_time,
            use="excitation",
            return_gz=True,
            system=system,
        )

    rf, gz, _ = slr_excitation(fov_z)
    nominal = abs(gz.amplitude) * fov_z
    rf, gz, gz_reph = slr_excitation(fov_z * nominal / pp.calc_rf_bandwidth(rf))
    gz_reph.delay = pp.calc_duration(gz)
    gz = pp.add_gradients([gz, gz_reph], system=system)

    # Balanced spoke.
    n_samples = 2 * n
    readout_area = n / fov
    dwell, readout_time = pp.calc_adc_timing(
        n_samples,
        1 / 250e3,
        grad_raster_time=grad,
        adc_raster_time=system.adc_raster_time,
        min_readout_duration=readout_area / (0.8 * system.max_grad),
    )
    amplitude = readout_area / readout_time
    _, pre_times, pre_amps = pp.make_extended_trapezoid_area(
        area=-0.5 * readout_area,
        channel="x",
        grad_start=0.0,
        grad_end=amplitude,
        system=system,
    )
    _, rew_times, rew_amps = pp.make_extended_trapezoid_area(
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
        amplitudes=np.concatenate([pre_amps, [amplitude], rew_amps[1:]]),
        system=system,
    )
    ramp_in = pp.ceil_to_raster(
        pre_span - np.interp(0.0, pre_amps[-2:], pre_times[-2:]), grad
    )
    ramp_out = pp.ceil_to_raster(np.interp(0.0, -rew_amps[:2], rew_times[:2]), grad)

    # Partition encode and rewinder around the plateau, at the largest kz.
    lobe = pp.make_trapezoid(
        "z", area=0.5 * n_z / fov_z, max_slew=0.9 * system.max_slew, system=system
    )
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
    gy = pp.scale_grad(gx, 0.0)
    gy.channel = "y"
    gz_spoil = pp.scale_grad(
        pp.make_crusher(SPOILING_CYCLES, fov_z / n_z, "z", system=system)[0], -1.0
    )
    rf_block = pp.ceil_to_raster(pp.calc_duration(rf, gz), raster)
    esp = (
        rf_block
        + pp.ceil_to_raster(pp.calc_duration(gx, gy, gz_enc, adc), raster)
        + pp.ceil_to_raster(pp.calc_duration(gz_spoil), raster)
    )

    # Angles, golden order, golden shift per partition.
    n_nyquist = math.ceil(np.pi / 2 * n)
    angles = np.pi * np.arange(0, n_nyquist, ry) / n_nyquist
    spokes = pp.make_loop_order(len(angles), "golden").tolist()
    rotations = [
        [
            pp.make_rotation(float((angle + z * GOLDEN_SHIFT * np.pi) % np.pi))
            for angle in angles
        ]
        for z in range(n_z)
    ]
    encoding = [pp.scale_grad(gz_enc, (z - n_z // 2) / (n_z / 2)) for z in range(n_z)]

    # Inversion time and recovery.
    ti_floor = inversion_span - (rf_inv.delay + rf_inv.center) + rf.delay + rf.center
    if ti < ti_floor + raster - 1e-9:
        raise ValueError(
            f"the requested TI of {ti * 1e3:.3f} ms is shorter than the "
            f"{(ti_floor + raster) * 1e3:.3f} ms the inversion takes"
        )
    wait_ti = pp.make_delay(pp.round_to_raster(ti - ti_floor, raster))
    body = inversion_span + wait_ti.delay + len(spokes) * esp
    if tr - body < raster - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{(body + raster) * 1e3:.3f} ms one shot takes"
        )
    wait_recovery = pp.make_delay(pp.round_to_raster(tr - body, raster))

    played = [None] * n_dummy + list(range(n_z))
    schedule = pp.make_rf_spoiling_schedule(
        len(played) * len(spokes), increment=np.deg2rad(RF_SPOILING_INCREMENT_DEG)
    ).reshape(len(played), len(spokes))

    seq, labels = pp.Sequence(system), sequences.Labels()
    for partition, phases in zip(played, schedule, strict=True):
        z = n_z // 2 if partition is None else partition
        encode = encoding[z]
        if partition is None:
            flags = {"ONCE": 1}
        else:
            flags = {"ONCE": 0, "PAR": z, "IMA": False} if n_dummy else {"PAR": z}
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
                seq.add_block(
                    gx, gy, encode, adc, *labels(LIN=spoke), rotations[z][spoke]
                )
            seq.add_block(gz_spoil)
        seq.add_block(wait_recovery)

    definitions = {
        "FOV": [fov, fov, fov_z],
        "Matrix": [n, n, n_z],
        "Name": NAME,
        "TE": rf_block - (rf.delay + rf.center) + lead + 0.5 * readout_time,
        "TR": body + wait_recovery.delay,
        "TI": ti_floor + wait_ti.delay,
        "NumSpokes": len(angles),
    }
    for key, value in definitions.items():
        seq.set_definition(key, value)
    return seq


# %%
# Function call
# -------------
#
# The scanner is a separate argument because the same protocol runs on
# different scanners, and one scanner supports many protocols. The lesson-1
# system is passed explicitly; if omitted, the function uses pp.Opts().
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
seq = radial_mprage(system, ry=3)
ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

# %%
# And on the system you settled on in lesson 7, with another protocol:
system = pp.Opts(
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
seq = radial_mprage(system, ti=1.1, tr=3.5, n_z=8, ry=3)
ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

# %%
# Requests shorter than the minimum duration raise a ValueError that
# reports the limiting interval:
try:
    radial_mprage(system, tr=1.5)
except ValueError as error:
    print(error)

# %%
# Protocol
# --------
#
# :func:`~pypulseqpp.sequences.protocol_parameters` reads the protocol of a sequence
# function: the type and default of each parameter from the signature, its
# unit and description from the docstring. A protocol editor can therefore
# generate its form from the same interface used to design the sequence.
for name, parameter in sequences.protocol_parameters(radial_mprage).items():
    print(
        f"{name:20} {parameter.type.__name__:6} {parameter.unit:8} {parameter.default}"
    )

# %%
# Command-line interface
# ----------------------
#
# :func:`pypulseqpp.cli.run` builds a command line from the same signature:
# one option per protocol parameter, with the docstring as its help, and
# options for the gradient limits from which it builds ``system``. A script
# that ends with
#
# .. code-block:: python
#
#    if __name__ == "__main__":
#        raise SystemExit(cli.run(radial_mprage, sys.argv[1:]))
#
# runs as ``python radial_mprage.py --ti 1.1 -o mprage.seq``. Its help
# text:
import contextlib

from pypulseqpp import cli

with contextlib.suppress(SystemExit):
    cli.run(radial_mprage, ["--help"])

# %%
# File output
# -----------
#
# :func:`~pypulseqpp.io.write` writes what the function returns, and
# returns the paths it wrote. A function may also return a list of
# sequences, prescans first and the main sequence last; ``write`` then
# writes one file each, linked in order through the ``NextSequence``
# definition.
from pathlib import Path
from tempfile import mkdtemp

folder = Path(mkdtemp())
written = pp.io.write(seq, folder / "radial_mprage.seq")
print([Path(path).name for path in written])

# %%
# Shipped sequences
# -----------------
#
# Every sequence in :doc:`/sequences` is a function of this kind, in its own
# module of ``pypulseqpp.sequences``, and the module itself is callable as the
# function. The custom function implements the same acquisition family with fewer
# parameters, and for the same protocol it plays the same scan:
shipped = sequences.mprage_stack_of_stars3D_sequence(
    system, fov=220e-3, n=128, fov_z=80e-3, n_z=8, ti=1.1, tr=3.5, ry=3
)
yours = seq.evaluate_labels(evolution="adc")
reference = shipped.evaluate_labels(evolution="adc")
print(
    "same counters:",
    all(np.array_equal(yours[k], reference[k]) for k in ("PAR", "LIN")),
)
print(
    f"scan time: yours {seq.duration()[0]:.3f} s, shipped {shipped.duration()[0]:.3f} s"
)

# %%
# Its other parameters, from partial Fourier to the excitation pulse, are
# read the same way:
protocol = sequences.protocol_parameters(sequences.mprage_stack_of_stars3D_sequence)
print(f"{len(protocol)} parameters:", ", ".join(protocol))

# %%
# Pulserver, which runs these sequences on a scanner, builds its protocol
# editor from the same record, and calls the function with what the user
# prescribed.
#
# Exercise
# --------
#
# Turn the lesson-6 radial MPRAGE script into a reusable sequence function
# that returns a ``Sequence``:
#
# .. code-block:: text
#
#    radial_mprage(system=None, *, fov, n, fov_z, n_z,
#                  flip_angle_deg, ti, tr, ry, n_dummy)
#
# When ``system`` is ``None``, use ``pp.Opts()`` with limits of 80 mT/m and
# 200 T/m/s. Document every parameter in a NumPy Parameters section
# and give its unit in parentheses. Raise ``ValueError`` with the minimum
# feasible value when TI or TR is too short. Set the Name, FOV, Matrix,
# TE, TR, TI and NumSpokes definitions, expose the function on the command
# line with ``pypulseqpp.cli.run``, and compare it with
# ``mprage_stack_of_stars3D_sequence``.
