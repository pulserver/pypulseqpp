r"""
===================
9. Sequence modules
===================

The inversion preparation, slab-selective excitation, radial readout and
partition encoding of lesson 8 are reusable components. A sequence
module designs its RF and gradient events from physical parameters and
provides the corresponding block layout and timing reference.

Rebuild the MPRAGE with an inversion preparation, a slab excitation
and a stack-of-stars readout. The sequence function assembles those
blocks according to the required sampling order.

**Learning objectives**

- Design the inversion, the excitation and the readout with
  :class:`~pypulseqpp.sequences.InversionPreparation`,
  :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` and
  :class:`~pypulseqpp.sequences.RadialStackReadout`.
- Read a module's events, its blocks, its duration and its ``center``, and
  place the inversion time from them.
- Play a module's blocks in your loop, scaling, dropping or turning their
  events per shot, as the shipped sequences do.

Previous: :doc:`08_sequence_functions`. Next:
:doc:`10_custom_sequence_module`, where you write a module of your own.
"""

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore", message="Specified RF delay")
# sphinx_gallery_end_ignore

# %%
# Modules
# -------
#
# The modules take the system limits and their own design parameters.
# The inversion uses the crusher voxel dimension, the excitation uses
# flip angle and slab thickness, and the readout uses the excitation,
# FOV and matrix size along each encoded dimension.
#
# - :class:`~pypulseqpp.sequences.InversionPreparation`: 10 ms hyperbolic
#   secant inversion pulse and four-cycle crusher.
# - :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation`: two-pass
#   SLR excitation with slab rephaser included in the selection gradient.
# - :class:`~pypulseqpp.sequences.RadialStackReadout`: balanced spoke,
#   partition encode and rewinder, and fixed-axis z spoiler.
import math

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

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
FOV, N, FOV_Z, N_Z = 220e-3, 128, 80e-3, 16

inversion = sequences.InversionPreparation(
    system, voxel_size_m=min(FOV / N, FOV_Z / N_Z)
)
excitation = sequences.SpatialSelectiveExcitation(
    system, 9.0, FOV_Z, duration_s=3e-3, time_bw_product=4.0, is_slab=True
)
readout = sequences.RadialStackReadout(
    system,
    excitation.rf,
    excitation.gz,
    fov=FOV,
    matrix=N,
    fov_z=FOV_Z,
    matrix_z=N_Z,
    oversampling=2.0,
    spoiling_cycles=4.0,
    voxel_size_m=FOV_Z / N_Z,
)

# %%
# Module interface
# ----------------
#
# Modules expose their events as named attributes and the corresponding
# ordered layout as ``blocks``. The ``duration`` is the elapsed block
# time; ``center`` is a module-specific timing reference, such as the RF
# centre for excitation and inversion or the echo for the readout.
for name, module in [
    ("inversion", inversion),
    ("excitation", excitation),
    ("readout", readout),
]:
    print(
        f"{name:10} events {', '.join(sorted(vars(module.events))):45} "
        f"{len(module.blocks)} blocks, {1e3 * module.duration:5.2f} ms, "
        f"center at {1e3 * module.center:5.2f} ms"
    )

# %%
# The readout's blocks open with the pulse it was given, so one spoke of your
# train is exactly ``readout.blocks``: the excitation; the spoke with its ADC
# and, on z, ``gz_enc``, the partition encoding before the plateau and its
# rewinder after it; and the spoiler. It also reports what it achieved:
print(
    f"TE {1e3 * readout.echo_time:.2f} ms, spoke spacing {1e3 * readout.duration:.2f} ms, "
    f"sampling rate {readout.bandwidth_hz / 1e3:.0f} kHz"
)
readout.paper_plot()

# %%
# ``gz_enc`` encodes the outermost partition and rewinds it. You scale it to
# each partition with :func:`~pypulseqpp.scale_grad`, as you scaled the phase
# encoding in lesson 1; both lobes scale together, so every partition leaves
# zero net moment on z. ``gy`` is the spoke at zero amplitude, for the
# rotation extension of lesson 5.
#
# Sequence function
# -----------------
#
# The sequence function now uses three modules. After each excitation,
# assemble the remaining readout blocks in their specified order:
# substitute the precomputed partition-encoding event, omit the ADC
# for dummy excitations and apply the precomputed rotation to blocks
# containing in-plane gradients only. Calculate TI from the inversion
# reference centre and duration, the wait and the excitation centre.
NAME = "radial_mprage"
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
    system = pp.cap_system(system, max_grad=80.0, max_slew=200.0)
    raster = system.block_duration_raster

    inv = sequences.InversionPreparation(system, voxel_size_m=min(fov / n, fov_z / n_z))
    exc = sequences.SpatialSelectiveExcitation(
        system,
        flip_angle_deg,
        fov_z,
        duration_s=3e-3,
        time_bw_product=4.0,
        is_slab=True,
    )
    ro = sequences.RadialStackReadout(
        system,
        exc.rf,
        exc.gz,
        fov=fov,
        matrix=n,
        fov_z=fov_z,
        matrix_z=n_z,
        oversampling=2.0,
        spoiling_cycles=4.0,
        voxel_size_m=fov_z / n_z,
    )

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
    encoding = [
        pp.scale_grad(ro.gz_enc, (z - n_z // 2) / (n_z / 2)) for z in range(n_z)
    ]

    inversion_tail = inv.duration - (inv.rf_prep.delay + inv.rf_prep.center)
    ti_floor = inversion_tail + ro.rf.delay + ro.rf.center
    if ti < ti_floor + raster - 1e-9:
        raise ValueError(
            f"the requested TI of {ti * 1e3:.3f} ms is shorter than the "
            f"{(ti_floor + raster) * 1e3:.3f} ms the inversion takes"
        )
    wait_ti = pp.make_delay(pp.round_to_raster(ti - ti_floor, raster))
    body = inv.duration + wait_ti.delay + len(spokes) * ro.duration
    if tr - body < raster - 1e-9:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{(body + raster) * 1e3:.3f} ms one shot takes"
        )
    wait_recovery = pp.make_delay(pp.round_to_raster(tr - body, raster))

    played = [None] * n_dummy + list(range(n_z))
    schedule = pp.make_rf_spoiling_schedule(
        len(played) * len(spokes), increment=np.deg2rad(117.0)
    ).reshape(len(played), len(spokes))

    seq, labels = pp.Sequence(system), sequences.Labels()
    for partition, phases in zip(played, schedule, strict=True):
        acquire = partition is not None
        z = partition if acquire else n_z // 2
        encoded = {id(ro.gz_enc): encoding[z]}
        if acquire:
            flags = {"ONCE": 0, "PAR": z, "IMA": False} if n_dummy else {"PAR": z}
        else:
            flags = {"ONCE": 1}
        seq.add_block(inv.rf_prep, *labels(**flags))
        seq.add_block(inv.gz_spoil)
        seq.add_block(wait_ti)
        for spoke, phase in zip(spokes, phases, strict=True):
            exc.rf.phase_offset = phase
            ro.adc.phase_offset = phase
            seq.add_block(exc.rf, exc.gz)
            for block in ro.blocks[1:]:
                events = [
                    encoded.get(id(event), event)
                    for event in block
                    if acquire or event is not ro.adc
                ]
                if acquire and any(event is ro.adc for event in block):
                    events += labels(LIN=spoke)
                if any(getattr(e, "channel", None) in ("x", "y") for e in events):
                    events.append(rotations[z][spoke])
                seq.add_block(*events)
        seq.add_block(wait_recovery)

    definitions = {
        "FOV": [fov, fov, fov_z],
        "Matrix": [n, n, n_z],
        "Name": NAME,
        "TE": ro.echo_time,
        "TR": body + wait_recovery.delay,
        "TI": ti_floor + wait_ti.delay,
        "NumSpokes": len(angles),
    }
    for key, value in definitions.items():
        seq.set_definition(key, value)
    return seq


# %%
# The sequence function specifies the inversion-to-excitation timing and
# the order of partitions and spokes; event design is delegated to the modules.
seq = radial_mprage(system, ry=3)
ok, errors = seq.check_timing()
if not ok:
    raise AssertionError(errors)
print(f"timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

start = (
    3.0
    + inversion.duration
    + pp.round_to_raster(
        0.9 - (inversion.duration - inversion.center) - excitation.center,
        system.block_duration_raster,
    )
)
seq.paper_plot(time_range=(start, start + 3 * readout.duration))

# %%
# Shipped MPRAGE
# --------------
#
# The shipped
# :func:`~pypulseqpp.sequences.mprage_stack_of_stars3D_sequence` is this
# function grown to a full protocol: it chooses the excitation with
# :func:`~pypulseqpp.sequences.make_excitation` (a slab, a non-selective or a
# water-selective pulse), undersamples partitions with calibration, shifts the
# partitions' angles by a choice of fraction, plays navigators in the
# recovery, and writes the definitions a reconstruction reads. Its loop is
# yours, and for the same protocol it plays the same scan:
shipped = sequences.mprage_stack_of_stars3D_sequence(
    system, fov=FOV, n=N, fov_z=FOV_Z, n_z=N_Z, ti=0.9, tr=3.0, ry=3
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
same_blocks = all(
    np.array_equal(seq.get_block(i).gx.waveform, shipped.get_block(i).gx.waveform)
    for i in range(1, 400)
    if seq.get_block(i).gx is not None
)
print("same in-plane waveforms over the first shot:", same_blocks)

# %%
# Reading its source is the next step from here:
#
# .. code-block:: python
#
#    import inspect
#
#    print(inspect.getsource(sequences.mprage_stack_of_stars3D_sequence))
#
# Specification
# -------------
#
# Reproduce the sequence using these design requirements:
#
# .. code-block:: text
#
#    Rewrite the lesson-8 radial_mprage sequence function with pypulseqpp
#    sequence modules: InversionPreparation (crusher voxel = smallest voxel
#    side), SpatialSelectiveExcitation(is_slab=True, 3 ms, TBW 4) and
#    RadialStackReadout (2x oversampling, 4-cycle spoiler across one partition). Play the
#    readout's blocks[1:] per spoke with gz_enc scaled to the partition,
#    the ADC dropped from dummies, LIN on the ADC block and the spoke's
#    rotation on every in-plane block; place TI and the recovery from the
#    modules' duration and centres; compare with
#    mprage_stack_of_stars3D_sequence.
