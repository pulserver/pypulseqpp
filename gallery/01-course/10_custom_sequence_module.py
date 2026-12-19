r"""
==========================
10. Custom sequence module
==========================

Extend the sequence-module interface with a T2 preparation: RF pulses
transfer longitudinal magnetisation into the transverse plane, refocus
it during a prescribed echo time and restore the T2-weighted
magnetisation along z.

Substitute this preparation for the inversion of the previous lesson and
compare its sensitivity to B1 and off-resonance with the shipped adiabatic
:class:`~pypulseqpp.sequences.T2Preparation`.

**Learning objectives**

- Subclass :class:`~pypulseqpp.sequences.RfModule` and implement
  ``init_module``: build ``self.seq`` and set ``self.center``.
- Time a train of pulses by their centres, on the block raster.
- Swap a preparation in your sequence function without touching its loop.
- Simulate how a preparation responds to errors in the transmit field and
  the resonance frequency.

Previous: :doc:`09_sequence_modules`. This is the last lesson of the course;
the Tours and the :doc:`/sequences` catalogue go further from here.
"""

# sphinx_gallery_start_ignore
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import SIGNED

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
warnings.filterwarnings("ignore", message="Specified RF delay")
# sphinx_gallery_end_ignore

# %%
# T2 preparation
# --------------
#
# A four-hard-pulse T2 preparation uses the following pulse train:
#
# 1. a 90° pulse about x tips the magnetisation into the transverse plane;
# 2. two 180° pulses about y, a quarter and three quarters of the way
#    through the echo time, refocus static off-resonance in the ideal-pulse
#    limit; the phase arrangement also reduces some RF amplitude errors;
# 3. a 90° pulse about -x, at the echo time, stores it back along +z;
# 4. a crusher dephases whatever the pulses left in the transverse plane.
#
# The preparation echo time TE is measured between the centers of the first
# and last RF pulses. For ideal rotations, complete refocusing and negligible
# longitudinal recovery during the preparation, the final longitudinal
# magnetization is weighted by :math:`e^{-\mathrm{TE}/T_2}`. The subsequent
# imaging excitation converts this prepared magnetization into transverse signal.
#
# Module class
# ------------
#
# Subclass :class:`~pypulseqpp.sequences.SequenceModule`, or
# :class:`~pypulseqpp.sequences.RfModule` for an RF module, and implement
# ``init_module``. It constructs the sequence in ``self.seq`` and sets
# the temporal reference ``self.center``, here the centre of the storage
# pulse. The module exposes its local event variables as named attributes.
import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences


class HardT2Preparation(sequences.RfModule):
    """T2 preparation of hard pulses: 90 x, 180 y, 180 y, 90 -x, crusher.

    Parameters
    ----------
    system : pypulseqpp.Opts
        System limits.
    echo_time_s : float
        Preparation echo time (s), from the first pulse centre to the last.
    pulse_duration_s : float, default=0.5e-3
        Duration of a 90 degree pulse (s); a 180 is twice as long.
    voxel_size_m : float, default=1e-3
        Length the crusher dephases four cycles over (m).
    """

    def init_module(
        self, system, echo_time_s, *, pulse_duration_s=0.5e-3, voxel_size_m=1e-3
    ):
        tip_down = pp.make_block_pulse(
            np.pi / 2,
            duration=pulse_duration_s,
            delay=system.rf_dead_time,
            use="preparation",
            system=system,
        )
        refocus = pp.make_block_pulse(
            np.pi,
            duration=2 * pulse_duration_s,
            phase_offset=np.pi / 2,
            delay=system.rf_dead_time,
            use="refocusing",
            system=system,
        )
        tip_up = pp.make_block_pulse(
            np.pi / 2,
            duration=pulse_duration_s,
            phase_offset=np.pi,
            delay=system.rf_dead_time,
            use="preparation",
            system=system,
        )
        gz_spoil = pp.make_crusher(4.0, voxel_size_m, channel="z", system=system)[0]

        # Each pulse's centre from the start of its block, and the time from
        # its centre to the end of the block.
        def centre(rf):
            return rf.delay + pp.calc_rf_center(rf)[0]

        def tail(rf):
            return pp.ceil_to_raster(
                pp.calc_duration(rf), system.block_duration_raster
            ) - centre(rf)

        raster = system.block_duration_raster
        # Quantize the RF block start times against the same time origin
        # rather than rounding each successive interval independently.
        first_refocus = pp.round_to_raster(
            centre(tip_down) + echo_time_s / 4 - centre(refocus), raster
        )
        second_refocus = pp.round_to_raster(
            centre(tip_down) + 3 * echo_time_s / 4 - centre(refocus), raster
        )
        storage = pp.round_to_raster(
            centre(tip_down) + echo_time_s - centre(tip_up), raster
        )
        tip_span = pp.ceil_to_raster(pp.calc_duration(tip_down), raster)
        refocus_span = pp.ceil_to_raster(pp.calc_duration(refocus), raster)
        waits = (
            first_refocus - tip_span,
            second_refocus - first_refocus - refocus_span,
            storage - second_refocus - refocus_span,
        )
        if min(waits) < 0:
            raise ValueError("Preparation echo time is too short for the RF pulses")
        wait_first, wait_inner, wait_last = [
            pp.make_delay(pp.round_to_raster(wait, raster)) for wait in waits
        ]

        self.seq = pp.Sequence(system)
        self.seq.add_block(tip_down)
        self.seq.add_block(wait_first)
        self.seq.add_block(refocus)
        self.seq.add_block(wait_inner)
        self.seq.add_block(refocus)
        self.seq.add_block(wait_last)
        self.seq.add_block(tip_up)
        self.seq.add_block(gz_spoil)

        storing = (
            self.seq.duration()[0]
            - pp.ceil_to_raster(pp.calc_duration(gz_spoil), raster)
            - tail(tip_up)
        )
        self.center = storing
        self.echo_time = storing - centre(tip_down)


# %%
# The new module exposes the same timing and event interface as a shipped module.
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
preparation = HardT2Preparation(system, 50e-3, voxel_size_m=5e-3)
print(
    f"echo time {1e3 * preparation.echo_time:.2f} ms, "
    f"duration {1e3 * preparation.duration:.2f} ms, "
    f"events: {', '.join(sorted(vars(preparation.events)))}"
)
np.testing.assert_allclose(
    preparation.echo_time, 50e-3, atol=system.block_duration_raster / 2 + 1e-9, rtol=0
)
if not (preparation.seq.check_timing()[0]):
    raise AssertionError("Sequence invariant failed: preparation.seq.check_timing()[0]")
preparation.paper_plot()

# %%
# Interchangeable preparations
# ----------------------------
#
# Use the same sequence-function interface for either preparation. The
# block layout and timing reference come from ``prep.blocks``, ``prep.duration``
# and ``prep.center``. For inversion, ``ti`` denotes the interval from the
# inversion centre to the first excitation centre. For T2 preparation it
# denotes the interval from the storage pulse centre to the first excitation.
import math

GOLDEN_SHIFT = 2 / (1 + math.sqrt(5))  # of a half turn, per partition


def prepared_radial(
    system: pp.Opts | None = None,
    *,
    preparation: str = "inversion",
    t2_prep_te: float = 50e-3,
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
    """3D radial gradient echo on a stack of stars, one partition per preparation.

    Parameters
    ----------
    system : pypulseqpp.Opts, default=None
        System limits, held under 80 mT/m and 200 T/m/s. ``None`` is
        ``pypulseqpp.Opts()``.
    preparation : {'inversion', 't2'}, default='inversion'
        An adiabatic inversion, or a hard-pulse T2 preparation.
    t2_prep_te : float, default=0.05
        Echo time of the T2 preparation (s).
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
        Time from the preparation's centre to the first excitation's centre
        (s).
    tr : float, default=3.0
        Time between two preparations (s).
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
        If ``preparation`` is unknown, ``ti`` is shorter than the
        preparation takes, or the TR shorter than one shot.
    """
    if system is None:
        system = pp.Opts()
    system = pp.cap_system(system, max_grad=80.0, max_slew=200.0)
    raster = system.block_duration_raster

    voxel = min(fov / n, fov_z / n_z)
    if preparation == "inversion":
        prep = sequences.InversionPreparation(system, voxel_size_m=voxel)
    elif preparation == "t2":
        prep = HardT2Preparation(system, t2_prep_te, voxel_size_m=voxel)
    else:
        raise ValueError(
            f"preparation must be 'inversion' or 't2', got {preparation!r}"
        )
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

    ti_floor = prep.duration - prep.center + ro.rf.delay + ro.rf.center
    if ti < ti_floor + raster - 1e-9:
        raise ValueError(
            f"the requested TI of {ti * 1e3:.3f} ms is shorter than the "
            f"{(ti_floor + raster) * 1e3:.3f} ms the preparation takes"
        )
    wait_ti = pp.make_delay(pp.round_to_raster(ti - ti_floor, raster))
    body = prep.duration + wait_ti.delay + len(spokes) * ro.duration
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
        for i, block in enumerate(prep.blocks):
            seq.add_block(*block, *(labels(**flags) if i == 0 else ()))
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
        "Name": f"radial_{preparation}",
        "TE": ro.echo_time,
        "TR": body + wait_recovery.delay,
        "NumSpokes": len(angles),
    }
    for key, value in definitions.items():
        seq.set_definition(key, value)
    return seq


# %%
# Select either preparation when calling the sequence function:
mprage = prepared_radial(system, ry=3)
t2_prepared = prepared_radial(system, preparation="t2", ti=20e-3, ry=3)
for name, seq in [("inversion", mprage), ("T2 preparation", t2_prepared)]:
    ok, errors = seq.check_timing()
    if not ok:
        raise AssertionError(errors)
    print(f"{name:15} timing ok: {ok}, scan time {seq.duration()[0]:.1f} s")

t2_prepared.paper_plot(time_range=(0, 0.12))

# %%
# In the ideal preparation model, longitudinal magnetisation is attenuated by
# :math:`e^{-\mathrm{TE}/T_2}`. This gives the longest-T2 tissue (CSF here)
# the largest initial longitudinal magnetisation for equal M0; the actual
# image contrast also depends on recovery and the readout train.

# sphinx_gallery_start_ignore
for name, t2 in {"white matter": 70e-3, "grey matter": 100e-3, "CSF": 2.0}.items():
    print(
        f"{name:13} T2 {1e3 * t2:6.0f} ms, Mz after preparation {np.exp(-50e-3 / t2):.2f}"
    )
# sphinx_gallery_end_ignore

# %%
# Sensitivity to B1 and off-resonance
# ------------------------------------
#
# A preparation is played before every train, across the whole head, where
# the transmit field :math:`B_1` varies by tens of per cent and the resonance
# frequency by tens to hundreds of hertz. Without relaxation, an ideal
# preparation returns the magnetisation to :math:`M_z = 1` whatever the field.
# The figure below simulates the RF of your module, and of the shipped
# :class:`~pypulseqpp.sequences.T2Preparation`, over a range of both errors
# with :func:`~pypulseqpp.sim_bloch`:
shipped = sequences.T2Preparation(system, 50e-3, voxel_size_m=5e-3)

# sphinx_gallery_start_ignore
B1_SCALES = np.linspace(0.6, 1.4, 41)
OFFSETS = np.linspace(-250.0, 250.0, 41)
DT = 2e-6


def rf_waveform(module):
    """The module's RF as one complex waveform on a DT grid, in Hz."""
    total = sum(pp.calc_duration(*block) for block in module.blocks)
    waveform = np.zeros(round(total / DT), complex)
    start = 0.0
    for block in module.blocks:
        for event in block:
            if type(event).__name__ != "RfEvent":
                continue
            t = (np.arange(round(event.shape_dur / DT)) + 0.5) * DT
            samples = np.interp(t, event.t, event.signal.real) + 1j * np.interp(
                t, event.t, event.signal.imag
            )
            first = round((start + event.delay) / DT)
            waveform[first : first + len(t)] = samples * np.exp(1j * event.phase_offset)
        start += pp.calc_duration(*block)
    return waveform


def stored_mz(module):
    """Mz after the module, over B1 scale (rows) and off-resonance (columns)."""
    b1 = rf_waveform(module)
    scale, offset = np.meshgrid(B1_SCALES, OFFSETS, indexing="ij")
    final = pp.sim_bloch(scale.reshape(-1, 1) * b1[None, :], offset.reshape(-1, 1), DT)
    return final[:, 2].reshape(scale.shape)


figure, axes = plt.subplots(
    1, 2, figsize=(PAGE_WIDTH, 3.0), layout="constrained", sharey=True
)
for axis, module, title in zip(
    axes,
    (preparation, shipped),
    ("hard pulses (yours)", "adiabatic (shipped)"),
    strict=True,
):
    image = axis.imshow(
        stored_mz(module),
        origin="lower",
        aspect="auto",
        extent=(OFFSETS[0], OFFSETS[-1], B1_SCALES[0], B1_SCALES[-1]),
        vmin=-1,
        vmax=1,
        cmap=SIGNED,
    )
    axis.set_title(title)
    axis.set_xlabel("off-resonance (Hz)")
axes[0].set_ylabel("$B_1$ scale")
figure.colorbar(image, ax=axes, label="$M_z$ after preparation")
plt.show()
# sphinx_gallery_end_ignore

# %%
# On resonance your hard-pulse train is robust to :math:`B_1`: the second
# 180° pulse undoes most of the error of the first. Off resonance, the
# refocusing is imperfect, the magnetisation it leaves behind precesses during
# the long waits, and the stored :math:`M_z` oscillates with the frequency,
# with a period of :math:`2/\mathrm{TE} = 40` Hz. The shipped preparation
# replaces the 90° pulses by adiabatic half passages and the 180° pulses by
# adiabatic full passages, whose rotation depends little on the field above a
# threshold, and it stays close to one over most of the range. The two
# modules share their structure and differ only in the pulses.
#
# Further reading
# ---------------
#
# The :doc:`/sequences` catalogue is a set of sequence functions written as in
# lessons 8 and 9, and the Tours treat individual topics in more depth.
#
# The course continues in the sister packages. The
# `blochsim <https://pulserver.github.io/blochsim/latest/>`_ course simulates the
# signal of a sequence built here, the
# `bartorch <https://pulserver.github.io/bartorch/stable/>`_ course reconstructs the
# acquired data, and the
# `pulserver <https://pulserver.github.io/pulserver/stable/>`_ course turns a
# sequence function into a scanner protocol with its reconstruction.
#
# Exercise
# --------
#
# Reproduce the design using the following requirements.
# Write a pypulseqpp RfModule HardT2Preparation(system, echo_time_s,
# pulse_duration_s=0.5e-3, voxel_size_m=1e-3): block pulses 90 x,
# 180 y, 180 y, 90 -x with the 180s at TE/4 and 3TE/4 (centre to
# centre, waits on the block raster), then a 4-cycle z crusher; center
# is the storing pulse's centre. Add a preparation parameter
# {'inversion', 't2'} to the lesson-9 radial MPRAGE function that picks
# InversionPreparation or this module, and compare the stored Mz of
# this module and the shipped T2Preparation over B1 0.6-1.4 and
# +-250 Hz with sim_bloch.
