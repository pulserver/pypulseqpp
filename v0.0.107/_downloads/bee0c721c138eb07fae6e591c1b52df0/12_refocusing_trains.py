r"""
============================
Refocusing flip-angle trains
============================

Long fast-spin-echo (FSE) trains with 180° refocusing pulses exhibit
T2-dependent signal decay along the train. Variable refocusing angles
introduce stimulated-echo pathways that can sustain the transverse signal
and reduce RF energy. The resulting contrast need not match that of a
conventional spin echo at the same TE. This Tour compares four refocusing
schedules, integrated RF power, simulated echo amplitudes for white matter
and CSF, and contrast-equivalent echo times.

**Learning objectives**

- Design constant, TRAPS, Busse and PD-target refocusing trains.
- Simulate the echo-train signal of white matter and CSF with blochsim.
- Compare the RF energy of the trains.
- Read the contrast-equivalent TE of each echo with :func:`pypulseqpp.calc_fse_effective_te`.

**Prerequisites:** lessons 3 and 9 of the :doc:`course </examples/course>`.

The trains are played by the 3D FSE of the :doc:`sequence catalogue
</sequences>`.
"""

# sphinx_gallery_start_ignore
import warnings

# blochsim's simulator is compiled with torch.jit.script, which newer torch
# releases flag as deprecated; the warning concerns torch, not this sequence.
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore
import numpy as np

import pypulseqpp as pp

TRAIN_LENGTH = 120
ECHO_SPACING = 4e-3  # s

# %%
# Four trains
# -----------
#
# Each schedule specifies one refocusing flip angle (rad) per echo.
#
# - Constant 180° refocusing (CPMG).
# - :func:`~pypulseqpp.make_traps_schedule` (TRAPS, Hennig et al.) starts with high refocusing angles and approaches a target angle, here 120°.
# - :func:`~pypulseqpp.make_busse_schedule` (Busse et al.) uses inverse extended phase graphs (EPG) to design a schedule with low early refocusing angles and progressively increasing angles later in the train.
# - :func:`~pypulseqpp.make_pd_target_schedule` uses relaxation-aware inverse EPG to design a schedule for a proton-density-weighted signal target.

trains = {
    "constant 180°": np.full(TRAIN_LENGTH, np.pi),
    "TRAPS 120°": pp.make_traps_schedule(TRAIN_LENGTH, np.deg2rad(120.0)),
    "Busse": pp.make_busse_schedule(TRAIN_LENGTH),
    "PD target": pp.make_pd_target_schedule(TRAIN_LENGTH, ECHO_SPACING),
}

# %%
# RF energy
# ---------
#
# The energy of a refocusing pulse of fixed shape and duration scales with
# the square of its flip angle, so the sum of squared angles, relative to the
# constant 180° train, is the relative RF energy of a train.

for name, angles in trains.items():
    energy = np.sum(np.asarray(angles) ** 2) / (TRAIN_LENGTH * np.pi**2)
    print(f"{name:>14}: {energy:.2f} of the constant 180° train")

# %%
# Echo-train signal
# -----------------
#
# The `blochsim <https://pulserver.github.io/blochsim/latest/>`_ FSE
# simulator uses EPG to account for stimulated-echo pathways. Flip angles are
# passed in degrees and relaxation times and echo spacing in ms. The two
# illustrative tissues are white matter (T1 = 850 ms, T2 = 70 ms) and CSF (T1
# = 4000 ms, T2 = 1500 ms).
from blochsim.simulators import FSESimulator

TISSUES = {"white matter": (850.0, 70.0), "CSF": (4000.0, 1500.0)}


def echo_signal(angles, t1, t2):
    """Magnitude of every echo of the train, after a 90° excitation."""
    train = FSESimulator(flip=np.rad2deg(angles), ESP=1e3 * ECHO_SPACING)
    return np.abs(np.asarray(train.simulate(T1=t1, T2=t2))).ravel()


signals = {
    name: {tissue: echo_signal(angles, *values) for tissue, values in TISSUES.items()}
    for name, angles in trains.items()
}

# sphinx_gallery_start_ignore
echo_time = 1e3 * ECHO_SPACING * np.arange(1, TRAIN_LENGTH + 1)
figure, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 2.9), layout="constrained")
for name, angles in trains.items():
    (line,) = axes[0].plot(echo_time, np.rad2deg(angles), lw=1.2, label=name)
    for axis, tissue in zip(axes[1:], TISSUES, strict=True):
        axis.plot(echo_time, signals[name][tissue], lw=1.2, color=line.get_color())
axes[0].set_ylabel("refocusing angle (°)")
for axis, title in zip(axes, ("angles", *TISSUES), strict=True):
    axis.set_title(title, fontsize="medium")
    axis.set_xlabel("echo time (ms)")
axes[1].set_ylabel(r"$|M_{xy}|$")
figure.legend(loc="outside lower center", ncols=4)
# sphinx_gallery_end_ignore

# %%
# In white matter, the constant-angle and TRAPS trains show pronounced signal
# decay. The Busse schedule sustains signal over a longer interval. In CSF,
# the Busse signal initially decreases and subsequently recovers as the
# refocusing angles increase. Lower refocusing angles transfer magnetisation
# into longitudinal pathways, which relax with T1 and contribute to later
# stimulated echoes.

# %%
# Contrast-equivalent echo time
# -----------------------------
#
# An echo in a variable-flip-angle FSE train can have weaker T2 weighting
# than a conventional spin echo at the same echo time.
# :func:`~pypulseqpp.calc_fse_effective_te` computes the equivalent TE in a
# constant-180° train, based on the contrast between two reference tissues.
# For T2 weighting, a 3D FSE can assign central k-space to the echo having
# the desired equivalent TE.

effective = {
    name: np.asarray(pp.calc_fse_effective_te(angles, ECHO_SPACING))
    for name, angles in trains.items()
}
centre = TRAIN_LENGTH // 2
print(f"echo {centre + 1}, acquired at {1e3 * ECHO_SPACING * (centre + 1):.0f} ms:")
for name, values in effective.items():
    print(f"{name:>14}: effective TE {1e3 * values[centre]:.0f} ms")

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.0), layout="constrained")
for name, values in effective.items():
    axis.plot(echo_time, 1e3 * values, lw=1.2, label=name)
axis.set_xlabel("echo time (ms)")
axis.set_ylabel("effective TE (ms)")
figure.legend(loc="outside right upper")
# sphinx_gallery_end_ignore

# %%
# For constant 180° pulses, contrast-equivalent TE matches actual TE. For the
# Busse schedule, the calculated equivalent TE is substantially shorter than
# the actual TE for intermediate echoes. This supports selection of a
# central-k-space echo by its contrast rather than timing alone.
