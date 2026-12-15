r"""
============================
Refocusing flip-angle trains
============================

A 3D fast spin echo acquires a hundred or more echoes per excitation. With
180° refocusing pulses the signal decays with T2 over the train and the RF
energy grows with its length; with lower, varying angles the stimulated echoes
sustain the signal and the energy falls, at the price of a contrast that no
longer follows the echo time. pypulseqpp designs four such trains. This Tour
compares their angles, their RF energy, the signal of two tissues along the
train, and the contrast-equivalent echo time of each echo.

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
# All schedules are in radians, one angle per echo.
#
# - Constant 180° refocusing, the CPMG train.
# - :func:`~pypulseqpp.make_traps_schedule` (TRAPS, Hennig et al.) starts
#   high and settles on a target angle, here 120°.
# - :func:`~pypulseqpp.make_busse_schedule` (Busse et al.) drops to a low
#   angle after a few startup echoes and rises again towards the end, so that
#   the signal of a long-T2 tissue stays nearly flat over the train; it is
#   designed by inverse extended phase graphs (EPG).
# - :func:`~pypulseqpp.make_pd_target_schedule` designs, by
#   relaxation-aware inverse EPG, the train whose signal follows a target
#   suited to proton-density weighting.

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
# The signal of each echo is simulated with the EPG fast spin echo simulator
# of `blochsim <https://pulserver.github.io/blochsim/latest/>`_, which carries
# the stimulated echoes that angles below 180° produce. Angles are passed in
# degrees and times in ms. White matter (T1 850 ms, T2 70 ms) and CSF
# (T1 4000 ms, T2 1500 ms) bracket the T2 range of the brain.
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
# Under the constant and TRAPS trains white matter has decayed to a few
# percent by the middle of the train; under the Busse train it decays far
# more slowly. CSF dips after the startup echoes of the Busse train and
# recovers as the angles rise: the low angles store magnetisation along
# ``z``, where it relaxes with T1 instead of T2, and the rising end of the
# train returns it to the transverse plane.

# %%
# Contrast-equivalent echo time
# -----------------------------
#
# An echo acquired late in a low-angle train carries less T2 weighting than
# its echo time suggests. :func:`~pypulseqpp.calc_fse_effective_te` returns,
# for every echo, the echo time of a 180° train that gives the same contrast
# between two reference tissues. A 3D FSE acquires the k-space centre at the
# echo whose effective TE is the prescribed TE.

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
# The constant train's effective TE equals the echo time. The middle echo of
# the Busse train, acquired at 244 ms, has the contrast of a 96 ms spin echo:
# a 3D FSE with this train places the k-space centre there for a T2-weighted
# image, and fills the rest of k-space from a train that still carries
# signal at both of its ends.
