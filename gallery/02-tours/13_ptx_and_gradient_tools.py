r"""
====================================
Parallel transmit and gradient tools
====================================

At 7 T the RF wavelength in tissue is comparable to the head, and a single
transmit mode leaves a bright centre and dark periphery. A parallel-transmit
(pTx) array drives each channel with its own weight (static RF shimming) or
its own waveform (dynamic pTx). This Tour shims an illustrative eight-channel
array, designs a spokes pulse, and then designs two gradient shapes that
the trapezoid of the course cannot: the shortest lobe that starts from a
non-zero amplitude, and the wave-CAIPI corkscrew.

**Learning objectives**

- Combine per-channel B1+ maps in the circularly polarised mode and with an RF shim from :func:`pypulseqpp.calc_rf_shim`.
- Design a spokes pTx pulse with :func:`pypulseqpp.make_spokes_pulse` and read its channels with :func:`pypulseqpp.split_ptx_pulse`.
- Design a minimum-duration gradient between non-zero amplitudes with :func:`pypulseqpp.make_hexagon_gradient_area`.
- Add wave-encoding gradients to a readout with :func:`pypulseqpp.make_wave_gradients`.

**Prerequisites:** lessons 1, 3 and 7 of the :doc:`course </examples/course>`.

Pulse and gradient design is described in
:doc:`/explanations/rf-and-gradient-design`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import MAGNITUDE

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore
import numpy as np

import pypulseqpp as pp

system = pp.cap_system(pp.Opts(B0=7.0), max_grad=80.0, max_slew=200.0)

# %%
# Transmit field maps
# -------------------
#
# The B1+ maps of a real array come from a calibration scan. Here each of
# eight loops on a 13 cm radius contributes a field that falls with distance
# and advances in phase by :math:`2\pi d / \lambda` over a 12 cm wavelength,
# with the loop's azimuth added as the phase of a circularly polarised array.
# The maps are relative, on a 24 cm grid; the mask is an elliptical head.

N_CHANNELS, GRID, FOV = 8, 48, 0.24
WAVELENGTH, RADIUS = 0.12, 0.13

x = np.linspace(-FOV / 2, FOV / 2, GRID)
X, Y = np.meshgrid(x, x, indexing="ij")
azimuth = 2 * np.pi * np.arange(N_CHANNELS) / N_CHANNELS
distance = np.hypot(
    X - RADIUS * np.cos(azimuth)[:, None, None],
    Y - RADIUS * np.sin(azimuth)[:, None, None],
)
b1_maps = (
    0.05
    / (distance + 0.03)
    * np.exp(1j * (azimuth[:, None, None] - 2 * np.pi * distance / WAVELENGTH))
)
mask = np.hypot(X, Y / 0.8) < 0.09

# %%
# RF shimming
# -----------
#
# The circularly polarised (CP) mode drives every channel at equal amplitude
# with the phase that aligns all loops at the centre. :func:`~pypulseqpp.calc_rf_shim`
# fits per-channel complex weights whose combined field has a uniform
# magnitude over the mask; a static shim is played with
# :func:`~pypulseqpp.make_rf_shim` as an extension of the pulse's block.

cp_weights = np.exp(-1j * azimuth)
cp = np.abs(np.tensordot(cp_weights, b1_maps, axes=1))
shim_weights = pp.calc_rf_shim(b1_maps, mask, target=cp[mask].mean())
shimmed = np.abs(np.tensordot(shim_weights, b1_maps, axes=1))
for name, field in (("CP mode", cp), ("RF shim", shimmed)):
    inside = field[mask]
    print(f"{name}: coefficient of variation {inside.std() / inside.mean():.2f}")

# sphinx_gallery_start_ignore
figure, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.0), layout="constrained")
top = max(cp[mask].max(), shimmed[mask].max())
for axis, (name, field) in zip(
    axes, (("CP mode", cp), ("RF shim", shimmed)), strict=True
):
    image = axis.imshow(
        np.where(mask, field, np.nan).T,
        origin="lower",
        cmap=MAGNITUDE,
        vmin=0,
        vmax=top,
    )
    axis.set_title(name, fontsize="medium")
    axis.set_axis_off()
figure.colorbar(image, ax=axes, shrink=0.8, label="|B1+| (relative)")
# sphinx_gallery_end_ignore

# %%
# The CP mode concentrates the field at the centre; the shim spreads it
# across the head with one complex weight per channel. A static shim cannot
# flatten the field completely, because eight weights cannot match an
# arbitrary map.

# %%
# Spokes
# ------
#
# :func:`~pypulseqpp.make_spokes_pulse` adds degrees of freedom in time: a
# train of slice-selective sub-pulses, each at its own in-plane k-space
# position reached by blips, with its own weight on every channel. It returns
# one pTx RF event holding every channel's waveform on a shared time base,
# the slice lobes and blips for the pulse's block, and the rephasers for the
# block after. :func:`~pypulseqpp.split_ptx_pulse` reads the waveforms back,
# one row per channel.

rf, gradients, rephasers = pp.make_spokes_pulse(
    np.deg2rad(10.0), b1_maps, FOV, 5e-3, n_spokes=3, mask=mask, system=system
)
channels = pp.split_ptx_pulse(rf)
seq = pp.Sequence(system)
seq.add_block(rf, *gradients)
seq.add_block(*rephasers)
print(
    f"{channels.shape[0]} channels of {channels.shape[1]} samples, "
    f"{1e3 * rf.shape_dur:.2f} ms; timing {seq.check_timing()[0]}"
)

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 2.6), layout="constrained")
time = 1e3 * np.arange(channels.shape[1]) * system.rf_raster_time
for number, waveform in enumerate(channels[:4]):
    axis.plot(time, np.abs(waveform), lw=1.0, label=f"channel {number + 1}")
axis.set_xlabel("time (ms)")
axis.set_ylabel("|B1| (Hz)")
figure.legend(loc="outside right upper")
# sphinx_gallery_end_ignore

# %%
# Each spoke carries a different amplitude and phase per channel; four of the
# eight channels are drawn.

# %%
# Shortest gradient between two amplitudes
# ----------------------------------------
#
# A gradient that follows a readout often starts at the readout's amplitude.
# Ramping to zero and then playing a trapezoid wastes the ramp:
# :func:`~pypulseqpp.make_hexagon_gradient_area` designs the shortest
# waveform from ``grad_start`` to ``grad_end`` that encloses ``area``,
# returned as an extended trapezoid with its corner times and amplitudes.

start = 20e-3 * system.gamma  # 20 mT/m, in Hz/m
AREA = 1000.0  # 1/m

hexagon, corner_times, corner_amplitudes = pp.make_hexagon_gradient_area(
    "x", grad_start=start, grad_end=0.0, area=AREA, system=system
)
ramp_down = start / system.max_slew
trapezoid = pp.make_trapezoid("x", area=AREA - 0.5 * start * ramp_down, system=system)
print(
    f"hexagon {1e6 * pp.calc_duration(hexagon):.0f} us, "
    f"ramp then trapezoid {1e6 * (ramp_down + pp.calc_duration(trapezoid)):.0f} us"
)

# %%
# Wave encoding
# -------------
#
# Wave-CAIPI plays a sine and a cosine on the two phase-encoding axes during
# the readout, so that each readout traces a corkscrew and spreads the
# aliasing of an accelerated 3D scan along the readout.
# :func:`~pypulseqpp.make_wave_gradients` designs the pair for one flat top,
# tapered and balanced so that scaling either to zero leaves the rewinders
# unchanged; it is made once and scaled per line. The readout below is
# played without its prephaser, so kx runs from zero.

readout = pp.make_trapezoid("x", flat_area=256 / FOV, flat_time=5.12e-3, system=system)
sine, cosine = pp.make_wave_gradients(
    readout.flat_time, 6, 8e-3, delay=readout.rise_time, system=system
)
adc = pp.make_adc(
    512, duration=readout.flat_time, delay=readout.rise_time, system=system
)
wave = pp.Sequence(system)
wave.add_block(readout, sine, cosine, adc)
k_adc = wave.calculate_kspace()[0]
print(f"corkscrew radius {np.abs(k_adc[1]).max():.0f} 1/m along y")

# sphinx_gallery_start_ignore
figure = plt.figure(figsize=(PAGE_WIDTH, 3.0), layout="constrained")
axis = figure.add_subplot(1, 2, 1)
waves = wave.waveforms_and_times()[0]
for channel, label in zip(waves, ("x", "y", "z"), strict=True):
    if np.size(channel):
        axis.plot(
            1e3 * channel[0], 1e3 * channel[1] / system.gamma, lw=1.0, label=label
        )
axis.set_xlabel("time (ms)")
axis.set_ylabel("gradient (mT/m)")
axis.legend()
axis = figure.add_subplot(1, 2, 2, projection="3d")
axis.plot(*k_adc, lw=1.0)
axis.set_xlabel("kx (1/m)")
axis.set_ylabel("ky (1/m)")
axis.set_zlabel("kz (1/m)")
# sphinx_gallery_end_ignore
