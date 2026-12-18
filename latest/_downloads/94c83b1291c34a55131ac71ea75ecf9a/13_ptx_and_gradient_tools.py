r"""
====================================
Parallel transmit and gradient tools
====================================

Parallel-transmit (pTx) arrays provide additional degrees of freedom for RF
excitation through independent channel weights or waveforms. This Tour
compares static RF shimming with circularly polarised transmission using
synthetic 7 T coil maps, then designs a dynamic spokes pulse. It also
examines a minimum-duration gradient with nonzero endpoint amplitude and a
pair of wave-encoding gradients. An illustrative 50 mT/m, 200 T/m/s system
uses 2 µs RF and ADC rasters and 4 µs gradient and block rasters; RF and ADC
dead times and RF ringdown are omitted.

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

system = pp.Opts(
    B0=7.0,
    max_grad=50.0,
    grad_unit="mT/m",
    max_slew=200.0,
    slew_unit="T/m/s",
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
    rf_dead_time=0.0,
    rf_ringdown_time=0.0,
    adc_dead_time=0.0,
)

# %%
# Transmit field maps
# -------------------
#
# The synthetic B1+ maps model eight loops on a 13 cm radius. Field magnitude
# decreases with distance and the phase increases by :math:`2\pi d/\lambda`,
# with distance :math:`d` and wavelength :math:`\lambda=12` cm. The
# additional azimuthal phase models circular polarisation. The 24 cm grid and
# elliptical mask approximate a head cross-section; these maps are not
# measured coil maps.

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
# In the circularly polarised (CP) mode, equal-amplitude channel weights
# align the fields at the centre. :func:`~pypulseqpp.calc_rf_shim` estimates
# complex weights to improve combined magnitude uniformity over the mask.
# :func:`~pypulseqpp.make_rf_shim` represents the static shim as an extension
# of the RF block.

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
# The synthetic CP field is strongest at the centre. The optimised shim
# reduces spatial variation with eight independent complex weights, but does
# not produce a perfectly uniform magnitude.

# %%
# Spokes
# ------
#
# :func:`~pypulseqpp.make_spokes_pulse` generates slice-selective subpulses
# applied at distinct in-plane k-space locations, with independent complex
# weights for every transmit channel and subpulse. It returns an RF event
# containing all channel waveforms on a common time base, the selection and
# in-plane gradient events, and the rephasing gradients.
# :func:`~pypulseqpp.split_ptx_pulse` recovers the individual channel
# waveforms as one row per channel.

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
# The subpulse amplitudes and phases vary by channel. The plot shows four of
# the eight transmit waveforms.

# %%
# Shortest gradient between two amplitudes
# ----------------------------------------
#
# A gradient following another gradient may begin at a nonzero amplitude.
# :func:`~pypulseqpp.make_hexagon_gradient_area` computes a minimum-duration
# waveform with prescribed initial amplitude, final amplitude and integral
# area, returned as an extended trapezoid. Compare it with a separate ramp to
# zero followed by a conventional trapezoid.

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
# Wave-CAIPI combines approximately sinusoidal waveforms in quadrature on the
# two phase-encoding axes during readout, yielding a corkscrew trajectory and
# spreading the aliasing of an accelerated 3D scan across the readout axis.
# :func:`~pypulseqpp.make_wave_gradients` generates balanced wave-encoding
# gradients with tapering. Scaling the pair down does not change the required
# net rephasing gradient area. This demonstration omits the readout
# prephaser, so kx begins near zero.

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
