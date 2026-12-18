r"""
==========================
RF pulses and preparations
==========================

This Tour compares the simulated magnetisation profiles of single-slice,
simultaneous multi-slice and spectral-spatial excitation pulses,
fat-selective saturation and inversion preparations, and an off-resonant
magnetisation-transfer pulse. The comparison includes integrated RF power
and peak amplitude. The illustrative 3 T system uses 50 mT/m and 200 T/m/s
limits, 2 µs RF and ADC rasters, and 4 µs gradient and block rasters; RF and
ADC dead times and RF ringdown are omitted.

**Learning objectives**

- Design simultaneous multi-slice and spectral-spatial excitations.
- Design fat saturation, fat inversion (SPAIR) and magnetisation-transfer preparations.
- Read each design's profile along position or off-resonance with :func:`pypulseqpp.plot.plot_rf`.
- Compare the RF energy the designs deposit.

**Prerequisites:** lessons 1, 6 and 9 of the :doc:`course </examples/course>`.

The pulse designs are described in :doc:`/explanations/rf-and-gradient-design`.
"""

import numpy as np

import pypulseqpp as pp
from pypulseqpp import sequences

system = pp.Opts(
    B0=3.0,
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

#: Fat-water chemical shift at this field (Hz): 3.45 ppm of the proton frequency.
FAT_SHIFT_HZ = 3.45e-6 * system.gamma * system.B0

# %%
# Slice excitation
# ----------------
#
# :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` creates a
# two-pass SLR excitation pulse, slice-selection gradient and slice-rephasing
# gradient. The plot shows transverse and longitudinal magnetisation versus
# position along z.

slice_ = sequences.SpatialSelectiveExcitation(system, 90.0, 5e-3)
pp.plot.plot_rf(slice_, plane="z", extent=15, plot_now=False)

# %%
# Simultaneous multi-slice
# ------------------------
#
# :class:`~pypulseqpp.sequences.SmsExcitation` sums frequency-shifted copies
# of a single-band SLR waveform. ``n_bands`` slices separated by
# ``slice_gap_m`` are excited simultaneously. Per-band phase modulation
# (``phases="quadratic"`` by default) reduces peak RF amplitude relative to
# coherent summation.

sms = sequences.SmsExcitation(
    system, 90.0, thickness_m=5e-3, slice_gap_m=20e-3, n_bands=3
)
pp.plot.plot_rf(sms, plane="z", extent=40, plot_now=False)

# %%
# Spectral-spatial excitation
# ---------------------------
#
# :class:`~pypulseqpp.sequences.SpspExcitation` combines short SLR subpulses
# with alternating-polarity slice-selection gradients to provide both spatial
# and spectral selectivity. Setting ``spectral_bandwidth_hz`` to the
# fat-water shift targets water excitation while suppressing fat excitation.
# The short subpulses require more gradient amplitude for a given slice
# thickness.

spsp = sequences.SpspExcitation(
    system, 20.0, thickness_m=20e-3, spectral_bandwidth_hz=FAT_SHIFT_HZ
)
print(f"{spsp.n_subpulses} subpulses, module {1e3 * spsp.duration:.2f} ms")
pp.plot.plot_rf(spsp, plane="f", extent=800, plot_now=False)

# %%
# Fat saturation and fat inversion
# --------------------------------
#
# Both preparations apply a frequency-selective RF pulse without a
# slice-selection gradient, followed by three-axis gradient spoiling.
# :class:`~pypulseqpp.sequences.FatSaturation` uses a nominal 110° flip angle
# by default, producing negative longitudinal fat magnetisation that recovers
# towards zero before excitation. :class:`~pypulseqpp.sequences.FatInversion`
# implements spectrally selective adiabatic inversion (SPAIR); inversion is
# relatively insensitive to :math:`B_1` variation above the adiabatic
# threshold.

fat_saturation = sequences.FatSaturation(system)
fat_inversion = sequences.FatInversion(system)
pp.plot.plot_rf(fat_saturation, plane="f", extent=800, plot_now=False)
pp.plot.plot_rf(fat_inversion, plane="f", extent=800, plot_now=False)

# %%
# Both simulated profiles target the fat resonance below water. At the centre
# of an ideal 110° saturation pulse, :math:`M_z = \cos(110^\circ)` for
# initially normalised longitudinal magnetisation. A resonance offset near
# the band edge reduces inversion or saturation efficiency. The adiabatic
# pulse has a more uniform inversion band in this simulation.

# %%
# Magnetisation transfer
# ----------------------
#
# :class:`~pypulseqpp.sequences.MtPreparation` creates an RF pulse with a
# large flip angle and frequency offset (500° and -1.5 kHz by default). The
# broad absorption spectrum of the macromolecular pool permits saturation at
# offsets beyond the narrow free-water resonance. Exchange between the pools
# affects observable free-water magnetisation; the plotted single-pulse
# profile alone does not model this exchange.

mt = sequences.MtPreparation(system)
pp.plot.plot_rf(mt, plane="f", extent=3000, plot_now=False)

# %%
# RF energy
# ---------
#
# :func:`pypulseqpp.calc_rf_power` returns the integrated squared RF
# amplitude in Hz²s and peak squared amplitude in Hz². These quantities
# characterise RF exposure but are not themselves a SAR estimate. The
# preparation modules expose their RF event as ``events.rf_prep``.

pulses = {
    "slice": slice_.rf,
    "SMS, 3 bands": sms.rf,
    "SPSP": spsp.rf,
    "fat saturation": fat_saturation.events.rf_prep,
    "fat inversion": fat_inversion.events.rf_prep,
    "MT": mt.events.rf_prep,
}
print(f"{'design':>16}  {'duration':>10}  {'energy':>14}  {'peak B1':>10}")
for name, rf in pulses.items():
    energy, peak_power, _ = pp.calc_rf_power(rf)
    print(
        f"{name:>16}  {1e3 * rf.shape_dur:7.2f} ms  "
        f"{energy:9.1f} Hz²s  {np.sqrt(peak_power):7.0f} Hz"
    )

# %%
# The integrated RF power increases for simultaneous multi-slice excitation
# relative to the single-slice pulse. Fat inversion uses more RF energy than
# fat saturation for these designs, and the large-flip-angle MT pulse
# requires the greatest energy in the comparison. The RF energy per pulse
# does not determine SAR without a repetition schedule and a suitable coil
# and subject model.
