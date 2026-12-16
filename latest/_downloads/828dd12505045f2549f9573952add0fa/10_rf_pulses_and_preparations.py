r"""
==========================
RF pulses and preparations
==========================

The course excites one slice with an SLR pulse and inverts with an adiabatic
hyperbolic secant. pypulseqpp ships further excitation and preparation
modules, each built once from a prescription and played as a list of blocks
like the modules of the course. This Tour designs the excitations that select
several slices or a chemical species and the preparations that act on fat or
on the bound pool, and simulates the profile each produces.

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

system = pp.cap_system(pp.Opts(B0=3.0), max_grad=80.0, max_slew=200.0)

#: Fat-water chemical shift at this field (Hz): 3.45 ppm of the proton frequency.
FAT_SHIFT_HZ = 3.45e-6 * system.gamma * system.B0

# %%
# Slice excitation
# ----------------
#
# :class:`~pypulseqpp.sequences.SpatialSelectiveExcitation` is the module of
# the course: a two-pass SLR pulse on a trapezoid, with its rephaser. Its
# profile along ``z`` is the selected slice.

slice_ = sequences.SpatialSelectiveExcitation(system, 90.0, 5e-3)
pp.plot.plot_rf(slice_, plane="z", extent=15, plot_now=False)

# %%
# Simultaneous multi-slice
# ------------------------
#
# :class:`~pypulseqpp.sequences.SmsExcitation` sums copies of the same SLR
# pulse, each modulated to the frequency of one band, so ``n_bands`` slices
# ``slice_gap_m`` apart are excited at once. Each band receives its own phase
# (``phases="quadratic"`` by default), which keeps the peak of the sum below
# ``n_bands`` times the single-band peak.

sms = sequences.SmsExcitation(
    system, 90.0, thickness_m=5e-3, slice_gap_m=20e-3, n_bands=3
)
pp.plot.plot_rf(sms, plane="z", extent=40, plot_now=False)

# %%
# Spectral-spatial excitation
# ---------------------------
#
# :class:`~pypulseqpp.sequences.SpspExcitation` plays short SLR subpulses on a
# gradient that alternates sign, so the train is selective in position and in
# frequency at once. With ``spectral_bandwidth_hz`` equal to the fat-water
# shift, water at 0 Hz is excited to ``sin 20°`` and fat, one shift below, is
# left along ``z``. The subpulses are short, so for a given gradient amplitude the slab
# is thicker than a single SLR pulse of the same flip angle can select.

spsp = sequences.SpspExcitation(
    system, 20.0, thickness_m=20e-3, spectral_bandwidth_hz=FAT_SHIFT_HZ
)
print(f"{spsp.n_subpulses} subpulses, module {1e3 * spsp.duration:.2f} ms")
pp.plot.plot_rf(spsp, plane="f", extent=800, plot_now=False)

# %%
# Fat saturation and fat inversion
# --------------------------------
#
# Both preparations act on the whole transmit volume, with no selection
# gradient, at the fat frequency, and end with a three-axis spoiler.
# :class:`~pypulseqpp.sequences.FatSaturation` tips fat by
# ``flip_angle_deg`` (110° by default, above 90° so that fat regrowing until
# the excitation is near zero then). :class:`~pypulseqpp.sequences.FatInversion`
# is SPAIR: an adiabatic inversion of fat, insensitive to :math:`B_1` above
# the adiabatic threshold, played an inversion time before the excitation.

fat_saturation = sequences.FatSaturation(system)
fat_inversion = sequences.FatInversion(system)
pp.plot.plot_rf(fat_saturation, plane="f", extent=800, plot_now=False)
pp.plot.plot_rf(fat_inversion, plane="f", extent=800, plot_now=False)

# %%
# Both bands sit on the fat line, one fat-water shift below water, and leave
# water at 0 Hz along ``z``. The saturation band is as wide as its edges are
# soft: at its centre :math:`M_z = \cos 110^\circ`, and a :math:`B_0` offset
# of a few hundred hertz moves fat onto its flank. The adiabatic band is flat
# and steep-edged, which keeps SPAIR's inversion uniform across the
# :math:`B_0` and :math:`B_1` spread of a head at 3 T.

# %%
# Magnetisation transfer
# ----------------------
#
# :class:`~pypulseqpp.sequences.MtPreparation` saturates the bound pool with a
# large flip angle far off-resonance (500° at -1.5 kHz by default). Free water
# lies outside the pulse's band and is untouched; the bound pool, whose line
# is kilohertz wide, absorbs it, and exchange carries the saturation to the
# free water.

mt = sequences.MtPreparation(system)
pp.plot.plot_rf(mt, plane="f", extent=3000, plot_now=False)

# %%
# RF energy
# ---------
#
# :func:`pypulseqpp.calc_rf_power` integrates :math:`|B_1|^2` over a pulse.
# Its energy, multiplied by how often the pulse plays, is what the SAR
# monitor sums. The preparations name their pulse ``rf_prep`` among their
# ``events``.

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
# The three-band pulse carries three times the energy of the single slice it
# is built from, so SMS trades scan time for SAR. The adiabatic fat inversion
# costs ten times the energy of the fat saturation it replaces, and the MT
# pulse, at 500°, deposits the most of the set.
