r"""
=======================================
Acoustic checks and chains of sequences
=======================================

EPI gradient switching can excite mechanical resonances in a gradient coil
and generate acoustic noise. This Tour compares gradient spectra at two
receiver bandwidths against an illustrative forbidden frequency band, and
estimates sound pressure level using a synthetic acoustic transfer function.
It also writes and reads the chain of sequences returned by the EPI sequence
function. The illustrative system uses 50 mT/m and 200 T/m/s, 2 µs RF and
ADC rasters and 4 µs gradient and block rasters, with no RF/ADC dead times
or RF ringdown. The example is not a scanner-specific safety assessment.

**Learning objectives**

- Read a sequence's gradient spectrum and check it against forbidden bands.
- Choose a switching frequency whose harmonics clear the bands.
- Estimate the sound pressure level from an acoustic transfer function.
- Write a chain of sequences and read it back in play order.

**Prerequisites:** lessons 7 and 8 of the :doc:`course </examples/course>`.

The checks are described in :doc:`/explanations/safety-checks`.
"""

# sphinx_gallery_start_ignore
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import MUTED

PAGE_WIDTH = 7.8  # inches, the width of the documentation column
# sphinx_gallery_end_ignore
import tempfile
from pathlib import Path

import numpy as np

import pypulseqpp as pp
from pypulseqpp import io, safety, sequences

system = pp.Opts(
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
# Gradient spectrum and forbidden bands
# -------------------------------------
#
# The illustrative forbidden band extends from 700 to 850 Hz on all axes.
# Actual gradient systems specify their own resonance bands and amplitude
# tolerances, which :func:`~pypulseqpp.safety.read_forbidden_bands` can read
# from a file. :func:`~pypulseqpp.safety.mech_resonance_spectrum` reports the
# gradient amplitude spectrum of a sequence window along the axes after block
# rotations. :func:`~pypulseqpp.safety.check_mech_resonance` checks all
# windows against the specified bands.

BANDS = [safety.ForbiddenBand(axis=None, f_min=700.0, f_max=850.0, tolerance=0.0)]


def epi(bandwidth_hz):
    """The shipped 2D EPI, one frame, as its chain of sequences."""
    return sequences.epi2D_sequence(
        system,
        n_frames=1,
        field_pair=False,
        sbref=False,
        readout_bandwidth_hz=bandwidth_hz,
    )


spectra = {}
for bandwidth in (500e3, 250e3):
    main = epi(bandwidth)[-1]
    is_ok, report = safety.check_mech_resonance(main, BANDS)
    spectrum = safety.mech_resonance_spectrum(main)
    spectra[bandwidth] = spectrum
    peak = spectrum.frequency[np.argmax(np.max(spectrum.amplitude, axis=0))]
    print(
        f"{bandwidth / 1e3:.0f} kHz: strongest line at {peak:.0f} Hz, "
        f"forbidden-band check {is_ok}"
    )

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.0), layout="constrained")
for bandwidth, spectrum in spectra.items():
    axis.plot(
        spectrum.frequency,
        np.max(spectrum.amplitude, axis=0),
        lw=1.0,
        label=f"{bandwidth / 1e3:.0f} kHz",
    )
for band in BANDS:
    axis.axvspan(band.f_min, band.f_max, color=MUTED, alpha=0.25, lw=0)
axis.set_xlim(0, 3000)
axis.set_xlabel("frequency (Hz)")
axis.set_ylabel("gradient amplitude (mT/m)")
figure.legend(title="receiver bandwidth", loc="outside right upper")
# sphinx_gallery_end_ignore

# %%
# For bipolar EPI, the gradient waveform repeats every two echoes. Its
# principal switching frequency is approximately the reciprocal of twice the
# echo spacing. Changing receiver bandwidth changes the echo spacing and
# shifts the spectral peaks. :func:`~pypulseqpp.safety.allowed_frequency`
# computes the largest admissible fundamental at or below the requested
# value, considering the listed harmonics and forbidden bands.

print(
    f"highest fundamental clearing the band: "
    f"{safety.allowed_frequency(800.0, BANDS, harmonics=(1, 3)):.0f} Hz"
)

# %%
# Sound pressure level
# --------------------
#
# An acoustic transfer function (Pa per mT/m) describes the pressure response
# to gradient oscillations at each frequency.
# :func:`~pypulseqpp.safety.check_spl` estimates the pressure waveform for
# repeated periods of the sequence and reports peak and A-weighted average
# SPL. :func:`~pypulseqpp.safety.a_weighting` defines frequency-dependent
# weighting. The example uses a synthetic response with a resonance at 1.2
# kHz; measured scanner responses can be read with
# :func:`~pypulseqpp.safety.read_acoustic_response`.

STEP = 5.0  # Hz
frequency = np.arange(0.0, 10e3 + STEP, STEP)
gain = 0.2 * (frequency / 1e3) / np.sqrt(1 + ((frequency - 1.2e3) / 400.0) ** 2)
response = safety.AcousticResponse(np.tile(gain.astype(complex), (3, 1)), STEP)

for bandwidth in (500e3, 250e3):
    is_ok, report = safety.check_spl(epi(bandwidth)[-1], response)
    print(
        f"{bandwidth / 1e3:.0f} kHz: peak {report.peak:.0f} dB, "
        f"average {report.average:.0f} dB(A), within limits {is_ok}"
    )

# %%
# The estimated sound pressure depends jointly on the gradient spectrum and
# the transfer function. A lower receiver bandwidth changes both readout
# amplitude and switching frequency and may therefore reduce the estimated
# SPL for this particular transfer function.

# %%
# Chains of sequences
# -------------------
#
# The EPI sequence function returns the calibration sequence followed by the
# main imaging sequence. :func:`~pypulseqpp.io.write` writes the sequences to
# separate files linked by their ``NextSequence`` definitions.
# :func:`~pypulseqpp.io.read_chain` follows the links in execution order;
# :func:`~pypulseqpp.sequences.chain_duration` sums the sequence durations.

chain = epi(250e3)
folder = Path(tempfile.mkdtemp())
files = io.write(chain, folder / "epi.seq")
for path, seq in io.read_chain(files[0]):
    print(f"{path.name}: {seq.num_blocks} blocks, {seq.duration()[0]:.3f} s")
print(f"chain: {sequences.chain_duration(chain):.3f} s")
