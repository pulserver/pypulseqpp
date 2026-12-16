r"""
=======================================
Acoustic checks and chains of sequences
=======================================

An EPI readout switches its gradient at a few hundred hertz to a few
kilohertz, where the gradient coil has mechanical resonances and where its
sound is loudest. A shipped sequence is also often more than one file: a
calibration or noise scan played before the main scan. This Tour checks a 2D
EPI against a forbidden gradient band and an acoustic response, moves the
switching frequency out of the band through the receiver bandwidth, and
writes and reads the EPI's chain of files.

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

system = pp.cap_system(pp.Opts(), max_grad=80.0, max_slew=200.0)

# %%
# Gradient spectrum and forbidden bands
# -------------------------------------
#
# A gradient system lists frequency bands in which the gradient amplitude
# must stay below a threshold. The band below, 700 to 850 Hz on every axis,
# is illustrative; a scanner's own list is read from its file with
# :func:`~pypulseqpp.safety.read_forbidden_bands`.
# :func:`~pypulseqpp.safety.mech_resonance_spectrum` returns the amplitude
# spectrum of one window of the sequence, per physical axis, and
# :func:`~pypulseqpp.safety.check_mech_resonance` reads every window against
# the bands.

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
# The readout gradient alternates once per two echoes, so its fundamental is
# half the inverse echo spacing, with odd harmonics above it. At a requested
# 500 kHz the fundamental lies in the band; lowering the receiver bandwidth lengthens the
# echo spacing and moves it below. :func:`~pypulseqpp.safety.allowed_frequency`
# answers the design question directly: the highest fundamental, at most the
# one asked for, whose listed harmonics all clear the bands.

print(
    f"highest fundamental clearing the band: "
    f"{safety.allowed_frequency(800.0, BANDS, harmonics=(1, 3)):.0f} Hz"
)

# %%
# Sound pressure level
# --------------------
#
# The sound a gradient coil produces is its acoustic transfer function, in Pa
# per mT/m at each frequency, applied to the gradient spectrum.
# :func:`~pypulseqpp.safety.check_spl` plays the loudest repetition back to
# back, filters it by the response, and reports the peak level and the
# A-weighted average, which :func:`~pypulseqpp.safety.a_weighting` weights
# towards the frequencies the ear is most sensitive to. A scanner's measured
# response is read with :func:`~pypulseqpp.safety.read_acoustic_response`;
# the one below, rising with frequency up to a broad resonance at 1.2 kHz,
# is illustrative.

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
# The slower readout is quieter as well, because its fundamental moves down
# the rising flank of the response and away from the A-weighting maximum.

# %%
# Chains of sequences
# -------------------
#
# The shipped EPI returns a list: a calibration sequence, then the main
# sequence, which is last. :func:`~pypulseqpp.io.write` writes a list as one
# file per sequence, linked by a ``NextSequence`` definition, so that each
# file holds one repetition structure. :func:`~pypulseqpp.io.read_chain`
# follows the links from the first file, and
# :func:`~pypulseqpp.sequences.chain_duration` adds the play times.

chain = epi(250e3)
folder = Path(tempfile.mkdtemp())
files = io.write(chain, folder / "epi.seq")
for path, seq in io.read_chain(files[0]):
    print(f"{path.name}: {seq.num_blocks} blocks, {seq.duration()[0]:.3f} s")
print(f"chain: {sequences.chain_duration(chain):.3f} s")
