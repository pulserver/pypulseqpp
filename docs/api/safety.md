# Gradient, PNS, acoustic and SAR checks

Checks of a complete sequence against the gradient hardware limits, the
forbidden gradient bands of a gradient coil, a peripheral-nerve-stimulation
model, a gradient coil's acoustic transfer function and a VOP SAR model. They are estimates, not a complete scanner or
patient-safety assessment. {doc}`../explanations/safety-checks` covers what each
one computes and the criterion it applies.

```{eval-rst}
.. py:module:: pypulseqpp.safety

.. currentmodule:: pypulseqpp.safety
```

## Gradient limits

These checks compare gradient waveforms after applying each block's rotation
with limits from `system` or the sequence's own {class}`pypulseqpp.Opts`.
They do not apply a separate prescription rotation. The results are therefore
in the logical frame, or in the physical frame if
{class}`~pypulseqpp.TransformFOV` has already composed the prescription
rotation into the block rotation extensions. Only the largest per-axis peak is compared with the
limit; the simultaneous vector magnitude is reported but not compared.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.check_max_grad` | Sequence, system limits (`max_grad`) | `(is_ok, report)`; peaks in Hz/m | Peak gradient amplitude. |
| {obj}`~pypulseqpp.safety.check_max_slew` | Sequence, system limits (`max_slew`, gradient raster) | `(is_ok, report)`; peaks in Hz/m/s | Within-block slew rate. |
| {obj}`~pypulseqpp.safety.check_grad_continuity` | Sequence, system limits (`max_slew`, gradient raster) | `(is_ok, report)`; steps in Hz/m and Hz/m/s | Amplitude continuity across block boundaries and at the end. |

## Mechanical resonance

This check uses gradient waveforms sampled on the sequence's gradient
raster, in the physical frame obtained by applying each block rotation and
then the `rotation` argument. The forbidden bands are an argument; only `gamma` is read from
`system`.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.check_mech_resonance` | Sequence, forbidden bands, window width (s), `tolerance_limits`, `reread`, `rotation` | `(is_ok, report)`; amplitudes in mT/m | Compare windowed gradient spectra with forbidden-band limits; optionally reassess threshold exceedances with longer windows to identify leakage. |
| {obj}`~pypulseqpp.safety.mech_resonance_spectrum` | Sequence, window index, window width (s), `rotation` | `frequency` (Hz) and `(3, bins)` `amplitude` (mT/m) | Gradient amplitude spectrum of one window. |
| {obj}`~pypulseqpp.safety.read_forbidden_bands` | Siemens `.asc` path | List of `ForbiddenBand` | Forbidden bands from a hardware description. |
| {obj}`~pypulseqpp.safety.ForbiddenBand` | Axis, `f_min`, `f_max` (Hz), tolerance (mT/m) | Band record | Forbidden band on one or every physical axis. |

## Nerve stimulation

This check uses the slew rate on each physical gradient axis after applying
each block rotation and then the `rotation` argument, on the sequence's
gradient raster. The nerve model is an argument; only `gamma` is
read from `system`.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.check_pns` | Sequence, SAFE or chronaxie model, `rotation`, `trace` | `(is_ok, report)`; responses as fractions of threshold | Peripheral nerve stimulation estimate. |
| {obj}`~pypulseqpp.safety.read_safe_model` | Siemens `.asc` path | SAFE model, per-axis coefficients | SAFE model from a hardware description. |
| {obj}`~pypulseqpp.safety.ChronaxieModel` | Chronaxie (s), rheobase (T/m/s), `alpha` | Model for `check_pns` | Rheobase–chronaxie nerve model: one chronaxie, and rheobase and `alpha` for every axis or per physical axis. |

## Train design

Periodic gradient train design uses the nerve model, PNS limit and
forbidden bands specified by `Opts` (`pns_model`, `pns_limit`,
`forbidden_bands`) to adjust the train period and ramp slew rate. The module
calculations do not replace the corresponding whole-sequence checks.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.allowed_frequency` | Fundamental (Hz), bands, harmonics, amplitude (mT/m), margin (Hz) | Frequency (Hz) | Highest fundamental frequency at or below the requested value, accounting for forbidden bands, harmonic amplitudes and band tolerances. |
| {obj}`~pypulseqpp.safety.pns_limited_slew` | Train builder, `Opts` | Slew rate (Hz/m/s) | Estimate a slew-rate limit for a periodic train at a target nerve response. The lower search bound may still exceed the target. |

## Acoustic noise

This check models the gradient waveforms of the repetition identified by
{meth}`~pypulseqpp.Sequence.repetition` with the greatest gradient energy as
periodic waveforms. The waveforms are evaluated in the physical frame by
applying each block rotation and then the `rotation` argument. The transfer function is an argument; only `gamma` is
read from `system`. Levels are referred to 20 µPa; the default limits are the
140 dB peak and 99 dB(A) average of IEC 60601-2-33.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.check_spl` | Sequence, `AcousticResponse`, `rotation`, limits (dB, dB(A)) | `(is_ok, report)`; peak in dB, average in dB(A) | Peak and A-weighted average sound pressure level. |
| {obj}`~pypulseqpp.safety.read_acoustic_response` | HDF5 path, sampling interval (s) | `AcousticResponse` | Acoustic transfer function from a file. |
| {obj}`~pypulseqpp.safety.AcousticResponse` | Transfer `(3, bins)` (Pa per mT/m), frequency step (Hz) | Response for `check_spl` | Acoustic transfer function of each physical axis. |
| {obj}`~pypulseqpp.safety.a_weighting` | Frequencies (Hz) | Amplitude gain, 1 at 1 kHz | IEC 61672 A-weighting. |

## SAR

This check uses RF waveforms and RF shims, independent of the gradients,
rotations and `system`. Its inputs include a VOP model ({class}`VopModel`),
the channel drive calibration `drive_per_hz`, and `local_limit` and
`global_limit` in W/kg.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.safety.check_sar` | Sequence, `VopModel`, `drive_per_hz`, limits (W/kg) | `(is_ok, report)`; window-averaged SAR in W/kg | Local and global SAR per window. |
| {obj}`~pypulseqpp.safety.read_vops` | `.mat` or `.npz` path | `VopModel` | VOPs, global SAR matrices and metadata from a file. |
| {obj}`~pypulseqpp.safety.example_vops` | Channel count | `model`, `drive_per_hz` (V/Hz), `cp_shim` | Synthetic VOP model, for demonstrations and tests only. |
| {obj}`~pypulseqpp.safety.VopModel` | VOPs `(N, Nc, Nc)`, optional global matrices `(Nc, Nc)` or `(B, Nc, Nc)`, metadata | Model for `check_sar`, W/kg per unit drive squared | Virtual observation points and the global SAR matrices of the body models. |

