# Sequence functions

A sequence function is a function `sequence(system, **protocol)` that returns a
{class}`~pypulseqpp.Sequence`, or a list of them with the prescans first and the
main sequence last. The utilities in this section parse protocol parameters, manage block labels,
calculate sequence duration and construct excitation and preparation modules.
The available sequence functions are listed in
{doc}`../sequences`; the structure of a sequence function, its protocol and its
prescan chain are described in
{doc}`../explanations/sequence-modules`.

```{eval-rst}
.. currentmodule:: pypulseqpp.sequences
```

## Sequence functions

The protocol comprises named parameters after `system`.
`protocol_parameters` extracts each parameter's type and default from the
signature, and its unit, choices and description from the NumPy-style
Parameters section.
{func}`pypulseqpp.cli.run` derives the command-line options from the same
signature.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.protocol_parameters` | Sequence function | `dict` of `ProtocolParameter`, in signature order | Protocol of a sequence function. |
| {obj}`~pypulseqpp.sequences.ProtocolParameter` | Returned by `protocol_parameters` | Frozen record | One protocol parameter: its type, default, unit, choices and description. |
| {obj}`~pypulseqpp.sequences.Labels` | The new value of each label, by Pulseq name | Label events to add to the block | Generate label events only for changed values. |
| {obj}`~pypulseqpp.sequences.chain_duration` | A sequence or a list of sequences | Duration (s) | Total duration of a sequence or sequence chain. |

## Excitation choice

Volumetric sequence functions specify the excitation type with a protocol
parameter defined by `Excitation`. The `make_excitation` factory constructs
the corresponding module from the slab prescription.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.Excitation` | — | `"nonselective"`, `"slab"`, `"spsp"` | Excitation types supported by `make_excitation`. |
| {obj}`~pypulseqpp.sequences.make_excitation` | System, kind, flip angle (deg), slab thickness (m) | Excitation module | Non-selective, slab-selective or water-selective spectral-spatial excitation of one slab. |

## Spatial saturation bands

Spatial saturation bands are prescribed by normal components `sat<k>_normal_x`,
`_y`, `_z`, position `sat<k>_position` and thickness `sat<k>_thickness`, in
the physical frame. `spatial_saturations` constructs modules for nonzero
thicknesses. `gre2D_sequence` and `se2D_sequence` support six bands
(`k` from 1 to 6), applied in that order before each excitation.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.spatial_saturations` | System, `(normal, position, thickness)` per band | List of `SpatialSaturation` | Construct saturation modules for bands of nonzero thickness. |

## Dummy repetitions

When automatic dummy repetitions are selected (`n_dummy=None`), their
number is estimated from TR, flip angle and reference relaxation times.
The default relative tolerance is 1 %: relative to steady-state magnetisation
for the spoiled model, and to the initial distance from steady state after
the half-flip catalyst for the balanced model.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.steady_state_dummies` | Repetition time (s), flip angle (deg), T1 (s), T2 (s) for a balanced steady state, tolerance | Repetitions | Estimate the number of dummy repetitions before acquisition. |

## Receive-gain prescan

A receive-gain prescan starts at the first block and stops after the number
of acquisitions specified in `NumGainCalibrationReadouts`. Shipped imaging
sequences set this count through the fewest complete imaging repetitions
lasting at least the calibration duration (0.5 s by default), or all the
imaging repetitions of a shorter scan. Earlier dummy, navigator and phase-correction readouts are included;
readouts marked `NOPRESCAN` are excluded from the count.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.gain_calibration_readouts` | Sequence, imaging repetition count or minimum duration (s) | Readout count | Compute `NumGainCalibrationReadouts` for complete imaging repetitions. |

## Noise scan

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.noise_scan` | System, dwell (s), samples, readouts | Sequence | `NOISE` readouts with RF and gradients off, at the imaging readout's dwell and sample count. |
| {obj}`~pypulseqpp.sequences.NOISE_READOUTS` | | | Default readouts of a noise scan. |

## Diffusion weighting

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.diffusion_pair_b_value` | Diffusion lobe, gap between the lobes (s), raster (s) | b-value (s/mm²) | b-value of a Stejskal–Tanner gradient pair separated by a refocusing pulse. |

## Fat saturation timing

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.fat_null_flip_deg` | Delay to the excitation (s), period (s), fat T1 (s) | Flip angle (deg) | Fat-saturation flip angle for null longitudinal fat magnetisation at excitation in the steady state. |
| {obj}`~pypulseqpp.sequences.fat_null_inversion_time` | Period (s), fat T1 (s) | Inversion time (s) | Time from fat inversion to null longitudinal fat magnetisation in the steady state. |
