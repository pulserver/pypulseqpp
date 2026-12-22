# Sequence modules

Reusable excitation, preparation and readout modules, with precomputed event
waveforms and timing, and gradient designs for non-Cartesian interleaves.
Each module accepts system limits ({class}`pypulseqpp.Opts`) as its first
argument. Flip angles are in degrees (the RF factories in {doc}`rf` use rad),
times in s, lengths in m and frequencies in Hz. The scan loop scales the
encoding gradient templates exposed by these modules for each view before
adding blocks to the sequence; see {doc}`../explanations/sequence-modules`.

```{eval-rst}
.. currentmodule:: pypulseqpp.sequences
```

## Base classes

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.SequenceModule` | Arguments forwarded to `init_module` | `blocks`, named events on `events`, `center` (s) | Base class of reusable block layouts. |
| {obj}`~pypulseqpp.sequences.RfModule` | Arguments forwarded to `init_module` | As `SequenceModule`, plus `sim_rf` of its RF event | Base class of every excitation and preparation module. |
| {obj}`~pypulseqpp.sequences.record_modules` | None | The modules constructed inside the `with` block | Record modules constructed during sequence design for {obj}`~pypulseqpp.module_costs`. |

## Excitation and refocusing

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.NonSelectiveExcitation` | Flip angle, duration, frequency and phase offsets | `rf` | Rectangular non-selective excitation. |
| {obj}`~pypulseqpp.sequences.NonSelectiveRefocusing` | Flip angle, duration, crusher cycles and axis | `rf_ref`, crusher `gz_spoil` | Rectangular refocusing between two identical crushers. |
| {obj}`~pypulseqpp.sequences.SpatialSelectiveExcitation` | Flip angle, thickness, duration, time-bandwidth product | `rf`, `gz`, `gz_reph`, `selection_amplitude` (Hz/m) | SLR slice or slab excitation. |
| {obj}`~pypulseqpp.sequences.SpatialSelectiveRefocusing` | Thickness, flip angle, duration, crusher cycles | `rf_ref`, crusher–plateau–crusher `gz`, `selection_amplitude` (Hz/m) | SLR refocusing with an integrated slice-selection and crusher gradient. |
| {obj}`~pypulseqpp.sequences.SpatialSelective2DExcitation` | Flip angle, excitation FOV and matrix, disc or target | `rf`, one spiral gradient per axis | Small-tip spiral excitation selective in two dimensions. |
| {obj}`~pypulseqpp.sequences.FrequencySelectiveExcitation` | Flip angle, bandwidth, offset (ppm and Hz) | `rf`, `duration_s` | SLR excitation of a spectral band. |
| {obj}`~pypulseqpp.sequences.SpspExcitation` | Flip angle, thickness, spectral bandwidth, subpulse count | `rf`, alternating `gz`, `gz_reph` | Spectral-spatial excitation. |
| {obj}`~pypulseqpp.sequences.SmsExcitation` | Flip angle, thickness, slice gap, band count | `rf`, `gz`, `gz_reph`, band offsets (Hz) and positions (m) | Simultaneous multi-slice SLR excitation. |
| {obj}`~pypulseqpp.sequences.MultibandExcitation` | Flip angle, duration, sideband offset, band count | `rf`, band offsets (Hz), band power fractions | Non-selective excitation with off-resonance sidebands. |

## Magnetisation preparation

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.InversionPreparation` | Duration, adiabatic pulse type, bandwidth, adiabaticity, crusher cycles | `rf_prep`, `gz_spoil`, `prep_labels`, `pulse_duration`, `adiabaticity` | Non-selective or slab-selective adiabatic inversion. |
| {obj}`~pypulseqpp.sequences.InversionSlots` | Slot duration, inversion timing, lag | `slot`, `closing`, `tail`, `lag`, `ti` (s except lag) | Timing of interleaved slice inversions. |
| {obj}`~pypulseqpp.sequences.inversion_slots` | TI, slot and shot duration, excitation centre, inversion, raster | `InversionSlots` | Calculate the interleaved inversion schedule. |
| {obj}`~pypulseqpp.sequences.shortest_inversion_slot` | TI, minimum slot duration, shot timing, inversion, raster | Slot duration (s) | Minimum slot duration for the specified TI. |
| {obj}`~pypulseqpp.sequences.BlochSiegertPreparation` | Frequency offset, duration, peak B1 (Hz) | `rf_prep`, spoilers, `kbs` (rad/Hz²) | Off-resonance Fermi pulse for Bloch-Siegert B1 mapping. |
| {obj}`~pypulseqpp.sequences.DiffusionPreparation` | b-value (s/mm²), gradient duration and separation | `rf_prep`, `rf_ref`, `rf_store`, `g_diff`, spoilers | Non-selective diffusion preparation. |
| {obj}`~pypulseqpp.sequences.FatSaturation` | Offset (ppm), flip angle, bandwidth | `rf_prep`, spoilers | SLR fat saturation of the whole transmit volume. |
| {obj}`~pypulseqpp.sequences.FatInversion` | Band centre (ppm), band (ppm), adiabaticity | `rf_prep`, spoilers | Spectrally selective adiabatic fat inversion (SPAIR) over the whole transmit volume. |
| {obj}`~pypulseqpp.sequences.IhMtPreparation` | Flip angle, frequency offset, duration, pulse count | `rf_prep`, spoilers, `band_offsets_hz` | Dual-offset saturation for ihMT. |
| {obj}`~pypulseqpp.sequences.MtPreparation` | Flip angle, frequency offset, duration, pulse count | `rf_prep`, spoilers | Off-resonance SLR saturation for MT. |
| {obj}`~pypulseqpp.sequences.OffResonanceSaturation` | RF event, pulse count, spoiler cycles | `rf_prep`, spoilers | Repeated off-resonance saturation pulse. |
| {obj}`~pypulseqpp.sequences.SpatialSaturation` | Normal, position and thickness (m) in the physical frame, flip angle, duration | `rf_prep`, `gx_sel`, `gy_sel`, `gz_sel`, spoilers | Slab-selective saturation along any normal; exempt from the prescription (`NOPOS`, `NOROT`); the RF block includes `RF_TAIL_S` after the pulse. |
| {obj}`~pypulseqpp.sequences.T1T2Preparation` | Preparation echo time, refocusing count | `rf_prep`, `rf_ref`, `rf_store`, spoilers | T2 preparation stored on −z. |
| {obj}`~pypulseqpp.sequences.T2Preparation` | Preparation echo time, final tip, refocusing count | `rf_prep`, `rf_ref`, `rf_store`, spoilers | Adiabatic T2 preparation. |

The default fat resonance offset, `pypulseqpp.sequences.FAT_SHIFT_PPM`, is
−3.45 ppm relative to water.

## Cartesian readouts

Readout modules take the excitation RF and selection gradient events and
FOV and matrix sizes in encoding-axis order (readout first). Fast spin-echo
modules also take refocusing events.

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.LineReadout2D` | Excitation, FOV, matrix, TE, TR, bandwidth | `adc`, `gx`, `gx_pre`, `gy_pre`, rewinders, spoiler | Cartesian line, phase-encoded along y. |
| {obj}`~pypulseqpp.sequences.LineReadout3D` | Excitation, FOV, matrix, TE, TR, bandwidth | `adc`, `gx`, `gx_pre`, `gy_pre`, `gz_pre`, rewinders | Cartesian line of a 3D slab. |
| {obj}`~pypulseqpp.sequences.EpiReadout2D` | Excitation, FOV, matrix, ETL, scheme, acceleration | `adc`, `gx` lobes, `gy_blips`, prephasers, `echo_times` (s) | Single- or multi-shot EPI train. |
| {obj}`~pypulseqpp.sequences.EpiReadout3D` | Excitation, FOV, matrix, ETL, scheme, acceleration | `adc`, `gx` lobes, `gy_blips`, `gz_blips`, prephasers | Slab-selective EPI train, partition-encoded along z. |
| {obj}`~pypulseqpp.sequences.FseReadout2D` | Excitation, refocusing, FOV, matrix, ETL, ESP | `rf_ref`, `adc`, `gx`, phase encodes, `echo_times` (s) | Slice-selective CPMG echo train; optional encoding during refocusing crushers. |
| {obj}`~pypulseqpp.sequences.FseReadout3D` | Excitation, refocusing, FOV, matrix, ETL, ESP | `rf_ref`, `adc`, `gx`, `gy_pre`, `gz_pre`, `echo_times` (s) | Single-slab CPMG echo train. |
| {obj}`~pypulseqpp.sequences.BssfpReadout2D` | Excitation, FOV, matrix, TR, half-flip preparation | `adc`, `gx`, balanced phase encodes and rewinders | Slice-selective balanced SSFP. |
| {obj}`~pypulseqpp.sequences.BssfpReadout3D` | Excitation, FOV, matrix, TR, half-flip preparation | `adc`, `gx`, phase and partition encodes, rewinders | Slab-selective balanced SSFP. |
| {obj}`~pypulseqpp.sequences.PropellerReadout2D` | Excitation, FOV, matrix, blade width, blade count | EPI train events, `blade_angles` (rad) | 2D PROPELLER blade set. |
| {obj}`~pypulseqpp.sequences.PropellerStackReadout` | As `PropellerReadout2D`, plus `fov_z`, `matrix_z` | EPI train events, `blade_angles` (rad), partition encodes | Stack of 2D PROPELLER blade sets. |

## Non-Cartesian readouts

{class}`NonCartesianReadout` accepts a precomputed two-channel interleaf
from {ref}`non-cartesian-interleaves`. The spiral and rosette readout modules
design their interleaves from the prescription.

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.NonCartesianReadout` | Excitation, a `NonCartesianGradient`, TE, TR | `adc`, `gx`, `gy`, prewinders, rewinders, `gz_spoil` | Readout of a precomputed interleaf within the specified TR. |
| {obj}`~pypulseqpp.sequences.RadialReadout2D` | Excitation, FOV, matrix, TE, TR, bandwidth | `adc`, `gx`, `gy`, `gz_spoil` | Full radial spoke through the centre of a plane. |
| {obj}`~pypulseqpp.sequences.RadialStackReadout` | As `RadialReadout2D`, plus `fov_z`, `matrix_z` | `adc`, `gx`, `gy`, `gz_enc` (partition encode and rewinder, one waveform) | Radial spokes with Cartesian partitions (stack of stars). |
| {obj}`~pypulseqpp.sequences.RadialProjectionReadout` | Excitation, FOV, matrix, TE, TR, bandwidth | `adc`, `gx`, `gy`, `gz_spoil` | Radial spokes of a 3D projection acquisition. |
| {obj}`~pypulseqpp.sequences.SpiralReadout2D` | Excitation, FOV, matrix, design interleaves, density | `adc`, `gx`, `gy`, prewinders, rewinders, `trajectory` | One planar spiral interleaf. |
| {obj}`~pypulseqpp.sequences.SpiralStackReadout` | As `SpiralReadout2D`, plus `fov_z`, `matrix_z` | As `SpiralReadout2D`, plus `gz_enc` (partition encode and rewinder, one waveform) | Spiral interleaves with Cartesian partitions along z. |
| {obj}`~pypulseqpp.sequences.SpiralProjectionReadout` | As `SpiralReadout2D` | As `SpiralReadout2D` | Spiral interleaves oriented in three dimensions. |
| {obj}`~pypulseqpp.sequences.SpiralNavigator` | FOV, matrix, slab thickness, flip angle, navigator TR | `excitation`, `readout`, per-plane `rotations` | Three orthogonal thick-slab spiral navigators. |
| {obj}`~pypulseqpp.sequences.RosetteReadout2D` | Excitation, FOV, matrix, petals, frequency ratio | `adc`, `gx`, `gy`, `trajectory` | One multi-petal rosette interleaf in a plane. |
| {obj}`~pypulseqpp.sequences.RosetteStackReadout` | As `RosetteReadout2D`, plus `fov_z`, `matrix_z` | As `RosetteReadout2D`, plus `gz_enc` (partition encode and rewinder, one waveform) | Rosette petals with Cartesian partitions along z. |
| {obj}`~pypulseqpp.sequences.RosetteProjectionReadout` | As `RosetteReadout2D` | As `RosetteReadout2D` | Rosette petals rotated over a sphere. |
| {obj}`~pypulseqpp.sequences.ZteReadout` | Non-selective `rf`, FOV, matrix, spoke directions or count | `g_ramp`, `g_hold`, `g_read`, `adc`, `shot_rotations` | Continuous-gradient ZTE shell with its initial and final ramps. |

(non-cartesian-interleaves)=

## Non-Cartesian interleaves

Each object represents a base interleaf, comprising the readout `gradients`,
`adc` event, and `prewinders` and `rewinders` that connect the readout to and
from k = 0 at zero gradient amplitude. The `trajectory` is expressed in 1/m
in the gradient channel frame. The scan loop rotates the interleaf for each
shot; `rotated` returns a copy with an in-plane rotation.

| Object | Input | Publishes | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.sequences.NonCartesianGradient` | Designed gradient events, ADC event, k-space trajectory | Base interleaf with the supplied events | Base interleaf from precomputed events. |
| {obj}`~pypulseqpp.sequences.Arbitrary` | k-space trajectory `(n, 2)` or `(n, 3)` (1/m), matrix | Interleaf with designed gradient events, including prewinders and rewinders as required | Design gradient events for a supplied trajectory. |
| {obj}`~pypulseqpp.sequences.Spiral` | FOV, matrix, design interleaves, direction, density | Spiral interleaf with designed gradient events | Constant-, variable- or dual-density spiral. |
| {obj}`~pypulseqpp.sequences.Rosette` | FOV, matrix, petals, frequency ratio, echo spacing | Interleaf beginning and ending at k = 0 | Multi-petal rosette. |
