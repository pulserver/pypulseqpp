# Sequence and system limits

The Pulseq sequence container, system limits for sequence design, and
field-of-view transformations. Gradient amplitude
limits are in Hz/m, slew-rate limits in Hz/m/s and rasters in s;
{doc}`../explanations/pulseq-file` describes the format these objects
represent.

```{eval-rst}
.. currentmodule:: pypulseqpp
```

## Sequence container

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.Sequence` | System limits | `Sequence` with event libraries, blocks, definitions and system limits | Block construction, file I/O, waveform, k-space and timing analysis. |

## RF instances

{meth}`~pypulseqpp.Sequence.rf_instances` groups RF events by pulse definition
and RF shim, returning one instance per RF-containing block. Each distinct
pulse waveform is normalised to unit peak magnitude, with the peak RF
amplitude stored separately in Hz. Sample times are in s from the RF event
start, and flip angles are in degrees.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.RfInstances` | — | `definitions`; `definition` and `amplitude` per instance | RF events in block order with the pulse-definition index and relative amplitude of each instance. |
| {obj}`~pypulseqpp.RfDefinition` | — | `waveform`, `peak_hz`, `time`, `delay`, `center`, `use`, `flip_deg` | One RF pulse at unit peak magnitude, with its timing, use and flip angle. |

## Field-of-view transforms

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.TransformFOV` | Rotation, translation (m), per-axis gradient scale, or 4-by-4 transform | `TransformFOV`; `apply_to_sequence` returns the transformed sequence | Prescription geometry: compose a rotation after each block rotation and translate along the channel or logical axes. |

## System limits

{func}`apply_system_derates`, {func}`cap_system` and {func}`with_module_caps`
return copies and do not modify their argument.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.Opts` | Gradient amplitude, slew-rate and peak B1 (`max_b1`) limits with units; rasters, dead times, `gamma`, `B0`; end-of-repetition quiet intervals (`segment_dead_time`, `segment_ringdown_time`) and RF/ADC clearances (`rf_ssp_clearance`, `adc_ssp_clearance`); `pns_model`, `pns_limit` and `forbidden_bands` | `Opts` with limits in Hz/m, Hz/m/s, `max_b1` in Hz and rasters and times in s | System limits and rasters. |
| {obj}`~pypulseqpp.apply_system_derates` | `Opts`, gradient, slew and peak-B1 fractions | `Opts` copy, limits scaled from base values | Derated design limits. |
| {obj}`~pypulseqpp.cap_system` | `Opts`, gradient, slew and peak-B1 ceilings with their units | `Opts` copy, limits lowered to the ceilings | Capped design limits. |
| {obj}`~pypulseqpp.with_module_caps` | `Opts`, gradient, slew and peak-B1 ceilings of `cap_system` for each module role | `Opts` copy with ceilings by role | Design limits of individual sequence modules. |
| {obj}`~pypulseqpp.module_system` | `Opts`, module role (class name, or the module's `role`) | The argument, or a copy capped by that role's ceilings | System limits for a module role; module constructors apply the corresponding caps. |
| {obj}`~pypulseqpp.module_costs` | `Sequence`, the modules it was built from ({obj}`~pypulseqpp.sequences.record_modules`) | {obj}`~pypulseqpp.ModuleCost` per module role | RF and gradient energy, peak amplitudes and durations attributed to module roles by event timing and normalised shape. |
| {obj}`~pypulseqpp.ModuleCost` | | RF energy (Hz² s), peak (Hz) and time (s); gradient energy per axis ((Hz/m)² s), peak (Hz/m) and time (s) | RF and gradient demand of one module role (gradient quantities in channel coordinates). |
| {obj}`~pypulseqpp.MAX_GRAD_DERATE` | — | `float` | Default `grad_derate` of `apply_system_derates`. |
| {obj}`~pypulseqpp.MAX_SLEW_DERATE` | — | `float` | Default `slew_derate` of `apply_system_derates`. |
| {obj}`~pypulseqpp.MAX_PNS_DERATE` | — | `float` | Fraction of the PNS limit targeted by periodic gradient-train design. |
| {obj}`~pypulseqpp.MAX_B1_DERATE` | — | `float` | Default `b1_derate` of `apply_system_derates`, and targeted fraction of `max_b1` for excitation and refocusing pulse design. |
