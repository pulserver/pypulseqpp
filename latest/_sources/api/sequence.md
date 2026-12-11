# Sequence and system limits

The sequence container, the system limits a sequence is designed under, and
the geometry transforms applied to a finished sequence. Gradient amplitude
limits are in Hz/m, slew-rate limits in Hz/m/s and rasters in s;
{doc}`../explanations/pulseq-file` describes the format these objects
represent.

```{eval-rst}
.. currentmodule:: pypulseqpp
```

## Sequence container

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.Sequence` | System limits | `Sequence` holding libraries, blocks, definitions, system limits | Block construction, file I/O, waveform, k-space and timing analysis. |

## RF instances

{meth}`~pypulseqpp.Sequence.rf_instances` returns the RF events a sequence
plays, one per block that contains one, and the distinct RF pulses they play.
A waveform is normalised to unit peak magnitude, with its peak held beside it
in Hz; sample times are in s from the start of the RF event and flip angles in
degrees.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.RfInstances` | — | `definitions`; `definition` and `amplitude` per instance | The RF events of a sequence in block order, each with the pulse it plays and its amplitude relative to that pulse's base instance. |
| {obj}`~pypulseqpp.RfDefinition` | — | `waveform`, `peak_hz`, `time`, `delay`, `center`, `use`, `flip_deg` | One RF pulse at unit peak magnitude, with its timing, use and flip angle. |

## Field-of-view transforms

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.TransformFOV` | Rotation, translation (m), per-axis gradient scale, or 4-by-4 transform | `TransformFOV`; `apply_to_sequence` returns the transformed sequence | Prescription geometry: a rotation composed after each block's own, a translation along the channel or logical axes. |

## System limits

{func}`apply_system_derates`, {func}`cap_system` and {func}`with_module_caps`
return copies and do not modify their argument.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.Opts` | Gradient and slew limits with units, peak B1 `max_b1` with its unit, rasters, dead times, `gamma`, `B0`, the `segment_dead_time` and `segment_ringdown_time` whose sum a repetition ends on, with the `rf_ssp_clearance` and `adc_ssp_clearance` it counts from, and the scanner's `pns_model`, `pns_limit` and `forbidden_bands` | `Opts` holding limits in Hz/m, Hz/m/s, `max_b1` in Hz and rasters and times in s | System limits and rasters. |
| {obj}`~pypulseqpp.default_system` | `Opts` or `None` | The argument, or the shared default `Opts` | Default-system resolution. |
| {obj}`~pypulseqpp.apply_system_derates` | `Opts`, gradient, slew and peak-B1 fractions | `Opts` copy, limits scaled from base values | Derated design limits. |
| {obj}`~pypulseqpp.cap_system` | `Opts`, gradient, slew and peak-B1 ceilings with their units | `Opts` copy, limits lowered to the ceilings | Capped design limits. |
| {obj}`~pypulseqpp.with_module_caps` | `Opts`, per module role the gradient, slew and peak-B1 ceilings of `cap_system` | `Opts` copy holding the ceilings by role | Design limits of individual sequence modules. |
| {obj}`~pypulseqpp.module_system` | `Opts`, module role (class name, or the module's `role`) | The argument, or a copy capped by that role's ceilings | Limits a sequence module is designed under; every module's constructor applies it to its system argument. |
| {obj}`~pypulseqpp.module_costs` | `Sequence`, the modules it was built from ({obj}`~pypulseqpp.sequences.record_modules`) | {obj}`~pypulseqpp.ModuleCost` per module role | RF energy and peak, and gradient energy per axis, split by the module each event came from. |
| {obj}`~pypulseqpp.ModuleCost` | | RF energy (Hz² s), peak (Hz) and time (s); gradient energy per axis ((Hz/m)² s), peak (Hz/m) and time (s) | The load of one module role. |
| {obj}`~pypulseqpp.MAX_GRAD_DERATE` | — | `float` | Default `grad_derate` of `apply_system_derates`. |
| {obj}`~pypulseqpp.MAX_SLEW_DERATE` | — | `float` | Default `slew_derate` of `apply_system_derates`. |
| {obj}`~pypulseqpp.MAX_PNS_DERATE` | — | `float` | Fraction of the PNS limit a module's own periodic train is designed to. |
| {obj}`~pypulseqpp.MAX_B1_DERATE` | — | `float` | Default `b1_derate` of `apply_system_derates`, and the fraction of `max_b1` the excitation and refocusing modules fit their pulses to. |
