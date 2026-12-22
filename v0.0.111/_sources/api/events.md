# Events and blocks

Factories for ADC events, delay events and Pulseq extensions, and operations
on blocks and events. The factories produce compiled event objects for
{meth}`pypulseqpp.Sequence.add_block`. RF and gradient factories are documented
in {doc}`rf` and {doc}`gradients`, respectively. Times are in s, frequency
offsets in Hz and phase offsets in rad.
{doc}`../explanations/pulseq-file` describes the block and extension structure.

```{eval-rst}
.. currentmodule:: pypulseqpp
```

## Acquisition and control events

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_adc` | Samples, dwell or duration, delay, offsets | ADC event | Acquisition window. |
| {obj}`~pypulseqpp.make_delay` | Duration (s) | Delay event | Minimum block duration. |
| {obj}`~pypulseqpp.make_digital_output_pulse` | Output channel, delay, duration | Trigger event (output) | Digital output pulse. |
| {obj}`~pypulseqpp.make_label` | Label name, `SET` or `INC`, value | Label event | `LABELSET` / `LABELINC` extension. |
| {obj}`~pypulseqpp.make_rf_shim` | Complex weights, one per transmit channel | RF shim extension event | Static per-channel RF weights. |
| {obj}`~pypulseqpp.make_rotation` | Angles (rad), axis-angle, quaternion or matrices | Rotation extension event, or one per matrix | Block gradient rotation. |
| {obj}`~pypulseqpp.make_soft_delay` | Hint, ID, offset, factor, default duration | Soft delay extension event | Console-adjustable block duration. |
| {obj}`~pypulseqpp.make_trigger` | Input channel, delay, duration | Trigger event (input) | Wait for an external signal. |

## Block and event operations

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.align` | Events keyed by `left`, `center`, `right` | Events with delays set | Alignment within a block. |
| {obj}`~pypulseqpp.block_to_events` | Block or events | Tuple of events | Event extraction from a block. |
| {obj}`~pypulseqpp.calc_absolute_offsets` | RF or ADC event, system limits (`gamma`, `B0`) | Frequency offset (Hz), phase offset (rad) | Combine absolute and ppm offsets. |
| {obj}`~pypulseqpp.calc_duration` | Events or block | Duration (s) | Longest event extent. |
| {obj}`~pypulseqpp.rotate` | Gradient events, angle (rad), axis `x`/`y`/`z` | Rotated gradient events | Rotation about a channel axis. |

## Labels and tracing

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.add_supported_label` | Label name | Tuple of label names | Register a label with upstream PyPulseq. |
| {obj}`~pypulseqpp.get_supported_labels` | — | Tuple of label names | Supported label identifiers. |
| {obj}`~pypulseqpp.enable_trace` | Stack depth | `None` | Record event and block source locations. |
| {obj}`~pypulseqpp.disable_trace` | — | `None` | Stop recording source locations. |

Custom labels created with {func}`make_label` are registered automatically by
pypulseqpp when the sequence is compiled; they do not require a separate call to
{func}`add_supported_label`.

## Interoperability with PyPulseq

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
