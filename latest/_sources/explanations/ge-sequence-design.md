# Sequence design for Pulserver on GE

```{admonition} TL;DR
:class: tldr

- Pulserver supplies sequence functions with scanner-specific system limits and timing margins.
- Conversion to the scanner representation determines segment boundaries automatically; the repetition structure and reusable waveforms affect sequencer resources.
- Scanner execution requires additional checks on segment timing, control packets and hardware limits beyond Pulseq timing and waveform checks.
```

Pulserver converts the hardware-independent Pulseq representation into
reusable waveform definitions and virtual segments for execution on GE
HealthCare systems. This imposes scanner-specific constraints on the
otherwise hardware-independent sequence design.

## System limits and rasters

In server mode, the sequence function receives its `system`
({class}`~pypulseqpp.Opts`) from Pulserver. This specifies the field
strength, gradient amplitude, slew-rate and peak B1 limits for design,
the time rasters and additional playout margins.
Design limits account for the prescription rotation from logical to
physical gradient axes; prospective motion correction requires
rotation-independent limits.

Stand-alone designs require parameters of the intended scanner and
coil; a Course example does not establish those limits.

- RF and gradient waveform sampling, ADC dwell and count, event delays,
  and block durations must respect their corresponding system constraints.
  The ADC timing calculation accounts for the required sample-count divisor
  and compatible gradient timing.
- The converter can resample sampled RF and arbitrary gradient waveforms
  when the file and scanner rasters are whole multiples or fractions of
  one another. Event placement and block duration must already be on the
  scanner rasters.
- RF dead time and ringdown time, ADC dead time, and the segment timing
  margins are distinct quantities. Values supplied by the interpreter
  should be retained; fixed values from another interpreter, hardware
  generation or software release are not applicable by default.

## Repetition, segmentation and waveform reuse

A virtual segment is a group of consecutive blocks that can be prepared
as a unit by the interpreter. Conversion determines structural
repetitions automatically (`TRSize` can suggest a longer period if it
divides the sequence and the block definitions repeat). Each repetition
is partitioned into segments under the scanner's grouping constraints.
`TRID` is not a segmentation directive for Pulserver.

A segment junction normally requires the gradient channels to be at
rest. RF pulses associated with a readout are grouped with that readout.
`PACK_START` and `PACK_END` can explicitly delimit an indivisible group
of blocks, for example an echo train. Its boundaries must satisfy the
same gradient and timing constraints, and changes of `NOROT` (disable
prescription rotation) or `PMC` (prospective motion correction) within
the group are not allowed.

| Design choice | Effect on conversion |
| --- | --- |
| Construct each physically distinct RF, gradient and ADC event or sequence module once, outside the acquisition loop | Reuse of definitions avoids unnecessary distinct waveforms. |
| Scale encoding gradients with `scale_grad`, and update RF and ADC phase and frequency offsets per repetition | Identical waveform definitions can be reused with different instance parameters. A zero-amplitude gradient need not be replaced with a nonzero amplitude. |
| Use block rotation extensions for spokes or interleaves | The stored gradient waveforms can be shared; block rotations map channel axes to logical axes, followed by the prescription rotation to physical axes. |
| Represent dummy repetitions, calibration and imaging acquisitions with their actual events and labels | An omitted ADC event is not a readout. Distinct layouts can form distinct segments or segment variants, subject to conversion and memory constraints. |

Waveform reuse reduces waveform memory requirements; segment reuse
reduces sequencer instruction memory requirements.

## Segment timing and control packets

An active segment requires a quiet tail at its end, after gradients
return to rest and RF, acquisition and digital output activity,
including the required clearances, has ended. The sequencer gap is
accommodated within that tail or a subsequent pure delay. It is not
an unconditional interval appended to every segment. The readout
modules include the supplied `segment_dead_time`,
`segment_ringdown_time`, `rf_ssp_clearance` and `adc_ssp_clearance`
(in seconds) when calculating the minimum TR.

The scanner's SSP bus has a shared control-packet timeline. RF amplifier
and exciter control, receiver preparation and
acquisition, segment synchronisation, digital output triggers and
variable-delay WAIT packets all require non-overlapping intervals.
The available intervals depend on the entire segment layout. Short RF
pulses may require earlier amplifier unblanking, and the preparation
for a nearby readout can precede its RF pulse. The interpreter schedules
the packets within the available intervals and rejects an unschedulable
segment rather than discarding a packet or stretching the written
sequence. Packet lengths and their placement constraints depend on
the scanner platform.

## Verification

Pulseq timing and waveform checks apply over the complete sequence.
Pulserver additionally checks the physical gradient waveforms for the
prescription rotation (or rotation-independent constraints for prospective
motion correction), estimates peripheral nerve stimulation and checks
mechanical-resonance limits when configured. Conversion checks sequencer
constraints. Predownload checks control-packet placement and GE hardware
limits, including SAR, RF amplifier and gradient heating. Passing a
pypulseqpp check does not establish that a sequence is safe to run on a
scanner or on a subject.

```{note}
API: {class}`~pypulseqpp.Opts`,
{meth}`~pypulseqpp.Sequence.repetition`,
{meth}`~pypulseqpp.Sequence.check_timing`,
{func}`~pypulseqpp.calc_adc_timing` and {doc}`../api/modules`.
See the Pulserver
[scanner representation](https://pulserver.github.io/pulserver/stable/explanations/scanner-representation.html),
[IR cache](https://pulserver.github.io/pulserver/stable/technical-reference/ir-cache.html),
[design calls](https://pulserver.github.io/pulserver/stable/technical-reference/design-calls.html)
and [safety checks](https://pulserver.github.io/pulserver/stable/explanations/safety-checks.html)
for implementation-specific execution constraints. The
[pge2 sequence design rules](https://github.com/HarmonizedMRI/SequenceExamples-GE/blob/main/pge2/docs/pge2-sequence-design-rules.md)
describe the pge2 interpreter; its `TRID` convention and fixed timing
constants do not define Pulserver's constraints.
```

```{tip}
The Course introduces repeated waveform design in
{doc}`lesson 1 <../generated/gallery/01-course/01_first_gradient_echo>`,
timing in {doc}`lesson 2 <../generated/gallery/01-course/02_echo_and_repetition_time>`,
acquisition labels in {doc}`lesson 4 <../generated/gallery/01-course/04_labels_and_metadata>`,
rotations in {doc}`lesson 5 <../generated/gallery/01-course/05_radial_sampling>`
and checks in {doc}`lesson 7 <../generated/gallery/01-course/07_hardware_and_safety_checks>`.
See also the [Pulseq tutorials](https://github.com/pulseq/tutorials) for
the sequence-design progression from pulse-acquire to GRE, EPI and
non-Cartesian acquisitions.
```
