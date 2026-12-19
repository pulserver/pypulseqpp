# Explanations

The design of an MR pulse sequence involves both the physics of signal
excitation and spatial encoding, and the construction of a timed series of
RF, gradient and acquisition events. These pages describe the underlying
principles, the abstractions used by pypulseqpp and the checks that can be
performed on a complete sequence.

The {doc}`Course <../examples/course>` develops these ideas through a series
of executable examples. The {doc}`API reference <../api/index>` documents
the interfaces of individual functions and classes.

## Physics and spatial encoding

| Page | Contents |
| --- | --- |
| {doc}`rf-and-gradient-design` | RF excitation, slice selection and gradient waveform design. |
| {doc}`sequence-analysis` | Gradient moments, k-space trajectories and echo timing. |
| {doc}`sampling-and-ordering` | Sampling patterns, view ordering and RF phase schedules. |

## Sequence design

| Page | Contents |
| --- | --- |
| {doc}`pulseq-file` | The representation of events, blocks and acquisition metadata in Pulseq. |
| {doc}`sequence-modules` | Reusable modules, their timing and the construction of sequences from a protocol. |
| {doc}`ge-sequence-design` | Design constraints for execution with Pulserver on GE HealthCare systems. |

## Verification

| Page | Contents |
| --- | --- |
| {doc}`safety-checks` | Whole-sequence checks and estimates against hardware and physiological constraints. |

## Advanced topics

| Page | Contents |
| --- | --- |
| {doc}`cpp-core` | The native representation and its role in efficient sequence design and analysis. |

```{toctree}
:hidden:

rf-and-gradient-design
sequence-analysis
sampling-and-ordering
pulseq-file
sequence-modules
ge-sequence-design
safety-checks
cpp-core
```
