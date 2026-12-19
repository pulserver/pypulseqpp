# Course

Ten lessons in sequence design. You first construct the 2D gradient-echo
sequence, extend it to radial sampling, and then construct a 3D radial
MPRAGE. The later lessons cover sequence checks, protocol-driven sequence
functions, design with reusable sequence modules, and writing a custom
module. Each lesson compares its result with the corresponding built-in
sequence. The {doc}`Tours <tours>` complement the Course with pulse-acquire,
spin-echo, EPI and spiral design examples.

For execution on GE HealthCare systems with Pulserver, refer to
{doc}`../explanations/ge-sequence-design` alongside the lessons on timing,
waveform reuse and sequence checks.

| Lesson | Contents |
| --- | --- |
| {doc}`/generated/gallery/01-course/01_first_gradient_echo` | System limits, rasters, SLR excitation, readout and phase encoding designed once, blocks and the `.seq` file |
| {doc}`/generated/gallery/01-course/02_echo_and_repetition_time` | TE and TR calculation, rephaser timing, right-aligned encoding and partial echoes |
| {doc}`/generated/gallery/01-course/03_spoiling` | Gradient spoiling, RF spoiling schedule, dummy repetitions and steady state |
| {doc}`/generated/gallery/01-course/04_labels_and_metadata` | Slice packets, calibration lines, labels and definitions: the shipped `gre2D` |
| {doc}`/generated/gallery/01-course/05_radial_sampling` | Balanced spoke, rotation extensions, number of spokes: the shipped `gre_radial2D` |
| {doc}`/generated/gallery/01-course/06_radial_mprage` | Inversion, slab, partition encoding, golden order: the shipped radial MPRAGE |
| {doc}`/generated/gallery/01-course/07_hardware_and_safety_checks` | Gradient, slew-rate, PNS, mechanical-resonance and SAR checks; design limit adjustments through `system` |
| {doc}`/generated/gallery/01-course/08_sequence_functions` | Sequence functions, protocol parameters and the command line |
| {doc}`/generated/gallery/01-course/09_sequence_modules` | MPRAGE rebuilt from the shipped sequence modules |
| {doc}`/generated/gallery/01-course/10_custom_sequence_module` | Custom T2-preparation module |

```{toctree}
:hidden:

/generated/gallery/01-course/01_first_gradient_echo
/generated/gallery/01-course/02_echo_and_repetition_time
/generated/gallery/01-course/03_spoiling
/generated/gallery/01-course/04_labels_and_metadata
/generated/gallery/01-course/05_radial_sampling
/generated/gallery/01-course/06_radial_mprage
/generated/gallery/01-course/07_hardware_and_safety_checks
/generated/gallery/01-course/08_sequence_functions
/generated/gallery/01-course/09_sequence_modules
/generated/gallery/01-course/10_custom_sequence_module
```
