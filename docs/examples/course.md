# Course

Ten lessons, read in order. You build the shipped 2D gradient echo, its
radial variant and the 3D radial MPRAGE event by event, then check the
MPRAGE, make it a function of its protocol, rebuild it from sequence modules
and write a module of your own. Every lesson ends by comparing what you
built with the shipped sequence.

| Lesson | Contents |
| --- | --- |
| {doc}`/generated/gallery/01-course/01_first_gradient_echo` | System limits, rasters, SLR excitation, readout and phase encoding designed once, blocks and the `.seq` file |
| {doc}`/generated/gallery/01-course/02_echo_and_repetition_time` | TE wait with the rephaser, right-aligned encoding, TR; partial echo |
| {doc}`/generated/gallery/01-course/03_spoiling` | Spoiler joined to the readout, RF spoiling schedule, dummies, steady state |
| {doc}`/generated/gallery/01-course/04_labels_and_metadata` | Slice packets, calibration lines, labels and definitions: the shipped `gre2D` |
| {doc}`/generated/gallery/01-course/05_radial_sampling` | Balanced spoke, rotation extensions, number of spokes: the shipped `gre_radial2D` |
| {doc}`/generated/gallery/01-course/06_radial_mprage` | Inversion, slab, partition encoding, golden order: the shipped radial MPRAGE |
| {doc}`/generated/gallery/01-course/07_hardware_and_safety_checks` | Gradient, slew-rate, PNS, mechanical-resonance and SAR checks, fixed through `system` |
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
