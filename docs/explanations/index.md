# Explanations

These pages follow one scan from the first RF pulse to the file a scanner plays: the RF-spoiled 2D gradient echo of {doc}`Course lesson 1 <../generated/gallery/01-course/01_first_gradient_echo>`, with a 5 mm slice, a 220 mm field of view, a 128 × 128 matrix, a 12° flip angle and a 20 ms repetition time, on a gradient system limited to 32 mT/m and 130 T/m/s. Every page works on that scan with short snippets whose output is shown, and ends with the limitation that the next page resolves.

The story runs in seven steps. A sinc pulse under a gradient tips the magnetisation of the slice, but carries no information about position within it. Gradients encode that position in k-space, one line per repetition, so the image takes 128 repetitions. Undersampling and view ordering decide which lines are played and when, and RF spoiling handles the magnetisation each repetition leaves behind. The resulting loop of 512 blocks is stored as a Pulseq file of blocks, events and shapes. Sequence modules and functions produce that file from a protocol instead of hand arithmetic. Safety checks decide whether the file may be played: gradient, nerve-stimulation, acoustic and SAR limits. The C++ core keeps all of these analyses fast enough to run on every protocol edit.

| Page | Explains |
| --- | --- |
| {doc}`rf-and-gradient-design` | How an RF pulse and a gradient select and tip the magnetisation of a slice |
| {doc}`sequence-analysis` | How gradients encode position in k-space, and when the echo forms |
| {doc}`sampling-and-ordering` | Which k-space lines are acquired, in what order and with which RF phase |
| {doc}`pulseq-file` | How the Pulseq file stores the loop as blocks, events and shapes |
| {doc}`sequence-modules` | How sequence modules and functions produce the file from a protocol |
| {doc}`safety-checks` | Whether the sequence may be played: gradient, nerve, acoustic and SAR limits |
| {doc}`cpp-core` | How the block table is stored so that every analysis stays fast |

```{toctree}
:hidden:

rf-and-gradient-design
sequence-analysis
sampling-and-ordering
pulseq-file
sequence-modules
safety-checks
cpp-core
```
