# Explanations

The pages tell one story, in order, on one running example: the RF-spoiled 2D gradient echo of Course lesson 1.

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
