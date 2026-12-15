# Explanations

These pages explain how a pulse sequence is designed and checked before it reaches a scanner. They start from the physics of slice excitation and k-space encoding, follow the sequence through sampling, the Pulseq file and the sequence functions that write it, and end with the safety checks and the C++ core that keeps them fast. Each page builds on the previous one, and all of them work on the RF-spoiled 2D gradient echo of {doc}`Course lesson 1 <../generated/gallery/01-course/01_first_gradient_echo>`: a 5 mm slice, a 220 mm field of view, a 128 × 128 matrix, a 12° flip angle and a 20 ms repetition time, on a gradient system limited to 32 mT/m and 130 T/m/s.

| Page | Question it answers |
| --- | --- |
| {doc}`rf-and-gradient-design` | How do an RF pulse and a gradient tip the magnetisation of one slice only? |
| {doc}`sequence-analysis` | The slice gives one signal: how do gradients encode position within it, and when does the echo form? |
| {doc}`sampling-and-ordering` | One line per repetition is slow: which lines can be left out, in what order are the rest played, and with which RF phase? |
| {doc}`pulseq-file` | How does a file store the resulting loop of 512 blocks for the scanner? |
| {doc}`sequence-modules` | How is that file produced from a protocol rather than by hand arithmetic? |
| {doc}`safety-checks` | A valid file may still exceed limits: may it be played? |
| {doc}`cpp-core` | How do these analyses stay fast enough to run on every protocol edit? |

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
