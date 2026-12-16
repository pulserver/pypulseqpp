# Pulseq file

```{admonition} TL;DR
:class: tldr

- A Pulseq file is a flat list of blocks; each names at most one event per channel from shared libraries.
- Block durations, on the block raster, add to the echo and repetition times.
- Every time lies on a hardware raster, which constrains dwell times and sample counts.
```

The gradient echo is a loop of 512 blocks. A scanner plays it as waveforms on a few hardware channels, and the design has to reach it as a finite table of numbers. The Pulseq file is that table: a list of blocks, the events they play and the sample shapes those events scale. This page derives what the table holds, how an echo time, a repetition time and a receiver bandwidth are read from it, and why every time in it lies on a raster.

:::{admonition} Gradient-echo events
The excitation of {doc}`rf-and-gradient-design` and the readout of {doc}`sequence-analysis`, with the repetition time filled to 20 ms:

```pycon
>>> import numpy as np
>>> import pypulseqpp as pp
>>> system = pp.Opts(
...     max_grad=32, grad_unit="mT/m", max_slew=130, slew_unit="T/m/s",
...     rf_dead_time=100e-6, rf_ringdown_time=20e-6, adc_dead_time=10e-6,
... )
>>> rf, gz, gz_reph = pp.make_sinc_pulse(
...     flip_angle=np.deg2rad(12), duration=2e-3, slice_thickness=5e-3,
...     apodization=0.5, time_bw_product=4, delay=system.rf_dead_time,
...     system=system, use="excitation", return_gz=True,
... )
>>> fov, n = 220e-3, 128
>>> dwell, readout_time = pp.calc_adc_timing(
...     n, 26e-6, grad_raster_time=system.grad_raster_time,
...     adc_raster_time=system.adc_raster_time,
... )
>>> gx = pp.make_trapezoid("x", flat_area=n / fov, flat_time=readout_time, system=system)
>>> adc = pp.make_adc(n, dwell=dwell, delay=gx.rise_time, system=system)
>>> gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, duration=1e-3, system=system)
>>> gy_pre = pp.make_trapezoid("y", area=n / 2 / fov, duration=1e-3, system=system)
>>> def gradient_echo(steps):
...     seq = pp.Sequence(system)
...     for step in steps:
...         seq.add_block(rf, gz)
...         seq.add_block(gx_pre, pp.scale_grad(gy_pre, step), gz_reph)
...         seq.add_block(gx, adc)
...         seq.add_block(pp.make_delay(12.9e-3))
...     return seq
```
:::

## Blocks and channels

An MR pulse sequence is a set of waveforms played on a small number of
hardware channels: the radiofrequency (RF) transmitter, the three gradient axes
$x$, $y$ and $z$, and the analog-to-digital converter (ADC) that samples the
signal. Pulseq orders them into *blocks*. A block has a duration and at most
one *event* on each channel: one RF pulse, one gradient on each axis, one ADC
window, and a chain of extensions. The events of a block start together, each
after its own *event delay*, and run concurrently. Consecutive blocks follow one
another with no gap.

The unit of design is therefore the set of events that must overlap in time. A
slice-selective excitation is one block, because the RF pulse and the
slice-selection gradient play together. The slice rephaser, the prewinder and
the phase encode can share a second block, and the readout gradient with its
ADC window a third. Which events share a block follows from when they must
coincide, not from their function.

## Block duration, echo time and repetition time

Write $D_n$ for the duration of block $n$. A block lasts at least as long as
the latest end of its events, and the excess is a delay. A block with no event
on any channel is a pure delay. The start of block $n$ is

$$
t_n = \sum_{m=1}^{n-1} D_m .
$$

Where:

- $t_n$ is the start time of block $n$ (s), measured from the start of the
  sequence.
- $D_m$ is the duration of block $m$ (s).

Intervals are not fields of the file; they are differences of times that the
block durations fix. With $t_\mathrm{RF}$ the centre time of the excitation
pulse and $t_\mathrm{ADC}$ the time of the centre of the acquisition window,

$$
T_E = t_\mathrm{ADC} - t_\mathrm{RF},
\qquad
T_R = \sum_{n \in \text{repetition}} D_n .
$$

Where:

- $T_E$ is the echo time (s).
- $t_\mathrm{RF}$ is the absolute time of the RF centre (s): the start of its
  block plus its event delay plus its centre time within the pulse.
- $t_\mathrm{ADC}$ is the absolute time of the middle of the ADC window (s):
  the start of its block plus its event delay plus half of `num_samples * dwell`.
- $T_R$ is the repetition time (s), the summed durations of the blocks of one
  repetition.
- $D_n$ is the duration of block $n$ (s).

A delay is therefore how an echo time or a repetition time is written: a block
is lengthened until the interval it closes has the prescribed value.

## Events, libraries and shapes

A waveform that is played many times is stored once. The file keeps one
*library* per kind of event (RF, gradient, ADC), and the block table refers to a
library row by its integer id; ids are counted from one and an id of zero means
no event on that channel. A phase-encoded Cartesian scan of 256 lines plays one
readout gradient 256 times: the gradient library holds one row for it and 256
blocks point at that row.

Sampled waveforms sit in a further library of *shapes*. An RF event refers to a
magnitude shape, a phase shape and optionally a time shape; an arbitrary
gradient refers to one shape for its samples. A shape is a normalized array,
stored by run-length encoding its first difference, so that a constant stretch
or a linear ramp of any length is a few numbers. The scalar that scales the
shape belongs to the event: two pulses of one waveform at different flip angles
share a shape and differ in an amplitude. A trapezoid needs no shape; it is an
amplitude with rise, flat and fall times.

```{figure} ../generated/figures/block_table_and_libraries.png
The block table of a written eight-line gradient-echo file, the libraries its
cells index, and the shape library the RF and gradient rows index in turn. Each
library holds one row per distinct event, however many blocks play it, so the
tables below the block table are far shorter than it is.
```

Two integrals connect the stored numbers to physics. An RF event with envelope
$b_1(t) = A\,m(t)$ tips the magnetization through

$$
\alpha = 2\pi \int b_1(t)\,\mathrm{d}t ,
$$

Where:

- $\alpha$ is the flip angle (rad).
- $b_1(t)$ is the complex RF envelope expressed as a frequency (Hz), the
  product of the event amplitude $A$ (Hz) and the normalized magnitude shape
  $m(t)$ (dimensionless, peak 1).
- $t$ is time (s).
- The factor $2\pi$ converts the precession frequency in Hz to the angular
  frequency in rad/s.

and a gradient event with amplitude $G(t)$ moves the position in k-space by

$$
\Delta k = \int G(t)\,\mathrm{d}t .
$$

Where:

- $\Delta k$ is the gradient area (1/m), the change of the k-space coordinate
  along the channel axis.
- $G(t)$ is the gradient amplitude (Hz/m).

A trapezoid of amplitude $A$, rise time $\tau_\mathrm{r}$, flat time
$\tau_\mathrm{f}$ and fall time $\tau_\mathrm{d}$ has the area
$A\,[\tau_\mathrm{f} + (\tau_\mathrm{r}+\tau_\mathrm{d})/2]$.

## Amplitudes in Hz

Amplitudes are stored as frequencies, in Hz for RF and Hz/m for gradients,
rather than as field strengths. The Larmor relation is $f = \bar\gamma B$,
with $\bar\gamma = \gamma/2\pi$ the gyromagnetic ratio in Hz/T
($42.576\ \mathrm{MHz/T}$ for $^1$H), and `Opts.gamma` holds $\bar\gamma$. A
file in these units describes the same precession whatever the nucleus, and
$\bar\gamma$ enters only where a field strength is reported:

$$
B_1 = \frac{A}{\bar\gamma},
\qquad
G_\mathrm{T/m} = \frac{G_\mathrm{Hz/m}}{\bar\gamma} .
$$

Where:

- $B_1$ is the RF amplitude as a flux density (T).
- $A$ is the stored RF amplitude (Hz).
- $G_\mathrm{T/m}$ is the gradient amplitude in T/m, and $G_\mathrm{Hz/m}$ the
  stored amplitude in Hz/m.
- $\bar\gamma$ is the gyromagnetic ratio in Hz/T.

## Rasters

The `[DEFINITIONS]` section holds named values that apply to the whole
sequence: the field of view, the name, the total duration and the rasters. A
*raster* is the time grid of one subsystem. The RF, the gradient, the ADC and
the block durations each have one, and every event time is an integer multiple
of the raster of its channel: a waveform sample, a ramp time or a dwell time
that falls between two ticks cannot be played by the hardware.
{meth}`~pypulseqpp.Sequence.check_timing` reports it.

The ADC window is bound to two rasters at once. With $N$ samples at dwell time
$\Delta t$, the window lasts $N\,\Delta t$. The dwell is a multiple of the ADC
raster, $\Delta t = k\,a$, and the window has to end on the gradient raster $g$
so that the samples are taken on the flat top of the readout gradient:
$N k a = j g$ for an integer $j$. With $r = g/a$ an integer, this requires
$N k$ to be a multiple of $r$, which holds exactly when $k$ is a multiple of
$r/\gcd(N, r)$. The smallest dwell is

$$
\Delta t_{\min} = \frac{a\,r}{\gcd(N, r)},
\qquad
\mathrm{BW}_{\max} = \frac{1}{\Delta t_{\min}} .
$$

Where:

- $\Delta t_{\min}$ is the shortest admissible dwell time (s).
- $a$ is the ADC raster (s), and $g$ the gradient raster (s).
- $r = g/a$ is the ratio of the rasters, an integer.
- $N$ is the number of ADC samples.
- $\gcd(N, r)$ is the greatest common divisor of $N$ and $r$.
- $\mathrm{BW}_{\max}$ is the highest receiver bandwidth (Hz) the sample count
  admits; the receiver bandwidth of a dwell is $1/\Delta t$.

The bandwidth that a readout can reach therefore depends on its sample count.
At $a = 2\ \mu\mathrm{s}$ and $g = 20\ \mu\mathrm{s}$ ($r = 10$), 128 samples
have $\gcd(128, 10) = 2$ and admit no dwell below $10\ \mu\mathrm{s}$, which is
100 kHz. 100 samples have $\gcd(100, 10) = 10$ and admit $2\ \mu\mathrm{s}$,
500 kHz. A request for 250 kHz is met at 100 samples, with a dwell of
$4\ \mu\mathrm{s}$, and at 128 samples is met only at 100 kHz.

```{figure} ../generated/figures/bandwidth_against_sample_count.png
The highest receiver bandwidth each sample count admits at the default rasters.
The four levels are the four values $\gcd(N, r)$ takes for $r = 10$; a request
is met only where the ceiling reaches it.
```

## Worked example: a gradient-echo block table

The first two lines of the gradient echo, written to a file, and three of its sections:

```pycon
>>> seq = gradient_echo([-1.0, 0.0])
>>> signature = seq.write("gre.seq")
>>> text = open("gre.seq").read()
>>> def section(name):
...     start = text.index(f"[{name}]")
...     print(text[start : text.index("\n\n", start)])
>>> section("BLOCKS")
[BLOCKS]
1 109   1   0   0   1  0  0
2  50   0   2   3   4  0  0
3 196   0   5   0   0  1  0
4 645   0   0   0   0  0  0
5 109   1   0   0   1  0  0
6  50   0   2   6   4  0  0
7 196   0   5   0   0  1  0
8 645   0   0   0   0  0  0
>>> section("TRAP")
[TRAP]
 1       400000  80 2000  80  20
 2      -386762 240  520 240   0
 3      -382775 240  520 240   0
 4     -1.3e+06 240   80 240   0
 5       151515  40 3840  40   0
 6            0 240  520 240   0
>>> section("ADC")
[ADC]
1 128 30000 40 0 0 0 0 0
```

Read column by column:

- **Durations.** The second column counts ticks of the 20 µs block raster: 109, 50, 196 and 645 ticks are 2.18, 1.00, 3.92 and 12.90 ms. Their sum, 1000 ticks, is the repetition time of 20 ms.
- **Events.** Each block names at most one event per channel by library id, 0 for none. Block 1 plays RF event 1 with trapezoid 1 on $z$, the slice gradient of 400 000 Hz/m with 80 µs ramps around a 2000 µs flat top and a 20 µs delay, which places it under the RF dead time.
- **Shared events.** Blocks 2 and 6 differ only in their GY id: trapezoid 3 is the phase encoder scaled by $-1$, trapezoid 6 the same encoder at zero amplitude. Every other event of the second line reuses the rows of the first.
- **Readout.** ADC event 1 has 128 samples of 30 000 ns after a 40 µs delay, the end of the readout ramp of trapezoid 5.
- **Echo time.** The RF centre is at 0.1 + 1.0 = 1.1 ms into block 1. The readout reaches the origin 40 µs + 64 × 30 µs = 1.96 ms into block 3, which starts at 3.18 ms: $T_E = 3.18 + 1.96 - 1.1 = 4.04$ ms, the value {doc}`sequence-analysis` found from the trajectory.

The full scan of 128 lines has 512 blocks, one RF event, one ADC event and 132 trapezoids: 128 phase encoders and the four gradients every line shares.

```{figure} ../generated/figures/pulseq_file_worked_example.png
The four blocks of one repetition of a gradient echo, with the durations of the blocks above.
Block 2 outlasts its gradients and block 4 contains no event; the lengthening
is $T_E$ and $T_R$. The arrow runs from the RF centre to the middle of the ADC
window.
```

## Repetition

The file is a flat list. It has no loops, branches or nested blocks: a scan
that repeats a readout for each of many phase-encoding lines is written as all
the blocks of all the lines, and the loop belongs to the program that wrote it.
What an analysis wants is the unit that repeats. The lines of a Cartesian scan
differ only in the amplitude of an event, not in its timing or its shape, so
splitting each event into a *definition* (timing and shapes) and an *instance*
(amplitude and offsets) gives every line the same sequence of block
definitions. The *repetition* is the period of that sequence: the block count
of one $T_R$ for a gradient echo, one shot for an echo-planar or spiral
readout. The gradient echo has a repetition of four blocks that
starts at block 1, which {meth}`~pypulseqpp.Sequence.repetition` returns as
`(4, 1)`; the SAR check averages over the repetitions it finds.

A non-Cartesian scan plays one waveform at many orientations. A rotation
extension on each block, which attaches a rotation to the block's gradients,
lets one interleaf serve every shot, so the shape library holds the size of one
repetition rather than one waveform pair per shot. Any evaluation of the played
gradients applies the rotation of each block first.

```{figure} ../generated/figures/rotation_against_materialised_shapes.png
The same spiral acquisition written both ways, at interleaf counts from 8 to
64. A rotation extension per block leaves the shape library the size of one
interleaf; a rotated waveform per shot adds a pair of shapes each time, except
where a rotation carries one axis onto another and the two files deduplicate as
they are written.
```

## Labels and extensions

A block may carry extensions, typed rows that attach information to it. Labels
are counters and flags such as the line, partition, slice, echo and average
indices, which a reconstruction needs to sort the samples into k-space. A label
is sticky: it stays in force until it is set or incremented again, so a counter
that advances every block costs one row where it changes. Other extensions
carry rotations, triggers, RF shims and soft delays.

## Conventions

| Quantity | In the file | In the Python API |
|---|---|---|
| Time, delay, dwell | µs in `[RF]`, `[TRAP]` and `[ADC]` delays, ns for the dwell | s |
| Block duration | integer multiple of the block-duration raster | s |
| RF amplitude | Hz | Hz |
| Gradient amplitude | Hz/m | Hz/m |
| Gradient area, k-space | 1/m | 1/m |
| RF phase shape | cycles | |
| RF and ADC phase offset | rad | rad |
| Ids | counted from 1; 0 is no event | |

A shape is normalized, so the amplitude belongs to the event. A block
duration, event delay or dwell that is not a multiple of its raster is
reported by `check_timing`. A gradient that ends at a nonzero amplitude
before its block ends is reported as well, because the amplitude over the
remaining interval is undefined.

## Wrapping up

The file of the gradient echo is correct, and it is also the end of a chain of arithmetic: the slice gradient from the bandwidth, the rephaser from the slice gradient, the prewinder from the readout, the delay from the echo and repetition times, all rounded to rasters. Every sequence repeats that chain for its own events, and a change of one parameter, the slice thickness or the matrix, has to propagate through all of it. {doc}`sequence-modules` packages the chain once.

```{note}
API: {class}`~pypulseqpp.Sequence`, {meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.write`, {meth}`~pypulseqpp.Sequence.check_timing`, {meth}`~pypulseqpp.Sequence.repetition`, {class}`~pypulseqpp.Opts`, {func}`~pypulseqpp.calc_adc_timing`, {class}`~pypulseqpp.io.SequenceLibraries`, {class}`~pypulseqpp.io.Shape`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/pulseq-file`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`, {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
