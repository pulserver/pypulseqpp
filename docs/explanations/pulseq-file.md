# Pulseq file format

A scanner plays an MR pulse sequence as waveforms on a few hardware channels,
and a design has to reach it as a finite table of numbers. The Pulseq file is
that table: a list of blocks, the events they play and the sample shapes those
events scale. This page derives what the table holds, how an echo time, a
repetition time and a receiver bandwidth are read from it, and why every time
in it lies on a raster.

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

## Worked example: one gradient-echo repetition

A two-dimensional gradient echo of 64 samples at a field of view of 0.2 m,
with a 90 degree block pulse of 1 ms, a slice-select gradient of 10 mT/m and a
readout bandwidth of 50 kHz, is four blocks. The numbers follow by hand and are
the ones {class}`~pypulseqpp.Sequence` writes.

```{figure} ../generated/figures/pulseq_file_worked_example.png
The four blocks of one repetition, with the durations of the blocks above.
Block 2 outlasts its gradients and block 4 contains no event; the lengthening
is $T_E$ and $T_R$. The arrow runs from the RF centre to the middle of the ADC
window.
```

**Block 1: excitation.** The block pulse lasts 1 ms and the flip angle is
$\pi/2$, so $A = (\pi/2)/(2\pi \cdot 1\ \mathrm{ms}) = 250$ Hz, which is
$250/42.576 = 5.87\ \mu\mathrm{T}$. The magnitude shape is constant, two
samples of 1, and the phase shape is two zeros. The slice-select gradient of
10 mT/m is $42.576\,\mathrm{MHz/T} \times 10\ \mathrm{mT/m} = 425\,760$ Hz/m,
with 200 µs ramps around a 1000 µs flat top, so it lasts 1400 µs. The block
lasts the longer of the pulse (1000 µs) and the gradient (1400 µs): $D_1 =
1400\ \mu\mathrm{s}$, which is 70 ticks of the 20 µs block raster. The slice
gradient has the area $425\,760 \times (1000 + 200)\ \mu\mathrm{s} = 510.9$ 1/m.

**Block 2: rephasing and the echo-time delay.** The slice rephaser must undo
half of that area, $-255.5$ 1/m. The readout prewinder undoes half of the
readout trapezoid, whose area is $250\,000 \times (1280 + 40)\ \mu\mathrm{s} =
330$ 1/m, so it has the area $-165$ 1/m. Both play in one millisecond, and a
pure delay of 2000 µs is added to the block: $D_2 = 2000\ \mu\mathrm{s}$, 100
ticks.

**Block 3: readout.** The 64 samples cover $N/\mathrm{FOV} = 320$ 1/m with the
flat top at $G = 320\ \mathrm{1/m} / (64 \times 20\ \mu\mathrm{s}) = 250\,000$
Hz/m, which is 5.87 mT/m. A bandwidth of 50 kHz is a dwell of 20 µs, which
$\Delta t_{\min} = 10\ \mu\mathrm{s}$ for 64 samples admits, so the window is
$64 \times 20\ \mu\mathrm{s} = 1280\ \mu\mathrm{s}$. The ADC starts 40 µs into
the block, after the ramp, and the block lasts $40 + 1280 + 40 = 1360\
\mu\mathrm{s}$, 68 ticks.

**Block 4: repetition-time delay.** A pure delay of 5000 µs, 250 ticks.

The intervals follow from the sum. $T_R = 1400 + 2000 + 1360 + 5000 =
9760\ \mu\mathrm{s}$, which the file records as `TotalDuration 0.00976`. The RF
centre is at 500 µs and the window centre at $1400 + 2000 + 40 + 640 =
4080\ \mu\mathrm{s}$, so $T_E = 3580\ \mu\mathrm{s}$. The echo falls where the
k-space coordinate returns to zero: the prewinder contributes $-165$ 1/m, the
readout ramp $+5$ 1/m and the first $640\ \mu\mathrm{s}$ of the flat top
$+160$ 1/m, which is the window centre.

Written to a file, the block table is

```
[BLOCKS]
# NUM DUR RF  GX  GY  GZ  ADC  EXT
1  70   1   0   0   1  0  0
2 100   0   3   0   2  0  0
3  68   0   4   0   0  1  0
4 250   0   0   0   0  0  0
```

with one row in the RF library (`1 250 1 2 3 500 ... e`: amplitude 250 Hz, the
shapes 1, 2 and 3, centre 500 µs, use `e` for excitation), one in the ADC
library (`1 64 20000 40 ...`: 64 samples, a dwell of 20000 ns and a delay of
40 µs), and a time shape `0 500` that spans the pulse in RF raster ticks. The
sample times reported by `adc_times` run from 3.45 ms to 4.71 ms, centred on
4.08 ms, and `rf_times` gives 0.5 ms, so the computed $T_E$ of 3.58 ms is the
one read back.

Repeating the repetition for four phase-encode lines, $k_y = \pm 0.5, \pm 1.5$
in units of $1/\mathrm{FOV} = 5$ 1/m, gives sixteen blocks. The phase encoder is a
trapezoid per line and the other events are shared, so the trapezoid library
has eight rows: the slice gradient, its rephaser, the prewinder, the readout
and four phase encoders. The RF, ADC and shape libraries stay at one row, one
row and three shapes. Block 2 of the lines differs only in its GY id.

## The repetition in a flat file

The file is a flat list. It has no loops, branches or nested blocks: a scan
that repeats a readout for each of many phase-encoding lines is written as all
the blocks of all the lines, and the loop belongs to the program that wrote it.
What an analysis wants is the unit that repeats. The lines of a Cartesian scan
differ only in the amplitude of an event, not in its timing or its shape, so
splitting each event into a *definition* (timing and shapes) and an *instance*
(amplitude and offsets) gives every line the same sequence of block
definitions. The *repetition* is the period of that sequence: the block count
of one $T_R$ for a gradient echo, one shot for an echo-planar or spiral
readout. The four-line example above has a repetition of four blocks that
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

## Conventions of the file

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

```{note}
API: {class}`~pypulseqpp.Sequence`, {meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.write`, {meth}`~pypulseqpp.Sequence.check_timing`, {meth}`~pypulseqpp.Sequence.repetition`, {class}`~pypulseqpp.Opts`, {func}`~pypulseqpp.calc_adc_timing`, {class}`~pypulseqpp.io.SequenceLibraries`, {class}`~pypulseqpp.io.Shape`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/pulseq-file`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`, {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
