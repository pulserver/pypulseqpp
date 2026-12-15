# Pulseq file format

A scanner plays a `.seq` file block after block, so a design is a table of
blocks, the events they play and the shapes those events sample. pypulseqpp
keeps that table and the libraries behind it, so that a written file matches
the one MATLAB Pulseq writes and a read file can be analysed. Every event time
falls on a raster the scanner can address, which the timing check verifies.

## Blocks and channels

An MR pulse sequence is a set of waveforms played on a small number of
hardware channels: the radiofrequency (RF) transmitter, the three gradient
axes $x$, $y$ and $z$, and the analog-to-digital converter (ADC) that samples
the signal. Pulseq describes such a set as an ordered list of *blocks*. A
block has a duration and at most one event on each channel: one RF pulse, one
gradient on each axis, one ADC window, and a chain of extensions. The events
of a block start together, each after its own delay, and run concurrently.
Consecutive blocks follow one another with no gap, so the start time of block
$n$ is the sum of the durations of blocks $1$ to $n-1$.

The unit of design is therefore the set of events that must overlap in time.
A slice-selective excitation is one block, because the RF pulse and the
slice-selection gradient play together. The slice rephaser and the
phase-encoding gradient can share a second block, and the readout gradient
with its ADC window a third. Which events share a block is decided by when they
must coincide, not by their function.

## Delays and the block duration

The duration of a block is at least the extent of its events and may be longer.
The excess is a delay, and delays are how the intervals of a sequence are
written: the echo time $T_E$ is the sum of block durations from the centre of
the excitation to the centre of the readout, and the repetition time $T_R$ is
the sum of the block durations of one repetition. Neither is a field of the
file. A block with no event on any channel is a pure delay.

```
block   1: RF + Gz            |#####|
block   2: Gz rephaser, Gx    |      ###|~~~~~~~ delay (sets T_E)
block   3: Gx readout + ADC   |  ##########|
block   4: spoilers, delay    |  ###|~~~~~~~~~~~~~~ delay (sets T_R)
                              +-----------------------------------> t
```

## Events, libraries and shapes

A waveform that is played many times is stored once. The file keeps one
*library* per kind of event (RF, gradient, ADC) and the block table refers to a
library row by its integer id. An id of zero means that the block has no event
on that channel, and ids are counted from one. A phase-encoded Cartesian scan of
256 lines plays a readout gradient 256 times; the gradient library holds one
row for it and 256 blocks point at that row.

Sampled waveforms are held in a further library of *shapes*. An RF event refers to a magnitude shape, a phase shape and optionally a time shape; an arbitrary gradient refers to one shape for its samples. A shape is a normalized array of samples, compressed by run-length encoding its derivative, so that a linear ramp of any length is a few numbers. The amplitude that scales the shape belongs to the event. Two pulses of the same waveform at different flip angles therefore share a shape and differ in a scalar. A trapezoid needs no shape: it is an amplitude with a rise, a flat and a fall time.

## Units

Amplitudes are stored in Hz for RF and Hz/m for gradients, that is, as
frequencies, not as field strengths. The Larmor relation
$f = \gamma B$, with $\gamma$ the gyromagnetic ratio in Hz/T, converts between
them. A file in these units describes the same precession whatever the nucleus,
and $\gamma$ is needed only to report a gradient in mT/m or an RF amplitude in
$\mu$T.

## Definitions and rasters

The `[DEFINITIONS]` section holds named values that apply to the whole
sequence: the field of view, the name, the total duration and the rasters.
A *raster* is the time grid of one subsystem: the RF, the gradient, the ADC
and the block durations each have one, and every event time is an integer
multiple of the raster of the channel it is on. A waveform sample, a ramp time
or a dwell time that falls between two ticks cannot be played by the hardware
and is reported by {meth}`~pypulseqpp.Sequence.check_timing`. The ADC puts one
more condition on the rasters. With $N$ samples at dwell time $\Delta t$, the
window lasts $N\,\Delta t$ and has to end on the gradient raster, while
$\Delta t$ itself is a multiple of the ADC raster; the receiver bandwidth is
$1/\Delta t$. For a gradient raster $\Delta t_\mathrm{g}$ and an ADC raster
$\Delta t_\mathrm{a}$, the shortest admissible dwell for $N$ samples is the
smallest multiple of $\Delta t_\mathrm{a}$ for which $N\,\Delta t$ is a multiple
of $\Delta t_\mathrm{g}$. This is why the bandwidth achievable depends on the
sample count.

## A flat file and the repetition

The file is a flat list. It has no loops, branches or nested blocks: a scan that repeats a readout for each of many phase-encoding lines is written as all the blocks of all the lines, and the loop belongs to the program that wrote it. What a scanner or an analysis wants, however, is the unit that repeats. For a Cartesian scan the lines differ only in the amplitude of an event, not in the event's timing or shape, so splitting each event into a *definition* (timing and shapes) and an *instance* (amplitude, offsets) makes every line the same block-definition sequence. The *repetition* is the period of that sequence: the block count of one $T_R$ for a gradient echo, one shot for an echo-planar or spiral readout.

## Labels and extensions

A block may carry extensions, typed rows that attach information to it. Labels
are counters and flags such as the line, partition, slice, echo and average
indices, which a reconstruction needs to sort the samples into k-space. A
label is sticky: it stays in force until it is set or incremented again, so
a counter that advances every block costs one row where it changes. Other
extensions carry rotations, triggers, RF shims and soft delays.

```{figure} ../generated/figures/block_table_and_libraries.png
The block table of a written eight-line gradient-echo file, the libraries its
cells index, and the shape library the RF and gradient rows index in turn. Each
library holds one row per distinct event, however many blocks play it, so the
tables below the block table are far shorter than it is.
```

## Block timing

Two rules fix the timing: the events of a block start together, each after its
own delay, and blocks follow one another with no gap. A block lasts at least as
long as its events and may last longer; the excess is a delay, which is how an
echo time or a repetition time is written. Amplitudes are in Hz and Hz/m, so
the file does not depend on the nucleus; `gamma` of {class}`~pypulseqpp.Opts`
enters only where a physical amplitude is needed.

## Derived structure

A phase encode changes an instance and not its definition, so the lines of a
Cartesian scan are one repetition. That is what {meth}`~pypulseqpp.Sequence.repetition`
reads, and what the SAR check of {doc}`safety-checks` averages over. The same
split lets one interleaf serve every shot of a radial or spiral scan: the shape
library stays the size of one repetition, and an analysis of played gradients
applies each block's rotation first.

## Raster timing

Every time is a multiple of one of four rasters: RF, gradient, ADC and block
duration. The ADC window has to end on the gradient raster and its dwell on the
ADC raster, so the sample count limits the receiver bandwidth: at the default
rasters, 128 samples admit at most 100 kHz and 100 samples admit 500 kHz.

```{note}
API: {class}`~pypulseqpp.Sequence`, {meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.write`, {class}`~pypulseqpp.io.SequenceLibraries`, {class}`~pypulseqpp.io.Shape`, {class}`~pypulseqpp.RfInstances`, {class}`~pypulseqpp.RfDefinition`, {meth}`~pypulseqpp.Sequence.remove_duplicates`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/pulseq-file`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`, {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
