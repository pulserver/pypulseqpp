# Pulseq representation

```{admonition} TL;DR
:class: tldr

- Pulseq represents a sequence as an ordered list of timed blocks that reference shared event and waveform libraries.
- The echo and repetition times follow from the block durations and event timing.
- The hardware rasters constrain event timing, including the combinations of ADC dwell time and sample count that can be used.
```

[Pulseq](https://pulseq.github.io) is an open, hardware-independent
representation of MR pulse sequences (Layton et al., 2017). A sequence
specifies the timing and waveforms of RF, gradient and acquisition events,
as well as metadata such as field of view and k-space labels. The
[Pulseq specification](https://pulseq.github.io/specification.pdf) defines
the file format.

## Blocks and channels

A Pulseq sequence consists of consecutive *blocks*, each with its own
duration. A block can contain at most one RF event, one gradient event per
channel ($x$, $y$ and $z$) and one ADC event, as well as a chain of
extensions. Events on different channels can occur concurrently, with
individual event delays measured from the start of the block. The next block
begins immediately at the end of the current block.

For example, consider a Cartesian gradient-echo sequence. The excitation
pulse and simultaneous slice-selection gradient occupy one block. The
slice rephaser, prewinder and phase-encoding gradient can be assigned to
a second block, and the readout gradient and ADC event to a third.
The remaining time before the next excitation may be assigned to a
separate delay block.

## Block timing

For block $n$, numbered from 1, the absolute start time $t_n$ (s) is
determined by the durations $D_m$ (s) of all preceding blocks:

$$
t_n = \sum_{m=1}^{n-1} D_m .
$$

An event must fit within its block, including its event delay and applicable
dead times. Extending a block beyond the duration of its events inserts
a delay; a block without events is a pure delay.

For an excitation followed by a symmetric gradient-echo readout whose
k-space centre coincides with the middle of the ADC window, the echo time
$T_E$ and the repetition time $T_R$ (s) are

$$
T_E = t_\mathrm{ADC} - t_\mathrm{RF},
\qquad
T_R = \sum_{n \in \text{repetition}} D_n .
$$

Here $t_\mathrm{RF}$ is the absolute time of the RF centre (s), including
its block start time and event delay, and $t_\mathrm{ADC}$ is the absolute
time of the ADC window midpoint (s), including the start time of its block
and its event delay. In an asymmetric acquisition, the time of the
k-space centre crossing need not correspond to the ADC window midpoint.
Echo and repetition times are realized by the schedule itself, rather than
defined by separate timing instructions.

```{figure} ../generated/figures/pulseq_file_worked_example.png
Illustrative four-block gradient echo. The second block includes a delay
after the prewinder and slice rephaser, and the fourth block is a pure delay.
The arrow marks the interval from the excitation RF centre to the middle
of the ADC window.
```

## Events, libraries and shapes

An event that occurs in multiple blocks need not be stored repeatedly.
The block table references entries by integer identifiers in shared RF,
gradient and ADC libraries. For example, 256 Cartesian phase-encoding
lines can use the same readout gradient event, which needs only one
gradient library entry.

Sampled waveforms are stored in the shape library. RF events reference
normalized magnitude and phase shapes, and arbitrary gradient events
reference a normalized waveform shape; optional time shapes encode sample
timing. Event amplitudes and offsets are stored separately. Consequently,
two pulses with the same shape but different nominal flip angles can
reference the same magnitude and phase shapes. Trapezoidal gradient
events are described by their amplitude, rise time, flat time and fall
time without a sampled waveform shape.

```{figure} ../generated/figures/block_table_and_libraries.png
Block table and referenced libraries of a written eight-line gradient-echo
sequence. Repeated event identifiers in different blocks reference the
same underlying library row.
```

### Amplitude units

Pulseq expresses RF amplitude in Hz and gradient amplitude in Hz/m.
With gyromagnetic ratio $\bar{\gamma} = \gamma/(2\pi)$ (Hz/T), the
corresponding magnetic field amplitudes are

$$
B_1 = \frac{A_{\mathrm{RF}}}{\bar{\gamma}},
\qquad
G_{\mathrm{T/m}} = \frac{G_{\mathrm{Hz/m}}}{\bar{\gamma}},
$$

where $A_{\mathrm{RF}}$ is the RF amplitude (Hz), $B_1$ the corresponding
RF magnetic field amplitude (T), and $G_{\mathrm{Hz/m}}$ and
$G_{\mathrm{T/m}}$ are the gradient amplitudes in their respective units.
The stored gradient amplitudes refer to the channel axes before any
block rotation.

An on-resonance RF pulse with constant phase and envelope magnitude
$b_1(t)$ (Hz) produces the nominal flip angle $\alpha$ (rad)

$$
\alpha = 2\pi \int b_1(t)\,\mathrm{d}t,
$$

where $t$ is time (s). The integrated gradient waveform $G(t)$ (Hz/m)
along a channel axis gives the gradient area and associated increment in
k-space along that axis:

$$
\Delta k = \int G(t)\,\mathrm{d}t ,
$$

with $\Delta k$ in 1/m. A trapezoid of amplitude $A$ (Hz/m), rise time
$\tau_\mathrm{r}$, flat time $\tau_\mathrm{f}$ and fall time
$\tau_\mathrm{d}$ (all in seconds) has area
$A[\tau_\mathrm{f}+(\tau_\mathrm{r}+\tau_\mathrm{d})/2]$.

## Rasters and receiver bandwidth

The RF, gradient, ADC and block-duration rasters define discrete time
grids for waveform and event timing. Pulseq records these raster
periods in the `[DEFINITIONS]` section of the file. The physical units of
time in the Python API are seconds.

For a conventional readout with $N$ ADC samples spanning the flat
portion of a trapezoidal gradient, the ADC dwell time $\Delta t$
must be a multiple of the ADC raster $a$, while the duration
$N\Delta t$ must be a multiple of the gradient raster $g$ (all in
seconds). For an integer ratio $r=g/a$ and $\Delta t=k a$,
with $k$ a positive integer, satisfying both rasters requires $Nk$ to be
divisible by $r$. Thus

$$
\Delta t_{\min} = \frac{a\,r}{\gcd(N,r)},
\qquad
\mathrm{BW}_{\max} = \frac{1}{\Delta t_{\min}},
$$

where $\gcd$ denotes the greatest common divisor,
$\Delta t_{\min}$ is the minimum dwell time (s) permitted by the
two rasters for this readout, and $\mathrm{BW}_{\max}$ is the
corresponding full receiver bandwidth (Hz). Additional hardware
constraints are not represented by this expression. The bandwidth
per pixel is $1/(N\Delta t)$ (Hz).

Consider an ADC raster of 2 µs and a gradient raster of 20 µs.
For $N=128$, the minimum dwell is 10 µs, corresponding to 100 kHz,
whereas for $N=100$ it is 2 µs, corresponding to 500 kHz.
A 250 kHz request (4 µs dwell) can therefore be realized for 100
samples, but the shortest permitted dwell for the 128-sample
readout is 10 µs.

```{figure} ../generated/figures/bandwidth_against_sample_count.png
The maximum full receiver bandwidth permitted by both rasters as a function
of the sample count, using the default raster periods. The four discrete
levels correspond to the common divisors of the sample count and the
raster ratio of 10.
```

The ADC timing utility selects a dwell time consistent with the
sampling duration and the supplied rasters. Timing checks identify raster
violations, insufficient event dead times and gradient discontinuities,
among other constraints.

## Example: two Cartesian gradient-echo repetitions

The following three sections of a text Pulseq file describe the first
two repetitions of a 128-sample gradient-echo acquisition.

```text
[BLOCKS]
1 109   1   0   0   1  0  0
2  50   0   2   3   4  0  0
3 196   0   5   0   0  1  0
4 645   0   0   0   0  0  0
5 109   1   0   0   1  0  0
6  50   0   2   6   4  0  0
7 196   0   5   0   0  1  0
8 645   0   0   0   0  0  0

[TRAP]
 1       400000  80 2000  80  20
 2      -386762 240  520 240   0
 3      -382775 240  520 240   0
 4     -1.3e+06 240   80 240   0
 5       151515  40 3840  40   0
 6            0 240  520 240   0

[ADC]
1 128 30000 40 0 0 0 0 0
```

The columns of `[BLOCKS]` specify the block identifier, duration
in block-raster periods and the RF, GX, GY, GZ, ADC and extension
identifiers. The duration raster is 20 µs. Therefore the four block
durations of one repetition are 2.18, 1.00, 3.92 and 12.90 ms,
summing to $T_R=20$ ms.

The two repetitions differ only in their phase-encoding gradient
identifiers: block 2 uses trapezoid 3 on the $y$ channel, and block 6
uses trapezoid 6, with zero amplitude. The other events are shared.
ADC event 1 specifies 128 samples at a dwell of 30 000 ns and a delay
of 40 µs, at the end of the readout gradient's rising ramp.

The centre of the excitation is at 1.10 ms, including its RF delay.
The midpoint of the ADC window is at
$3.18 + 0.04 + 64 \times 0.03 = 5.14$ ms,
giving $T_E=4.04$ ms. This numerical example illustrates the relationship
between file entries and sequence timing; the construction of the
corresponding RF and gradient events is covered in the Course.

## Repetition and rotation

A conventional Pulseq block table explicitly lists every block of
the sequence; scan-loop logic resides in the sequence design program.
The repeated blocks in a Cartesian scan may differ in gradient
amplitudes and RF or ADC offsets while sharing their timing and
waveform shapes. Pypulseqpp can thus analyse a sequence as a stream
of *block definitions*, grouping events with the same underlying
timing and shapes, and determine its repetition period in blocks.

In a non-Cartesian acquisition, an additional source of reuse is the
rotation extension. For instance, each rotated spiral interleaf can
reference the same gradient events and carry a separate rotation.
This avoids storing separately rotated waveforms for every shot.
The rotation transforms the stored channel axes into the logical
axes of the design. A prescription rotation can subsequently
map the logical axes to physical scanner axes.

```{figure} ../generated/figures/rotation_against_materialised_shapes.png
Shape-library size and file size for a spiral acquisition represented using
block rotation extensions or separately rotated gradient waveforms.
Rotation extensions allow reuse of the unrotated waveform shapes across
interleaves.
```

## Definitions and extensions

The `[DEFINITIONS]` section records sequence-wide metadata, such as FOV,
total duration and the four raster periods. For example, a Cartesian
acquisition can record its field of view in the FOV definition, in metres.
These definitions are separate from the labels associated with individual
blocks.

Labels identify acquisition indices and flags, such as the line, partition,
slice, echo and average number, allowing acquired samples to be organized
independently of their acquisition order. Label values persist from
block to block until set or incremented by a label extension. For example,
the LIN label identifies the phase-encoding line of an acquired readout. Other
extension types include gradient rotations, triggers, RF shims and
adjustable delays.

## Conventions

| Quantity | Pulseq text file | Python API |
|---|---|---|
| Event delays and ramp durations | µs | s |
| ADC dwell | ns | s |
| Block duration | integer multiple of the block-duration raster | s |
| RF amplitude | Hz | Hz |
| Gradient amplitude | Hz/m | Hz/m |
| Gradient area and k-space | 1/m (derived from events) | 1/m |
| RF phase shape | cycles | |
| RF and ADC phase offset | rad | rad |
| Block and library identifiers | 1-based; 0 indicates an absent event | |

```{note}
API: {class}`~pypulseqpp.Sequence`,
{class}`~pypulseqpp.Opts`, {meth}`~pypulseqpp.Sequence.add_block`,
{meth}`~pypulseqpp.Sequence.check_timing`,
{meth}`~pypulseqpp.Sequence.repetition`,
{func}`~pypulseqpp.calc_adc_timing` and
{doc}`../api/io`. The library layout and file-format details
are described in {doc}`../developer-guide/internals/pulseq-file`.
```

```{tip}
Course: {doc}`../generated/gallery/01-course/01_first_gradient_echo` and
{doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```

## References

Layton KJ, Kroboth S, Jia F, et al. (2017). Pulseq: A rapid and
hardware-independent pulse sequence prototyping framework. *Magn Reson
Med*, 77(4), 1544–1552.
[doi:10.1002/mrm.26235](https://doi.org/10.1002/mrm.26235).
