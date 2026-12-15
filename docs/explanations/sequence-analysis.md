# Sequence analysis

Before a file is written, the questions are what the scanner will play: where
each ADC sample lands in k-space, when the echo forms, how long a repetition
is, how much RF it carries. These are computed from the sequence, as
in lessons 2 and 5 of the {doc}`Course <../examples/course>`, and they follow
the rotations and the prescription the sequence holds.

## Gradient waveform and k-space

A gradient waveform $G(t)$ is the amplitude a gradient channel plays against
time, in Hz/m: the Larmor frequency offset per metre, so the gyromagnetic
ratio is absorbed into the unit. Transverse magnetisation at position $\mathbf{r}$ accumulates a phase
$2\pi\,\mathbf{k}(t)\cdot\mathbf{r}$, where the k-space position is the time
integral of the gradient since the magnetisation was created:

$$
\mathbf{k}(t) = \int_{t_0}^{t} \mathbf{G}(t')\,\mathrm{d}t' .
$$

With $G$ in Hz/m and $t$ in s, $\mathbf{k}$ is in 1/m (cycles per metre). The
integral is the gradient area, also called the zeroth gradient moment. For a trapezoid it
is the flat-top amplitude times the flat-top duration plus the area of the two
ramps; for a sampled waveform it is the running sum of the samples times the
gradient raster. A block's gradient channels are the channel axes as the file
stores them; the block's rotation turns them to the logical axes, and the
integral is taken on the logical axes (readout, phase encode,
slice or partition).

## Position of an ADC sample

An ADC event acquires $N$ samples at dwell time $\Delta t_{\mathrm{ADC}}$. Each
sample is the signal at one value of $\mathbf{k}$, the trajectory evaluated at
the sample instant. Consecutive samples differ by
$\Delta\mathbf{k} = \mathbf{G}\,\Delta t_{\mathrm{ADC}}$, and the extent of
k-space covered by $N$ samples sets the field of view and resolution:

$$
\mathrm{FOV} = \frac{1}{\Delta k}, \qquad
\Delta x = \frac{1}{N\,\Delta k} .
$$

For $N = 128$ samples over a 256 mm field of view, $\Delta k \approx 3.9$ 1/m
and the readout spans 500 1/m. Acquired in 1 ms, this needs a flat-top
amplitude of $5\times10^{5}$ Hz/m, about 11.7 mT/m at 42.58 MHz/T. The sample positions also depend on the prewinder and any phase-encode step,
so the whole gradient history is integrated.

## Echo formation

Magnetisation dephases when $\mathbf{k}\neq 0$ and rephases when the
trajectory returns to the origin. A gradient echo forms where the net
gradient area since the excitation is zero on every axis along which the
readout moves. An excitation pulse sets $\mathbf{k} = 0$, so the integral
restarts at the centre of an excitation pulse. A refocusing pulse inverts the
phase, which maps $\mathbf{k}$ to $-\mathbf{k}$, so a spin echo forms where
the area after the refocusing pulse equals the area before it:

$$
\mathbf{k}_{\mathrm{after}} = -\mathbf{k}_{\mathrm{before}}, \qquad
\mathrm{TE} = t_{\mathrm{echo}} - t_{\mathrm{exc}} .
$$

The echo time TE is measured from the centre of the excitation pulse to the
sample of the readout nearest the origin of k-space. In a spin echo the refocusing pulse is at $\mathrm{TE}/2$ and the readout
crosses the origin at its centre, as the figure under *Method* shows. Each readout of a multi-echo train has its own
nearest-to-centre sample; a readout that does not move in k-space has no echo.

## Unbroken and reset integrals

The reset integral above is the position of the magnetisation. The unbroken integral
$\int_0^t\mathbf{G}\,\mathrm{d}t'$ from the start of the scan ignores pulses.
It is the quantity a spatial shift needs: moving the field of view by
$\Delta\mathbf{r}$ changes the phase at each point of the trajectory by
$2\pi\,\mathbf{k}\cdot\Delta\mathbf{r}$, which is the RF and ADC phase of the
shift.

## Repetition

Most acquisitions repeat one unit of blocks (one TR, one shot, one echo
train) with only phase-encode amplitudes or rotation angles changing. The
repetition is the shortest unit that the rest of the sequence repeats, and its
duration is the repetition time TR. It is detected from the block definitions,
not the waveforms, so a phase-encode step or a spoke angle does not make a
shot different. Per-repetition quantities such as sound pressure and SAR are
evaluated for this unit.

## RF power and flip angle

An RF event stores a complex envelope $b_1(t)$ in Hz, so the flip angle is

$$
\alpha = 2\pi \int |b_1(t)|\,\mathrm{d}t
$$

in radians, for a pulse whose phase is constant. A rectangular pulse of 250 Hz
over 1 ms gives $2\pi \times 0.25 = \pi/2$, a 90 degree flip. The energy
$\int |b_1|^2\,\mathrm{d}t$ in Hz² s, the peak power $\max |b_1|^2$ in Hz² and
the RMS amplitude in Hz are relative quantities: dividing amplitudes by
$\gamma$ gives tesla and powers by $\gamma^2$ gives T². That pulse has energy
$250^2 \times 10^{-3} = 62.5$ Hz² s; doubling the flip angle at fixed duration
quadruples it. On a parallel-transmit (pTx) pulse every channel has its own
envelope and the channel powers add, so channels never cancel. SAR also needs
the tissue and the coil and is estimated by the checks of {doc}`safety-checks`.

## Field-of-view shifts and rotations

A prescription places the field of view with three operations: scaling of the axes (a field of view scales inversely with the k-space step), translation in metres and rotation. A rotation is stored as an annotation of each block, so many orientations share one set of waveforms. A translation depends on the unbroken gradient area at each pulse and sample: a shift of 10 mm along a readout axis at $k = 100$ 1/m is one full cycle, $2\pi \times 100 \times 0.01$. The transform therefore changes the RF and ADC phases of the sequence, and every later analysis sees the shifted sequence.

```{figure} ../generated/figures/kspace_reset_and_unbroken.png
Two spin-echo shots with an unbalanced readout. The unbroken gradient integral
(dashed) keeps growing; the excitation-aware trajectory (solid) restarts at
each excitation, is inverted by the refocusing pulse, and crosses zero in the
middle of the readout, where the ADC samples (dots) are placed.
```

## Gradient integrals

The unbroken integral is the reference of the RF and ADC shift phases: a
translation moves a pulse or a readout by the area the gradients have swept
since the start, whatever the pulses did. The echo anchor needs the other one,
the position of the magnetisation in k-space, which an excitation resets and a
refocusing pulse inverts. {class}`~pypulseqpp.TransformFOV` carries both
across consecutive ranges as `swept_k` and `block_k_origin`.

## Field-of-view transform frames

A translation is in metres along the channel axes, or along the logical axes
with `through_rotation`. A prescription rotation is composed after the
rotation each block already holds. The phase of an RF shape is stored in
cycles, ADC modulation and phase offsets in radians.

## Repetition detection

A repetition is the shortest period of the block definitions from block 1
that every later block repeats, so a phase-encode step or a spoke angle does
not break it. A slice with its own preparation and dummy shots is one
repetition, and a block played once makes the whole sequence one unless its
duration and channels match a block that repeats.

```{note}
API: {meth}`~pypulseqpp.Sequence.waveforms_and_times`, {meth}`~pypulseqpp.Sequence.adc_times`, {meth}`~pypulseqpp.Sequence.rf_times`, {meth}`~pypulseqpp.Sequence.calculate_kspace`, {meth}`~pypulseqpp.Sequence.adc_kspace`, {meth}`~pypulseqpp.Sequence.adc_echoes`, {meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.calc_rf_power`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/sequence-analysis`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`, {doc}`../generated/gallery/01-course/05_radial_sampling`.
```
