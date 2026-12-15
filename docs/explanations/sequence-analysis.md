# Sequence analysis

A sequence file lists events; what the scanner will do with them is a set of derived quantities: where each ADC sample lies in k-space, when an echo forms, how long a repetition is and how much RF it carries. This page derives these quantities from the gradient waveforms and RF envelopes a sequence holds. A gradient waveform is the amplitude a gradient channel plays against time, an RF envelope is the complex amplitude of an RF pulse against time, and an ADC event is a window in which the receiver samples the signal.

## Phase accumulation and k-space

Transverse magnetisation at position $\mathbf{r}$ precesses at the Larmor frequency plus the offset the gradient adds there. A gradient is stated in Pulseq as the frequency offset it adds per metre, in Hz/m, so the gyromagnetic ratio $\bar\gamma = \gamma/2\pi = 42.576$ MHz/T is already contained in the amplitude. Integrating the frequency offset gives the phase, and the phase is linear in position:

$$
\varphi(\mathbf{r}, t) = 2\pi\,\mathbf{k}(t)\cdot\mathbf{r},
\qquad
\mathbf{k}(t) = \int_{t_0}^{t} \mathbf{G}(t')\,\mathrm{d}t' .
$$

Where:

- $\varphi$ is the phase accumulated since $t_0$ by magnetisation at $\mathbf{r}$, in rad.
- $\mathbf{r}$ is the position, in m.
- $\mathbf{k}(t)$ is the k-space position, in 1/m (cycles per metre).
- $\mathbf{G}(t)$ is the gradient waveform, in Hz/m. Dividing by $\bar\gamma$ gives mT/m.
- $t_0$ is the instant at which the magnetisation was last created or inverted, as defined below.

The integral is the zeroth gradient moment, or gradient area. A signal sample taken at $t$ is the Fourier transform of the object evaluated at $\mathbf{k}(t)$, so the trajectory $\mathbf{k}(t)$ at the ADC sample times is the sampling pattern of the acquisition.

A trapezoid has area

$$
A = G\left(T_{\mathrm{flat}} + \frac{T_{\mathrm{rise}} + T_{\mathrm{fall}}}{2}\right),
$$

Where:

- $A$ is the area, in 1/m.
- $G$ is the flat-top amplitude, in Hz/m.
- $T_{\mathrm{flat}}$, $T_{\mathrm{rise}}$, $T_{\mathrm{fall}}$ are the flat-top, rise and fall durations, in s.

and a sampled waveform has the running sum of its samples times the gradient raster. The three components of $\mathbf{G}$ are the logical axes of the block that plays them (readout, phase encode and slice or partition for a typical design): each block's rotation turns the channels the file stores into the logical axes before the integral is taken.

## Sampling of k-space by an ADC event

An ADC event of $N$ samples at dwell time $\Delta t$ places consecutive samples at $\Delta\mathbf{k} = \mathbf{G}\,\Delta t$ apart under a steady gradient. The field of view and the resolution follow from the spacing and the extent of the samples:

$$
\mathrm{FOV} = \frac{1}{\Delta k},
\qquad
\Delta x = \frac{1}{N\,\Delta k} .
$$

Where:

- $\Delta k$ is the k-space step along the readout, in 1/m.
- $\mathrm{FOV}$ is the field of view along that axis, in m.
- $N$ is the number of samples.
- $\Delta x$ is the pixel size, in m.

Receiver bandwidth is $1/\Delta t$ and bandwidth per pixel is $1/(N\,\Delta t)$. For $N = 128$ samples over a 256 mm field of view, $\Delta k = 3.9$ 1/m and the readout spans 500 1/m. Acquired in 1 ms this needs $G = 5\times10^{5}$ Hz/m, which is 11.7 mT/m. The positions of the samples depend on the whole gradient history since the last excitation, not only on the readout gradient: a prewinder before the readout and any phase-encode step shift the line.

## Excitation, refocusing and echo formation

The k-space position as defined above is the position of the magnetisation, so it follows what RF pulses do to it. An excitation pulse creates transverse magnetisation, and the phase starts from zero at its centre. A refocusing pulse reverses the phase of the transverse magnetisation, which sends every phase $\varphi$ to $-\varphi$. With the centres of the pulses $t_{\mathrm{exc}}$ and $t_{\mathrm{ref}}$, we write

$$
\mathbf{k}(t) =
\begin{cases}
\displaystyle\int_{t_{\mathrm{exc}}}^{t} \mathbf{G}\,\mathrm{d}t', & t_{\mathrm{exc}} \le t < t_{\mathrm{ref}},\\[2ex]
\displaystyle-\mathbf{k}(t_{\mathrm{ref}}) + \int_{t_{\mathrm{ref}}}^{t} \mathbf{G}\,\mathrm{d}t', & t \ge t_{\mathrm{ref}},
\end{cases}
$$

Where:

- $\mathbf{k}(t)$ is the position of the magnetisation excited at $t_{\mathrm{exc}}$, in 1/m.
- $t_{\mathrm{exc}}$ is the centre time of the excitation pulse, in s.
- $t_{\mathrm{ref}}$ is the centre time of the refocusing pulse, in s.
- $\mathbf{G}$ is the gradient waveform on the logical axes, in Hz/m.

The magnetisation rephases where $\mathbf{k}$ returns to the origin on every axis along which the readout moves; this is an echo. For a gradient echo the net area since the excitation vanishes. For a spin echo the area played after the refocusing pulse equals the area played between the pulses, because the inversion maps $\mathbf{k}_{\mathrm{before}}$ to $-\mathbf{k}_{\mathrm{before}}$. The echo time is

$$
\mathrm{TE} = t_{\mathrm{echo}} - t_{\mathrm{exc}},
$$

Where:

- $t_{\mathrm{echo}}$ is the time of the ADC sample nearest the origin of k-space, in s.
- $t_{\mathrm{exc}}$ is the centre time of the excitation pulse, in s.
- $\mathrm{TE}$ is the echo time, in s.

In a spin echo the refocusing pulse also lies midway between excitation and echo, $t_{\mathrm{ref}} = t_{\mathrm{exc}} + \mathrm{TE}/2$, which rephases the static field offsets the gradients do not control; the trajectory fixes where the gradient area vanishes, the timing of the refocusing pulse fixes where the field offsets rephase, and a well-formed sequence puts both at the same instant. A multi-echo train has a nearest-to-centre sample in each readout, and a readout whose k-space does not move has no echo.

## Unbroken gradient integral and field-of-view shifts

The trajectory $\mathbf{k}(t)$ is reset and inverted by pulses. The unbroken integral

$$
\mathbf{k}_u(t) = \int_{0}^{t} \mathbf{G}(t')\,\mathrm{d}t'
$$

Where:

- $\mathbf{k}_u(t)$ is the cumulative gradient area from the start of the scan, in 1/m.
- $\mathbf{G}(t)$ is the gradient waveform, in Hz/m.

ignores pulses entirely. It is the reference of a spatial shift. Moving the object by $\Delta\mathbf{r}$ changes the phase of the signal at a point of the trajectory by $2\pi\,\mathbf{k}\cdot\Delta\mathbf{r}$, and it is applied to the sequence as an RF phase offset at each pulse and an ADC phase offset and frequency offset at each readout, because the sequence cannot change the object and changes the receiver and transmitter references instead. A pulse is given $2\pi\,\mathbf{k}_u(t_p)\cdot\Delta\mathbf{r}$ at its centre $t_p$, and a readout $2\pi\,\mathbf{k}_u(t)\cdot\Delta\mathbf{r}$ at its sample times. A spin echo doubles the phase of the refocusing pulse in the signal and subtracts that of the excitation, so the signal phase relative to the ADC reference is

$$
2\pi\,\Delta\mathbf{r}\cdot\left[\mathbf{k}_u(t) - 2\,\mathbf{k}_u(t_{\mathrm{ref}}) + \mathbf{k}_u(t_{\mathrm{exc}})\right]
= 2\pi\,\Delta\mathbf{r}\cdot\mathbf{k}(t),
$$

Where:

- $\Delta\mathbf{r}$ is the shift of the field of view, in m.
- $\mathbf{k}_u$ is the unbroken integral above, in 1/m, at the instants of the sample and of the two pulse centres.
- $\mathbf{k}(t)$ is the trajectory of the previous section, in 1/m.

so the bracket reproduces exactly the reset-and-inverted trajectory, and the shifted object is seen at its new position with no phase at the echo. The unbroken integral is therefore the quantity the RF and ADC phases need, and the reset trajectory is the quantity echo formation needs.

```{figure} ../generated/figures/kspace_reset_and_unbroken.png
Two spin-echo shots with an unbalanced readout. The unbroken gradient integral
(dashed) keeps growing; the excitation-aware trajectory (solid) restarts at
each excitation, is inverted by the refocusing pulse, and crosses zero in the
middle of the readout, where the ADC samples (dots) are placed.
```

## RF flip angle, energy and power

An RF event stores a complex envelope $b_1(t)$ in Hz, the Larmor frequency offset the field adds, so the flip angle of a pulse of constant phase is

$$
\alpha = 2\pi \int |b_1(t)|\,\mathrm{d}t .
$$

Where:

- $\alpha$ is the flip angle, in rad.
- $b_1(t)$ is the complex RF envelope, in Hz. Dividing by $\bar\gamma$ gives the field in T.
- $t$ is time, in s.

The relative energy, peak power and RMS amplitude over a time $T$ are

$$
E = \int |b_1|^2\,\mathrm{d}t,
\qquad
P_{\mathrm{peak}} = \max |b_1|^2,
\qquad
b_{\mathrm{rms}} = \sqrt{E/T},
$$

Where:

- $E$ is the energy, in Hz² s.
- $P_{\mathrm{peak}}$ is the peak power, in Hz².
- $b_{\mathrm{rms}}$ is the RMS amplitude, in Hz.
- $T$ is the averaging time, in s: the sequence or a window of it.

and the mean power is $E/T$, in Hz². The values are relative: amplitudes divided by $\bar\gamma$ are tesla and powers divided by $\bar\gamma^2$ are T². On a parallel-transmit pulse every channel $c$ has its own envelope and $|b_1|^2 = \sum_c |b_{1,c}|^2$, so channel powers add and never cancel. Specific absorption rate additionally needs the tissue and the coil and is estimated by the checks of {doc}`safety-checks`.

## Repetition

Most acquisitions repeat one unit of blocks, a TR, a shot or an echo train, with only phase-encode amplitudes or rotation angles changing. The repetition is the shortest unit from the first block that every later block repeats, and its duration is the repetition time TR. It is judged on the block definitions, the events as the file stores them, and not on the waveforms they produce, so a phase-encode step or a spoke angle does not make one shot different from another. A slice acquired with its own preparation and dummy shots is one repetition, and a block played once makes the whole sequence one repetition unless its duration and channels match a block that repeats. Per-repetition quantities such as sound pressure and the power in a window are evaluated on this unit.

## Field-of-view transform

A prescription places the field of view with three operations. A scale multiplies the gradient amplitude per axis, so the field of view, which is $1/\Delta k$, scales inversely with it. A translation moves the field of view by $\Delta\mathbf{r}$ in metres, and it acts as the phases of the previous section, which makes it depend on the gradient history of the whole sequence. A rotation turns the logical axes into the physical axes of the scanner and is stored as an annotation of each block, composed after the rotation the block already holds, so many orientations share one set of waveforms. A shift along a readout axis of 10 mm at $k_u = 100$ 1/m is one full cycle of phase, $2\pi \times 100 \times 0.01$. Every analysis after the transform sees the shifted and rotated sequence.

## Worked example: a spin-echo shot

The example is a spin echo with a 9-sample readout, small enough for every number to be followed by hand; the quantities below are those returned by `calculate_kspace`, `adc_echoes`, `calc_rf_power` and `TransformFOV`.

```{figure} ../generated/figures/spin_echo_blocks_and_trajectory.png
One spin-echo shot. The 90 degree pulse (250 Hz over 1 ms) and the 180 degree pulse (500 Hz over 1 ms) are marked at their centres. The trajectory is inverted at the refocusing pulse and crosses zero at the middle ADC sample, TE after the excitation centre.
```

The blocks are, in order, an excitation of 1 ms, a prewinder of 1 ms, a refocusing pulse of 1 ms, a delay of 1.3 ms and a readout with its ADC; the shot lasts 4.7 ms.

**Readout.** A field of view of 0.2 m gives $\Delta k = 5$ 1/m. With a dwell of 40 µs the flat-top amplitude is $G = \Delta k/\Delta t = 1.25\times10^{5}$ Hz/m, 2.94 mT/m, over the acquisition duration $9 \times 40$ µs = 360 µs. The trapezoid has ramps of 20 µs and an area $A = 1.25\times10^{5}\,(360\ \mu\mathrm{s} + 20\ \mu\mathrm{s}) = 47.5$ 1/m, of which 45 1/m is flat top and 2.5 1/m the two ramps.

**Prewinder.** Refocusing inverts the area played before it, so the readout reaches $k = 0$ at its centre when the prewinder carries half of the readout area, $23.75$ 1/m, with the same sign.

**Trajectory.** At the excitation centre, 0.5 ms, $k_x = 0$. At the refocusing centre, 2.5 ms, $k_x = +23.75$ 1/m, which the pulse inverts to $-23.75$ 1/m. The ADC window starts 20 µs into the readout block, at the end of the rise, when the readout has contributed $\tfrac12 \times 1.25\times10^{5} \times 20\ \mu\mathrm{s} = 1.25$ 1/m, so the window opens at $-22.5$ 1/m. The first sample is half a dwell later, at $-22.5 + 1.25\times10^{5}\times 20\ \mu\mathrm{s} = -20$ 1/m, and consecutive samples are $\Delta k = 5$ 1/m apart. `calculate_kspace` returns

$$
k_x = -20,\ -15,\ -10,\ -5,\ 0,\ 5,\ 10,\ 15,\ 20\ \text{1/m},
$$

Where:

- $k_x$ is the k-space location of the nine ADC samples on the readout axis, in 1/m.

and `adc_echoes` places the echo at sample 4 (0-based, the fifth), the only sample at the origin.

**Echo time.** The delay of 1.3 ms places the readout centre 4.5 ms after the start: the excitation ends at 1 ms, the prewinder at 2 ms, the refocusing pulse at 3 ms and the readout block starts at 4.3 ms with a centre 0.2 ms later. The excitation centre is at 0.5 ms, so $\mathrm{TE} = 4.5 - 0.5 = 4.0$ ms, and the refocusing pulse centre at 2.5 ms is TE/2 after the excitation centre, as the spin-echo condition requires. The timing of the ADC samples returns $t = 4.34, 4.38, \dots, 4.66$ ms with the fifth at 4.5 ms.

**Phase encoding.** A phase-encode trapezoid on the $y$ channel played with the prewinder is inverted by the refocusing pulse as well. Three shots with encode areas $-2\Delta k$, $0$ and $+2\Delta k$ (areas $-10$, $0$ and $+10$ 1/m) acquire lines at $k_y = +10$, $0$ and $-10$ 1/m, which `calculate_kspace` returns.

```{figure} ../generated/figures/phase_encoding_under_refocusing.png
Readout lines of three spin-echo shots in the plane of the readout and phase-encode axes. The sign of the phase-encode area is inverted by the refocusing pulse, so the area $-2\,\Delta k$ is acquired at $k_y = +10$ 1/m.
```

**RF.** The 90 degree pulse is 250 Hz over 1 ms, so $\alpha = 2\pi \times 250 \times 10^{-3} = \pi/2$, with energy $250^2 \times 10^{-3} = 62.5$ Hz² s. The 180 degree pulse is 500 Hz over 1 ms, $\alpha = \pi$, with energy $500^2 \times 10^{-3} = 250$ Hz² s: doubling the flip angle at fixed duration quadruples the energy. The shot has $E = 312.5$ Hz² s and a peak power of $500^2 = 250\,000$ Hz². Over the 4.7 ms shot the mean power is $312.5/0.0047 = 66\,489$ Hz² and the RMS amplitude is 257.9 Hz, which `calc_rf_power` returns as (mean power, peak power, RMS, energy).

**Repetition.** Three shots whose phase-encode areas differ repeat the same five block definitions, so `repetition` returns a size of 5 blocks starting at block 1, and the sequence of 14.1 ms is three repetitions of TR = 4.7 ms. A window of $4.7$ ms holds the energy of one repetition, giving the same mean power as one shot.

**Shift.** A translation of 10 mm along the readout axis changes the sequence as follows. The unbroken integral is 0 at the excitation, 23.75 1/m at the refocusing centre and 25 1/m at the start of the ADC window. The refocusing pulse receives the phase $2\pi \times 23.75 \times 0.01 = 1.4923$ rad, and the excitation none. The ADC receives a frequency offset $G\,\Delta x = 1.25\times10^{5}\times 0.01 = 1250$ Hz, which supplies the phase accumulated across the window, and a phase offset $2\pi \times 25 \times 0.01 = \pi/2$ at its start. At the centre of the readout the receiver phase is $\pi/2 + 2\pi \times 1250 \times 0.18\ \mathrm{ms} = 2.9845$ rad, which equals $2\pi \times 47.5 \times 0.01$ since $k_u = 47.5$ 1/m there, and subtracting twice the refocusing phase gives zero: the echo of a shifted object carries no phase at $k = 0$, as the formula of the unbroken integral predicts.

## Limits of the model

The trajectory follows the spin-echo pathway the pulse uses declare: a pulse with the use `excitation`, or one with no use recorded, resets $\mathbf{k}$, and one with the use `refocusing` inverts it. The flip angle of a pulse is not evaluated, so the stimulated and other coherence pathways of a train with refocusing angles below 180 degrees are not followed. Concomitant fields, eddy currents and the gradient system response are not part of the integral; a gradient timing error is entered as a per-axis `trajectory_delay` in seconds and a background gradient as `gradient_offset` in Hz/m, and neither is estimated. A readout whose k-space does not move, such as a navigator without gradient, has no echo. The RF power is relative; absolute SAR needs a tissue and a coil model. A sequence is analysed as played: the unbroken integral needs every block before the one analysed, so a range of blocks does not integrate those before it.

## Conventions of the package

Gradient amplitudes are in Hz/m and gradient areas and k-space in 1/m, in the logical axes after each block's rotation. Times are in seconds from the start of the selected range, with 1-based block indices and 0-based sample indices. RF envelopes are in Hz, RF phase offsets and ADC phase offsets in radians, and RF phase shapes in cycles. A translation is in metres along the channel axes, or along the logical axes with `through_rotation`; the transform order is scale, then translation, then rotation. The sign convention of the phase is $+2\pi\,\mathbf{k}\cdot\mathbf{r}$ with $\mathbf{k}$ the integral of the gradient.

```{note}
API: {meth}`~pypulseqpp.Sequence.waveforms_and_times`, {meth}`~pypulseqpp.Sequence.adc_times`, {meth}`~pypulseqpp.Sequence.rf_times`, {meth}`~pypulseqpp.Sequence.calculate_kspace`, {meth}`~pypulseqpp.Sequence.adc_kspace`, {meth}`~pypulseqpp.Sequence.adc_echoes`, {meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.calc_rf_power`, {class}`~pypulseqpp.TransformFOV`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/sequence-analysis`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`, {doc}`../generated/gallery/01-course/05_radial_sampling`.
```
