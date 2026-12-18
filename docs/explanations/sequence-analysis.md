# Gradients and k-space

```{admonition} TL;DR
:class: tldr

- Integrating the gradient, with resets at excitation and sign inversions at refocusing pulses, determines the k-space trajectory.
- The echo is located by the trajectory along the readout axes; a spin echo additionally rephases static field offsets.
- A field-of-view translation requires RF and ADC phase corrections derived from the cumulative gradient integral without RF resets.
```

Spatial encoding in MRI is achieved by applying gradients so that the phase of the transverse magnetisation depends on position. Integrating the gradient waveform gives the k-space trajectory, and evaluating it at the ADC sample times gives the sampling coordinates. The same sequence description can be analysed to determine echo times, repeated block structures and RF energy, and can be transformed to prescribe the field of view.

## Phase accumulation and k-space

Pulseq represents the gradient as the frequency offset per unit distance, in Hz/m. Thus the gyromagnetic ratio $\bar\gamma=\gamma/(2\pi)=42.576$ MHz/T is already included in the represented amplitude. A physical gradient in T/m is obtained by dividing the Pulseq amplitude by $\bar\gamma$.

The spatially dependent phase accumulated by an initially coherent transverse magnetisation is

$$
\varphi(\mathbf r,t)=2\pi\,\mathbf k(t)\cdot\mathbf r,
\qquad
\mathbf k(t)=\int_{t_0}^{t}\mathbf G(t')\,dt',
$$

where $\varphi$ is in radians, $\mathbf r$ is position (m), $\mathbf G$ is the gradient in Pulseq units (Hz/m), $t_0$ is the excitation centre and $\mathbf k$ is the spatial frequency (1/m). This integral is the zeroth gradient moment, or gradient area. Neglecting other phase contributions, the signal at an acquisition time is a spatial Fourier measurement specified by $\mathbf k(t)$. The effect of subsequent refocusing pulses on this integral is described below.

For a trapezoid, the area is

$$
A=G\left(T_{\mathrm{flat}}+\frac{T_{\mathrm{rise}}+T_{\mathrm{fall}}}{2}\right),
$$

where $A$ is in 1/m, $G$ is the flat-top amplitude in Hz/m and the flat-top and ramp durations are in seconds. A sampled gradient waveform is integrated over its raster intervals. The rotation specified for each block is applied before the gradient is integrated, so the resulting trajectory is expressed in the logical coordinate frame of the sequence.

## Spatial encoding and readout

For an ADC event with $N$ samples acquired while a constant readout gradient is applied, the distance between successive k-space samples is $\Delta k=|G|\Delta t$, where $\Delta t$ is the dwell time (s). Uniform Cartesian sampling gives

$$
\mathrm{FOV}=\frac{1}{\Delta k},
\qquad
\Delta x=\frac{1}{N\,\Delta k},
$$

where the field of view and pixel size $\Delta x$ are in metres, $\Delta k$ is in 1/m and $N$ is dimensionless. The receiver bandwidth is $1/\Delta t$ (Hz) and the bandwidth per pixel is $1/(N\Delta t)$ (Hz). For a trajectory sampled under a varying gradient, such as a ramp-sampled readout, the k-space intervals are not generally uniform.

The gradient history determines the absolute k-space coordinates of a readout. A readout prewinder establishes the start of the line, and gradients perpendicular to the readout direction establish its phase-encoding coordinates.

### Example: Cartesian gradient echo

For a field of view of 220 mm and 128 samples (without readout oversampling), $\Delta k=4.545$ 1/m. The dwell time is quantized to the ADC raster and selected so that the total acquisition duration is compatible with the gradient raster. The following example illustrates two phase-encoding positions using a slice-selective excitation, a readout and a prewinding block.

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
```

```pycon
>>> fov, n = 220e-3, 128
>>> delta_k = 1 / fov
>>> dwell, readout_time = pp.calc_adc_timing(
...     n, 26e-6, grad_raster_time=system.grad_raster_time,
...     adc_raster_time=system.adc_raster_time,
... )
>>> gx = pp.make_trapezoid("x", flat_area=n * delta_k, flat_time=readout_time, system=system)
>>> adc = pp.make_adc(n, dwell=dwell, delay=gx.rise_time, system=system)
>>> print(f"dwell {1e6 * dwell:.0f} us, G = {gx.amplitude:.0f} Hz/m = {gx.amplitude / 42.576e3:.2f} mT/m")
dwell 30 us, G = 151515 Hz/m = 3.56 mT/m
```

The requested dwell time of 26 µs is increased to 30 µs to obtain a compatible acquisition duration. The readout gradient of $151\,515$ Hz/m corresponds to 3.56 mT/m, a receiver bandwidth of 33.3 kHz and a bandwidth per pixel of approximately 260 Hz. Each ADC sample is acquired on the flat top.

The prewinder has an area of $-A/2$, where $A$ is the full readout gradient area. A phase-encoding gradient selects the line $k_y=m\Delta k$, with $m$ the integer phase-encoding index. Scaling a single maximum-area phase-encoding gradient results in the prescribed set of lines.

```pycon
>>> gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, duration=1e-3, system=system)
>>> gy_pre = pp.make_trapezoid("y", area=n / 2 * delta_k, duration=1e-3, system=system)
>>> seq = pp.Sequence(system)
>>> def add_line(step):
...     seq.add_block(rf, gz)
...     seq.add_block(gx_pre, pp.scale_grad(gy_pre, step), gz_reph)
...     seq.add_block(gx, adc)
...     seq.add_block(pp.make_delay(12.9e-3))
>>> add_line(-1.0)
>>> add_line(0.0)
>>> k_adc = seq.calculate_kspace()[0]
>>> print(np.round(k_adc[:2, [0, 1, 63, 64, 127]], 2))
[[-288.64 -284.09   -2.27    2.27  288.64]
 [-290.91 -290.91 -290.91 -290.91 -290.91]]
>>> print(seq.adc_echoes().echo[0])
[63 64]
>>> t_adc, t_rf = seq.adc_times()[0], seq.rf_times()[0]
>>> print(f"{1e3 * (t_adc[63] - t_rf[0]):.3f} ms, {1e3 * (t_adc[64] - t_rf[0]):.3f} ms")
4.025 ms, 4.055 ms
```

The first line has $k_y=-290.9$ 1/m and the second $k_y=0$. Sampling occurs half a dwell into each interval, so the first and last readout coordinates are $-288.6$ and $+288.6$ 1/m. The readout-axis origin lies between samples 63 and 64 (zero-based), 4.025 and 4.055 ms after excitation. The readout echo is therefore centred at 4.04 ms, between ADC samples.

## Echo formation

The nominal k-space trajectory describes one coherence pathway, initially excited by an RF pulse. A refocusing pulse conjugates transverse magnetisation in the ideal spin-echo pathway, inverting its spatially dependent phase. For excitation at $t_{\mathrm{exc}}$ followed by refocusing at $t_{\mathrm{ref}}$,

$$
\mathbf{k}(t) =
\begin{cases}
\displaystyle\int_{t_{\mathrm{exc}}}^{t} \mathbf{G}(t')\,dt', & t_{\mathrm{exc}} \le t < t_{\mathrm{ref}},\\[2ex]
\displaystyle-\mathbf{k}(t_{\mathrm{ref}}^-) + \int_{t_{\mathrm{ref}}}^{t} \mathbf{G}(t')\,dt', & t \ge t_{\mathrm{ref}},
\end{cases}
$$

where $\mathbf{k}$ is in 1/m, $\mathbf G$ is in Hz/m and the two RF times are pulse centres in seconds. The superscript $-$ indicates the trajectory immediately before refocusing. Multiple refocusing pulses invert the trajectory repeatedly.

A gradient echo occurs where the spatial encoding is refocused along the readout axes, even when there is a nonzero phase-encoding coordinate along a stationary axis. For a spin echo, static off-resonance is also refocused when the refocusing pulse is centred halfway between the excitation and the desired echo. Static field offsets are not compensated by a gradient echo, so its signal remains sensitive to $T_2^*$ decay. An ideal spin echo is sensitive to $T_2$ decay.

The echo time is

$$
\mathrm{TE}=t_{\mathrm{echo}}-t_{\mathrm{exc}},
$$

the interval in seconds between the excitation centre and the echo centre. For a conventional spin echo, the refocusing centre is at $t_{\mathrm{exc}}+\mathrm{TE}/2$. The echo centre need not coincide with an ADC sample. The `adc_echoes` analysis identifies the sample or samples nearest the origin of k-space along the moving readout axes. An acquisition without a varying k-space coordinate has no echo according to this analysis.

### Example: spin echo with a nine-sample readout

The figure shows a 90° excitation, readout prewinder, 180° refocusing pulse, delay and readout. A 200 mm field of view gives $\Delta k=5$ 1/m. At a dwell time of 40 µs the flat-top readout amplitude is $G=125\,000$ Hz/m (2.94 mT/m), and the flat-top duration is 360 µs. With 20 µs ramps the total readout area is 47.5 1/m.

```{figure} ../generated/figures/spin_echo_blocks_and_trajectory.png
One spin-echo shot. The 90 degree pulse (250 Hz over 1 ms) and the 180 degree pulse (500 Hz over 1 ms) are marked at their centres. The trajectory is inverted at the refocusing pulse and crosses zero at the middle ADC sample, TE after the excitation centre.
```

The prewinder precedes the refocusing pulse. Its area must therefore be positive, $A/2=23.75$ 1/m, because refocusing inverts that gradient moment before the readout. At the start of the ADC window the rising readout ramp has contributed 1.25 1/m, placing the trajectory at $-22.5$ 1/m. The first sample follows half a dwell later; the nine sample locations (1/m) are

$$
k_x=-20,\ -15,\ -10,\ -5,\ 0,\ 5,\ 10,\ 15,\ 20.
$$

The excitation and refocusing centres occur at 0.5 ms and 2.5 ms, respectively. The centre of the readout (sample 4) occurs at 4.5 ms, so the gradient-echo and static off-resonance rephasing conditions coincide at $\mathrm{TE}=4$ ms.

The same trajectory inversion applies to the phase-encoding gradient. A phase-encoding area of $-2\Delta k$ played before refocusing produces a line at $k_y=+2\Delta k$; a positive area produces a negative coordinate.

```{figure} ../generated/figures/phase_encoding_under_refocusing.png
Readout lines of three spin-echo shots in the plane of the readout and phase-encode axes. The sign of the phase-encode area is inverted by the refocusing pulse, so the area $-2\,\Delta k$ is acquired at $k_y = +10$ 1/m.
```

## Repeated block patterns

Sequences frequently repeat a block pattern while varying event amplitudes, phases or rotations. A repeated pattern may be a TR, a shot, or a more extensive preparation and acquisition train. The `Sequence.repetition` analysis identifies a period of the block table, not a spin-physics repetition time inferred from an arbitrary RF pulse. It recognises reuse of block definitions despite changes in phase-encoding amplitude or readout orientation, with a matching rule based on block timing and active channels when no exact repeating definition pattern is found. If the sequence does not repeat, it reports the whole sequence as the repetition. A compatible `TRSize` definition can specify a longer repeated period.

For the two gradient-echo lines above, each repetition consists of four blocks and has a duration of 20 ms:

```pycon
>>> print(seq.repetition(), f"{seq.duration()[0]:.2f} s")
(4, 1) 0.04 s
```

The three spin-echo shots illustrated above, with different phase encodings, have five blocks per repetition and durations of 4.7 ms per shot.

## RF energy and power

RF power analysis measures the relative energy of the RF waveforms, rather than specific absorption rate (SAR). For a complex RF envelope $b_1(t)$ in Hz over an averaging interval $T$ in seconds, the relative energy, peak power and RMS amplitude are

$$
E=\int_0^T |b_1(t)|^2\,dt,\qquad
P_{\mathrm{peak}}=\max_{t}|b_1(t)|^2,\qquad
b_{\mathrm{rms}}=\sqrt{\frac{E}{T}},
$$

with units Hz² s, Hz² and Hz, respectively. The mean power is $P_{\mathrm{mean}}=E/T$ in Hz². For a pulse with multiple RF transmit channels, the channel contributions to relative power add, $\sum_c|b_{1,c}|^2$. The corresponding physical-field quantities in T or T² are obtained using $\bar\gamma$ or $\bar\gamma^2$ respectively. SAR requires additional information about the transmit coil and the subject.

For the spin-echo shot above, the RF amplitudes of the two rectangular 1 ms pulses are 250 Hz and 500 Hz. Their energies are 62.5 and 250 Hz² s, respectively: at fixed duration, doubling the flip angle quadruples the energy. The shot therefore has a total energy of 312.5 Hz² s and a peak power of 250 000 Hz². Averaged over the 4.7 ms shot, the mean power is 66 489 Hz² and the RMS amplitude is 257.9 Hz. The sequence-level `calc_rf_power` method returns the mean and peak power, RMS amplitude and energy, and can evaluate the RF load over a specified time window.

## Field-of-view translations

A field-of-view translation $\Delta\mathbf r$ (m) changes the phase reference of the excitation and receiver. In the Pulseq phase convention, the phase correction associated with a spatial shift can be computed using the cumulative gradient area

$$
\mathbf{k}_u(t)=\int_0^t\mathbf G(t')\,dt'.
$$

Unlike the trajectory used to locate ADC samples, $\mathbf k_u$ (1/m) is not reset or inverted by RF pulses. An RF pulse is assigned the phase reference $2\pi\mathbf{k}_u(t_p)\cdot\Delta\mathbf r$ at its centre $t_p$. A readout has the corresponding phase reference at each sample. Under a constant readout gradient, a frequency offset accounts for the linear variation of this reference with time; with a varying gradient, a time-dependent phase modulation is required.

In the ideal spin-echo pathway, twice the refocusing pulse phase enters with the opposite sign to the excitation pulse phase. The difference between the receiver reference and the resulting pulse phase combination is therefore

$$
2\pi\,\Delta\mathbf r\cdot
\left[\mathbf k_u(t)-2\mathbf k_u(t_{\mathrm{ref}})+\mathbf k_u(t_{\mathrm{exc}})\right]
=2\pi\,\Delta\mathbf r\cdot\mathbf k(t).
$$

The bracket is precisely the reset-and-inverted gradient integral for this pathway. The accumulated relative phase associated with a field-of-view displacement is zero at the k-space origin.

```{figure} ../generated/figures/kspace_reset_and_unbroken.png
Two spin-echo shots with an unbalanced readout. The unbroken gradient integral
(dashed) keeps growing; the excitation-aware trajectory (solid) restarts at
each excitation, is inverted by the refocusing pulse, and crosses zero in the
middle of the readout, where the ADC samples (dots) are placed.
```

For the spin echo described above, a 10 mm translation along the readout direction gives a refocusing phase of $2\pi\times23.75\times0.01=1.4923$ rad. At the opening of the ADC window the unbroken gradient integral is 25 1/m, giving an ADC phase offset of $\pi/2$ and a frequency offset of 1250 Hz under the constant readout gradient. At the centre of the ADC window, 180 µs later, the phase reference is $2.9845$ rad, twice the refocusing phase. The resulting difference is zero, as required at $k_x=0$.

## Field-of-view transformation

The field-of-view prescription can be expressed by scaling, translation and rotation. Scaling the amplitude along a channel axis by a positive factor changes the spatial-frequency spacing proportionally and the field of view inversely. Translation changes the transmitter and receiver phase references as derived above. Rotation changes the orientation of the encoding axes. In pypulseqpp, the transformation is performed in the order scale, translation and rotation. A block rotation is composed with its existing rotation; it need not introduce new gradient waveform definitions.

The translation convention depends on whether the translation is defined on channel axes or on logical axes after the block rotation (`through_rotation`). Specific Pulseq labels may exempt blocks from individual transformation operations. The exact conventions for ranges, coordinate frames and stored phase shapes are part of the transform's interface.

## Scope of sequence analysis

The nominal k-space analysis follows the RF-use annotations in the file: excitation pulses (including pulses with no use specified) reset the integral, and refocusing pulses invert it. It does not evaluate whether the RF waveform actually creates or refocuses the intended magnetisation, nor does it follow the stimulated-echo and other coherence pathways of a refocusing train. The calculation does not model concomitant fields, gradient impulse responses or eddy currents. A known gradient timing correction or background gradient may be supplied for k-space analysis; the analysis does not estimate those effects from the sequence.

The cumulative integral used for the transformation depends on the preceding blocks. Analysis limited to a range of blocks must account for its starting state where appropriate. RF energy and power are relative quantities, not an absolute SAR estimate.

In the package, gradient amplitude is in Hz/m and k-space in 1/m. Times are in seconds; a selected block range is measured from its first block. Block indices are one-based and sample indices zero-based. RF and ADC offsets use Hz and radians; RF phase shapes use cycles. The spatial phase convention is $+2\pi\mathbf k\cdot\mathbf r$.

```{note}
API: {doc}`../api/sequence`, {meth}`~pypulseqpp.Sequence.calculate_kspace`, {meth}`~pypulseqpp.Sequence.adc_echoes`, {meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.calc_rf_power` and {class}`~pypulseqpp.TransformFOV`. Detailed conventions and ranges: {doc}`../developer-guide/internals/sequence-analysis`.
```

```{tip}
Examples: {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`, {doc}`../generated/gallery/01-course/05_radial_sampling` and {doc}`../generated/gallery/02-tours/01_fid_and_spin_echo`.
```
