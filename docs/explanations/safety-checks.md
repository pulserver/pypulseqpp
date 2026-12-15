# Safety checks

```{admonition} TL;DR
:class: tldr

- Gradient amplitude and slew rate are checked per physical axis after rotation.
- Nerve stimulation, mechanical resonances, acoustic noise and SAR are estimated from the played waveforms under stated models.
- A passing check bounds these quantities; it does not establish that a scan is safe.
```

The gradient echo plays as written: every event of its file fits the system limits it was designed under. Whether it may be played is a different question. A sequence is a set of gradient and RF waveforms, and the scanner, the subject and the building around them limit what those waveforms may be. This page derives the quantities that `pypulseqpp.safety` computes from the played waveforms: the amplitude and slew rate against the amplifier limits, the nerve response, the gradient spectrum against mechanical resonances, the sound pressure and the specific absorption rate (SAR). Each is an estimate under a stated model, evaluated before the scan.

## Hardware and physiological limits

Limits are of two kinds. Hardware limits (gradient amplitude, slew rate) belong to the amplifiers and the gradient coil. Physiological and regulatory limits (nerve stimulation, acoustic noise, SAR) bound the effect of the fields on the subject. Each is a functional of the waveforms the sequence plays, so each is computed from the gradients and RF it contains, in the physical frame in which the limit is stated.

```{figure} ../generated/figures/safety_checks_on_one_sequence.png
Three checks on one echo-planar shot, each a played quantity against its
limit: the gradient amplitude against `max_grad`, the nerve response against
its threshold, and a 20 ms window's spectrum against a forbidden band placed
on the train's fundamental.
```

A check returns whether the computed quantity stays within its limit, together with a report of the quantity. It does not establish that a sequence is safe to run on a scanner or on a subject: the models are partial (the chronaxie coefficients, VOPs and acoustic response are inputs, and the vendor's own monitoring, RF coil heating and gradient heating are not modelled), and only the quantities derived below are evaluated.

## Gradient amplitude and slew rate

Gradient amplitude $G$ is limited by the amplifier current, and slew rate $S = \mathrm{d}G/\mathrm{d}t$ by the amplifier voltage available against the coil inductance, $V = L\,\mathrm{d}I/\mathrm{d}t$. Pulseq expresses both in Hz/m and Hz/m/s, and `max_grad` and `max_slew` of the system description apply to each gradient axis separately; $\gamma/2\pi = 42.576$ MHz/T converts to mT/m and T/m/s.

The shortest lobe of area $A$ (1/m) under a slew limit alone is a triangle. Its ramps slew at $S_{\max}$ for a time $T/2$ and reach the peak $G_p = S_{\max}T/2$, so $A = G_p T/2 = G_p^2/S_{\max}$:

$$
G_p = \sqrt{A\,S_{\max}}, \qquad T = 2\sqrt{\frac{A}{S_{\max}}}.
$$

Where:

- $G_p$ is the peak amplitude of the triangle (Hz/m).
- $A$ is the lobe area, the gradient moment per unit $\gamma/2\pi$ (1/m).
- $S_{\max}$ is the slew-rate limit (Hz/m/s).
- $T$ is the lobe duration (s).

When $G_p$ exceeds `max_grad` the lobe acquires a flat top: the ramps last $G_{\max}/S_{\max}$ each and the plateau lasts $A/G_{\max} - G_{\max}/S_{\max}$.

For $A = 500$ 1/m and $S_{\max} = 200$ T/m/s $= 8.515\times10^{9}$ Hz/m/s, the triangle peaks at $2.063\times10^{6}$ Hz/m, 48.5 mT/m, and lasts 0.485 ms. Capped at $G_{\max} = 40$ mT/m, the ramps last 0.2 ms each and the plateau $(500 - 340.6)/1.703\times10^{6}\ \mathrm{s} = 0.094$ ms. The designed event is quantised to the gradient raster, 10 µs: `make_trapezoid` returns ramps of 0.26 ms and a peak of 45.2 mT/m for the triangle, and ramps of 0.2 ms, a plateau of 0.1 ms and a peak of 39.1 mT/m for the capped lobe. Rounding the durations up keeps the area and lowers the amplitude, so the played lobe stays within both limits.

```{figure} ../generated/figures/lobe_against_slew_and_amplitude_limits.png
The lobe of area 500 1/m at 200 T/m/s under `max_grad` of 100 mT/m and of
40 mT/m, with the continuous triangle as a dotted line. The lower limit adds a
plateau; both designed lobes are slightly longer and lower than the
triangle because their durations are rounded up to the raster.
```

At a block boundary the amplitude on each axis steps from the last sample of one block to the first of the next. A step is realisable when the amplifier can slew through it within one gradient raster:

$$
|\Delta G| \le S_{\max}\,\Delta t_{\mathrm{grad}}.
$$

Where:

- $\Delta G$ is the change of amplitude across the boundary on one axis (Hz/m).
- $\Delta t_{\mathrm{grad}}$ is the gradient raster time (s).

At 200 T/m/s and 10 µs the bound is 2 mT/m. Every axis must also end the sequence at zero.

## Per-axis limits and rotation

The limits are stated on the physical axes of the gradient coil, while a design is written on logical axes. Each block's rotation turns its gradients from the channel axes they are stored on to the logical axes, and the prescription rotation turns the logical axes to the physical ones, composed after the block's own. A rotation moves a gradient vector between axes without changing its magnitude. A readout along x at $G_{\max}$ rotated by 45 degrees about z puts $G_{\max}/\sqrt{2}$ on x and on y, within the limit on each. Conversely, a design with two logical axes at $G_{\max}$ at the same time has magnitude $\sqrt{2}\,G_{\max}$, and some orientation of it puts a component above the per-axis limit; only axis-aligned orientations keep both within it.

The amplitude and slew checks therefore read the waveforms after the rotations, and compare the per-axis peaks with the limit. The simultaneous vector magnitude $\max_t|\mathbf{G}(t)|$ is reported and not compared with a limit. It is smaller than the root-sum-square of the three axis peaks, because the axes peak at different times.

:::{admonition} Gradient-echo events
For the checks below, the excitation of {doc}`rf-and-gradient-design` and the readout of {doc}`sequence-analysis`, with the repetition time filled to 20 ms:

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

In the gradient echo the largest gradient is the slice rephaser, and it plays together with the readout prewinder and the phase encoder:

```pycon
>>> seq = gradient_echo(np.arange(-64, 64) / 64)
>>> ok, report = pp.safety.check_max_grad(seq)
>>> print(ok, report.per_axis.axis, report.per_axis.block, f"{report.per_axis.value / 42.576e3:.1f} mT/m")
True z 2 30.5 mT/m
>>> print(f"vector {report.vector.value / 42.576e3:.1f} mT/m, limit {report.limit / 42.576e3:.1f} mT/m")
vector 33.1 mT/m, limit 32.0 mT/m
```

- The check passes: the largest per-axis value is the rephaser on $z$ in block 2, 30.5 mT/m.
- In the same block the prewinder plays 9.1 mT/m on $x$ and the first phase encoder 9.0 mT/m on $y$, so the vector reaches $\sqrt{30.5^2 + 9.1^2 + 9.0^2} = 33.1$ mT/m.
- An oblique prescription that turned this vector onto one physical axis would put 33.1 mT/m on it, above the limit. The per-axis check after rotation catches that orientation; the axis-aligned scan passes.

## Peripheral nerve stimulation

A changing gradient field induces an electric field in the body. When it depolarises a peripheral nerve the subject feels stimulation. For a rectangular stimulus of duration $\tau$, the rheobase-chronaxie model gives the slew rate at the threshold of stimulation:[^irnich]

$$
S(\tau) = S_{\mathrm{rh}}\left(1 + \frac{c}{\tau}\right).
$$

Where:

- $S(\tau)$ is the slew rate that just stimulates when held for $\tau$ (T/m/s).
- $S_{\mathrm{rh}}$ is the rheobase, the threshold for a long stimulus (T/m/s).
- $c$ is the chronaxie, the duration at which the threshold is $2\,S_{\mathrm{rh}}$ (s).
- $\tau$ is the duration of the stimulus (s).

A short ramp therefore tolerates a higher slew rate than a long one. A real gradient waveform is not rectangular, and the response depends on the preceding slew history. The model is generalised by convolving the slew waveform $S_a(t)$ of each physical axis $a$ with a kernel whose integral over a duration $\tau$ reproduces the strength-duration relation:

$$
R_a(t) = \frac{\alpha_a}{S_{\mathrm{rh},a}} \int_{0}^{t} S_a(t')\,\frac{c}{\left(c + t - t'\right)^{2}}\,\mathrm{d}t',
\qquad
R(t) = \sqrt{R_x^2 + R_y^2 + R_z^2}.
$$

Where:

- $R_a(t)$ is the response of axis $a$ (dimensionless, 1 at threshold).
- $\alpha_a$ is a dimensionless response scale; the threshold of a rectangular stimulus is $S_{\mathrm{rh},a}/\alpha_a\,(1 + c/\tau)$.
- $S_{\mathrm{rh},a}$ is the rheobase of axis $a$ (T/m/s).
- $S_a(t')$ is the slew rate on the physical axis $a$ (T/m/s).
- $c$ is the chronaxie shared by the axes (s).
- $R(t)$ is the combined response, compared with 1.

The kernel integrates over $[0,\tau]$ to $\tau/(c+\tau)$, so a constant slew $S$ held for $\tau$ gives $R = \alpha S\tau/\bigl(S_{\mathrm{rh}}(c+\tau)\bigr)$, which equals 1 at the strength-duration threshold. The whole sequence is evaluated from rest in one pass, and the check reports the peak of $R$. With coefficients that are equal on every axis, a rotation leaves $R$ unchanged; per-axis coefficients make it depend on the prescription. A SAFE description of a gradient coil replaces the kernel by a sum of three exponentials with coefficients per axis; the check treats the two model families alike.

```{figure} ../generated/figures/strength_duration.png
Slew rate at unity response against ramp duration for a demonstration
chronaxie model and the PyPulseq SAFE example hardware description. Each
curve approaches its rheobase for long ramps and rises by a factor of 2 at
the chronaxie.
```

Take $S_{\mathrm{rh}} = 20$ T/m/s, $\alpha = 1$ and $c = 0.4$ ms, and a gradient ramp that slews at 30 T/m/s. For a 0.4 ms ramp, $R = 30\cdot0.4/(20\cdot0.8) = 0.75$; for a 4 ms ramp, $R = 30\cdot4/(20\cdot4.4) = 1.364$. The thresholds at these durations are 40 and 22 T/m/s. `check_pns` returns 0.75 and 1.364 at the ends of the ramps, and the second sequence fails.

```{figure} ../generated/figures/ramp_duration_and_nerve_response.png
Response of a trapezoid with a ramp of 0.4 ms and of 4 ms, both slewing at
30 T/m/s, with a plateau of 2 ms. The response rises on each ramp, peaks at
its end and decays on the plateau; the longer ramp passes the threshold
although the slew rate is equal.
```

## Mechanical resonances

A gradient coil sits in the static field, so a current in it produces Lorentz forces, and the coil structure has mechanical resonances. A gradient waveform with a strong spectral line at one of them excites vibration. A scanner states forbidden bands: frequency ranges, on one axis or all, in which the gradient amplitude must stay below a tolerance.

The spectrum is taken over windows of duration $T_W$. Each window of samples $g_n$ on one physical axis is mean-subtracted, tapered by a Hann window $w_n$, zero-padded and transformed to $X_k$. The amplitude of bin $k$ is

$$
A_k = \frac{2\,|X_k|}{\sum_n w_n},
$$

Where:

- $A_k$ is the amplitude of the line in bin $k$ (mT/m, after conversion with $\gamma$).
- $X_k$ is the discrete Fourier transform of $w_n\,(g_n - \bar g)$ (Hz/m).
- $w_n$ is the Hann taper, $\sum_n w_n$ its coherent gain.

A sustained sinusoid of amplitude $A$ at a bin frequency reads $A$. The Hann main lobe spans $\pm 2/T_W$: a strong line outside a band leaks into it up to $\pm100$ Hz for a 20 ms window, which a longer window separates from a short train that truly lies in the band.

Echo-planar readouts are the typical source of a line. A train that alternates between $+G$ and $-G$ with ramps of duration $r$ (the full transition from $-G$ to $+G$), at echo spacing $\Delta t$, is a square wave of period $P = 2\Delta t$ smoothed by a boxcar of width $r$. Its Fourier series has the odd harmonics

$$
b_h = \frac{4G}{\pi h}\,\operatorname{sinc}\!\left(\frac{\pi h r}{P}\right), \qquad h = 1, 3, 5, \dots, \qquad f_h = \frac{h}{2\,\Delta t},
$$

Where:

- $b_h$ is the amplitude of harmonic $h$ (same unit as $G$).
- $G$ is the plateau amplitude (mT/m).
- $h$ is the harmonic number.
- $\operatorname{sinc}(x) = \sin x / x$.
- $r$ is the duration of each transition (s).
- $P$ is the period (s), twice the echo spacing $\Delta t$.
- $f_h$ is the frequency of harmonic $h$ (Hz).

The fundamental lies at $1/(2\Delta t)$, 1 kHz for an echo spacing of 0.5 ms, with an amplitude between $8G/\pi^2$ (triangular, $r = P/2$) and $4G/\pi$ (square, $r \to 0$).[^hedeen] For $G = 30$ mT/m, $\Delta t = 0.5$ ms and $r = 0.15$ ms the hand values are $b_1 = 38.20\cdot0.9636 = 36.80$ mT/m, $b_3 = 8.90$ mT/m and $b_5 = 2.29$ mT/m. The spectrum of a 20 ms window of this train, read by `mech_resonance_spectrum`, gives 36.79, 8.88 and 2.29 mT/m. A band from 900 to 1100 Hz with a tolerance of 0 (threshold 10 mT/m) is violated by this train, and a band with a tolerance of 40 mT/m is not.

```{figure} ../generated/figures/trapezoid_train_line_spectrum.png
A trapezoidal train of 30 mT/m with 0.5 ms echo spacing and the amplitude
spectrum of a 20 ms Hann window of it. The lines at 1, 3, 5 and 7 kHz
coincide with the closed-form harmonics; the line width is that of the
window's main lobe.
```

Echo-spacing lockout tables state a tolerance as a gradient amplitude: the echo spacing is locked when the readout gradient exceeds it. A spiral or cone has no echo spacing; its spectrum is set by the rotation frequency $|\mathbf{g}\times\dot{\mathbf{g}}|/(2\pi|\mathbf{g}|^2)$ of the gradient vector. `traj_to_grad` reads the interleaf's own spectrum, lowers the amplitude where that frequency lies in a band the waveform fails, and bends the envelope below it; an interleaf whose spectrum passes is left as the limits shape it.

The criterion applies to the commanded waveform. It models neither the transfer function of the coil nor its acoustic output.

## Acoustic noise

The same forces make the gradient coil radiate sound. The sound pressure is estimated by filtering the gradient waveform of the loudest repetition, played without end, by the acoustic transfer function of each axis:

$$
p(t) = \sum_{a\in\{x,y,z\}} \mathcal{F}^{-1}\!\left[H_a(f)\,\mathcal{F}[G_a](f)\right](t), \qquad
L = 20\log_{10}\frac{p}{p_0}.
$$

Where:

- $p(t)$ is the sound pressure (Pa).
- $H_a(f)$ is the transfer function of axis $a$ (Pa per mT/m), complex, in the physical frame.
- $G_a$ is the gradient waveform on axis $a$ (mT/m), one repetition taken as periodic.
- $\mathcal{F}$ is the Fourier transform over that period.
- $p_0 = 20\ \mu\mathrm{Pa}$ is the reference pressure.
- $L$ is the level (dB): of the peak $|p|$, of the root-mean-square pressure, or, with the A-weighting of IEC 61672 applied to the harmonics before the average, in dB(A).

The peak level and the A-weighted average level are compared with the limits of IEC 60601-2-33, `PEAK_LIMIT_DB` and `AVERAGE_LIMIT_DBA`, the defaults of the check. A flat transfer function $H = 0.5$ Pa per mT/m is not a physical coil, but turns $p$ into a scaled copy of $G$ and so gives a hand calculation. A train of trapezoids of 30 mT/m with ramps of 0.3 ms and plateaus of 1.4 ms, one per 2 ms, has $p_{\max} = 15$ Pa, a level of 117.50 dB, and a mean square $G^2(1.4 + 2\cdot0.3/3)/2 = 0.8\,G^2$, so $p_{\mathrm{rms}} = 13.4$ Pa and 116.53 dB. `check_spl` reports 117.52 dB and 116.53 dB, and 105.3 dB(A) once the weighting is applied, above the 99 dB(A) limit.

## Specific absorption rate

RF power absorbed in tissue heats it. The specific absorption rate is the absorbed power per unit mass (W/kg), and local SAR depends on position. For a transmit array with channel drive vector $\mathbf{v}$ of complex amplitudes at peak, the local SAR at a point is a quadratic form

$$
\mathrm{SAR}(\mathbf{r}) = \mathbf{v}^{\mathsf H} Q(\mathbf{r})\,\mathbf{v},
$$

Where:

- $\mathbf{v}$ is the vector of channel drive amplitudes, $N_c$ complex entries, in the drive unit of the matrices.
- $Q(\mathbf{r})$ is the Hermitian $N_c\times N_c$ sensitivity matrix at position $\mathbf{r}$ (W/kg per unit drive squared), from an electromagnetic simulation of the coil and a body model.
- $\mathbf{v}^{\mathsf H}$ is the conjugate transpose.

SAR is therefore quadratic in the drive: doubling every channel amplitude quadruples it. Virtual observation points (VOPs) $Q_k$ compress the per-point matrices into a small set whose largest value $\max_k \mathbf{v}^{\mathsf H}Q_k\mathbf{v}$ bounds the local SAR over the body model.[^eichfelder] Global SAR, averaged over the exposed region (here the head), uses one matrix $Q_G$ per body model.

The drive of channel $c$ is $v_c(t) = d_c\,s_c\,b_c(t)$ with the RF waveform $b_c(t)$ in Hz, the shim weight $s_c$ of the block (equal weights of magnitude $1/\sqrt{N_c}$ for a single-channel pulse) and the drive per hertz $d_c$. SAR is averaged over a window, each repetition of the sequence being one window; no regulatory averaging interval is applied:

$$
\mathrm{SAR}_{\mathrm{local}}(W) = \frac{M}{T_W}\max_k\int_W \mathbf{v}^{\mathsf H}Q_k\,\mathbf{v}\,\mathrm{d}t, \qquad
\mathrm{SAR}_{\mathrm{global}}(W) = \frac{M_G}{T_W}\int_W \mathbf{v}^{\mathsf H}Q_G\,\mathbf{v}\,\mathrm{d}t.
$$

Where:

- $W$ is the averaging window, one repetition, and $T_W$ its duration (s).
- $M \ge 1$ and $M_G \ge 1$ are the safety factors, carried by the VOP file, that multiply local and global SAR separately.
- $Q_k$ is the $k$-th VOP and $Q_G$ the global matrix, the largest over the body models being reported.
- $\mathbf{v}(t)$ is the drive in the unit of the matrices.

The defaults compared with are 10 W/kg local and 3.2 W/kg global, the head values of the normal operating mode of IEC 60601-2-33.

Take two channels with $Q_1 = \bigl(\begin{smallmatrix}2&0.5\\0.5&1\end{smallmatrix}\bigr)$, $Q_2 = \mathrm{diag}(1,5)$, $Q_G = 0.1\,I$, a 1 ms hard pulse of $90^\circ$, which has $B = 1/(4\tau) = 250$ Hz, and $d = 0.01$ per Hz. The default shim is $\mathbf{s} = (1,1)/\sqrt2$, so $\mathbf{s}^{\mathsf H}Q_1\mathbf{s} = 2$, $\mathbf{s}^{\mathsf H}Q_2\mathbf{s} = 3$ and $\mathbf{s}^{\mathsf H}Q_G\mathbf{s} = 0.1$. With $d^2B^2\tau/T_W = 0.625$ W/kg for $T_W = 10$ ms, the local SAR is 1.875 W/kg, from $Q_2$, and the global SAR is 0.0625 W/kg. `check_sar` returns these values. A safety factor $M = 1.5$ gives 2.8125 W/kg, doubling $d$ gives 7.5 W/kg, and $T_W = 20$ ms halves the average to 0.9375 W/kg.

## Reference-pulse ratios

The conversion from RF amplitude to coil drive, $d$, is a calibration that is often unavailable outside the scanner. A pulse the scanner knows, held at the global limit, fixes it: the ratio of the SAR of the sequence to the SAR of a reference played under the same VOPs and drive is independent of the drive scale, because the scale cancels from numerator and denominator.

$$
r_{\mathrm{local}} = \max_W \frac{\mathrm{SAR}_{\mathrm{local}}(W)}{\min_b \mathrm{SAR}^{\mathrm{ref}}_{G_b}}, \qquad
r_{\mathrm{global}} = \max_{W,b}\frac{\mathrm{SAR}_{G_b}(W)}{\mathrm{SAR}^{\mathrm{ref}}_{G_b}}.
$$

Where:

- $\mathrm{SAR}^{\mathrm{ref}}_{G_b}$ is the global SAR of the reference in body model $b$, in its window of largest global SAR (W/kg).
- $\mathrm{SAR}_{G_b}(W)$ is the global SAR of the sequence in window $W$ and body model $b$ (W/kg).
- $r_{\mathrm{local}}$ and $r_{\mathrm{global}}$ are dimensionless.

The smallest reference SAR over the body models sets the largest drive scale, so it sets the local ratio; the global ratio is taken body by body, because a subject's global SAR is that of one body. The package also reports energy ratios, each window's term multiplied by $T_W/T^{\mathrm{ref}}$, with $T^{\mathrm{ref}}$ the duration of the reference's window.

If the scanner holds the reference at the global limit $L_G$ in its shortest repetition time, the sequence at the same drive has local SAR at most $r_{\mathrm{local}}L_G$, and meets both limits when each repetition lasts at least

$$
T_{\min} = T^{\mathrm{ref}}\max\!\left(r^{E}_{\mathrm{global}},\; r^{E}_{\mathrm{local}}\,\frac{L_G}{L_L}\right).
$$

Where:

- $T_{\min}$ is the shortest repetition time (s).
- $r^{E}_{\mathrm{global}}$ and $r^{E}_{\mathrm{local}}$ are the energy ratios.
- $L_G$ and $L_L$ are the global and local limits (W/kg).

This rests on the scanner's prediction for the reference not falling below its true global SAR, and on the VOPs and the safety factor bounding local SAR. The scale of $d$ and of the matrices cancels; relative channel gains and the two safety factors do not.

For the pulse above, with a $180^\circ$ pulse of the same 1 ms and a 10 ms repetition as the reference, $\mathrm{SAR}^{\mathrm{ref}}_G = 0.25$ W/kg. The ratios are $r_{\mathrm{global}} = 0.0625/0.25 = 0.25$ and $r_{\mathrm{local}} = 1.875/0.25 = 7.5$, for any $d$. Then $T_{\min} = 10\,\mathrm{ms}\cdot\max(0.25,\ 7.5\cdot3.2/10) = 24$ ms: the local limit, not the global one, sets the repetition time.

```{figure} ../generated/figures/sar_against_repetition_time.png
Local and global SAR of the 90 degree pulse against the repetition time, at
the drive that puts the 180 degree reference on 3.2 W/kg in 10 ms. Both fall
as the reciprocal of the repetition time; the local SAR crosses its limit at
24 ms, the shortest repetition time of the reference-ratio rule.
```

## Wrapping up

Each check is a pass over the played waveforms of the whole sequence: integrals, spectra, sliding windows. A protocol editor runs them on every change of a parameter, on sequences of $10^4$ to $10^6$ blocks, and the time a check takes is spent mostly reading the block table and expanding its events into waveforms. {doc}`cpp-core` describes how that table is stored so that the reading is fast.

## References

[^irnich]: Irnich W, Schmitt F. Magnetostimulation in MRI. *Magnetic Resonance in Medicine*. 1995;33(5):619–623. [doi:10.1002/mrm.1910330418](https://doi.org/10.1002/mrm.1910330418).

[^hedeen]: Hedeen RA, Edelstein WA. Characterization and prediction of gradient acoustic noise in MR imagers. *Magnetic Resonance in Medicine*. 1997;37(1):7–10. [doi:10.1002/mrm.1910370103](https://doi.org/10.1002/mrm.1910370103).

[^eichfelder]: Eichfelder G, Gebhardt M. Local specific absorption rate control for parallel transmission by virtual observation points. *Magnetic Resonance in Medicine*. 2011;66(5):1468–1476. [doi:10.1002/mrm.22927](https://doi.org/10.1002/mrm.22927).

```{note}
API: {func}`~pypulseqpp.safety.check_max_grad`, {func}`~pypulseqpp.safety.check_max_slew`, {func}`~pypulseqpp.safety.check_grad_continuity`, {func}`~pypulseqpp.apply_system_derates`, {func}`~pypulseqpp.cap_system`, {func}`~pypulseqpp.safety.check_pns`, {class}`~pypulseqpp.safety.ChronaxieModel`, {func}`~pypulseqpp.safety.read_safe_model`, {func}`~pypulseqpp.safety.check_mech_resonance`, {func}`~pypulseqpp.safety.mech_resonance_spectrum`, {func}`~pypulseqpp.safety.check_spl`, {func}`~pypulseqpp.safety.check_sar`, {class}`~pypulseqpp.safety.VopModel`, {func}`~pypulseqpp.traj_to_grad`, {doc}`../api/safety`. Rules and formulas: {doc}`../developer-guide/internals/safety-checks`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/07_hardware_and_safety_checks`.
```
