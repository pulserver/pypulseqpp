# Safety checks

```{admonition} TL;DR
:class: tldr

- Gradient amplitude and slew rate are checked per axis after block rotation, including any composed prescription rotation.
- Peripheral nerve stimulation, mechanical resonances, sound pressure and SAR are evaluated under distinct models.
- A passing check bounds these quantities; it does not establish that a scan is safe.
```

MR sequences are subject to limits on the gradient and RF waveforms and on
their effects on the scanner and the subject. Timing and gradient limits can
be evaluated directly from the sequence, whereas peripheral nerve stimulation
(PNS), acoustic noise and specific absorption rate (SAR) require models of
the scanner or subject. The checks in `pypulseqpp.safety` evaluate the relevant
quantities for a prescribed sequence before acquisition.

## Hardware and physiological limits

The gradient amplifiers impose limits on gradient amplitude and slew rate.
Gradient-coil resonances restrict the spectral content of the commanded
waveforms. The physiological and regulatory limits concern PNS, sound
pressure and absorption of RF power. The following figure illustrates three
different criteria applied to the same sequence.

```{figure} ../generated/figures/safety_checks_on_one_sequence.png
Three checks on one echo-planar shot, each a played quantity against its
limit: the gradient amplitude against `max_grad`, the nerve response against
its threshold, and a 20 ms window's spectrum against a forbidden band placed
on the train's fundamental.
```

A check returns whether the computed quantity stays within its limit, together with a report of the quantity. It does not establish that a sequence is safe to run on a scanner or on a subject: the models are partial (the chronaxie coefficients, VOPs and acoustic response are inputs, and the vendor's own monitoring, RF coil heating and gradient heating are not modelled), and only the quantities derived below are evaluated.

## Gradient amplitude and slew rate

Gradient amplitude $G$ is limited by the amplifier current, while slew rate
$S = \mathrm{d}G/\mathrm{d}t$ is limited by the voltage available to drive
the gradient coil. Pulseq represents gradient amplitude in Hz/m and slew
rate in Hz/m/s. Conversion to mT/m and T/m/s uses the system's gyromagnetic
ratio (`system.gamma` in Hz/T; 42.576 MHz/T for protons in the examples below).
The limits `max_grad` and `max_slew` apply to individual gradient axes.

For a prescribed positive area $A$ and zero endpoint amplitudes, the
shortest continuous gradient lobe under a slew-rate limit alone is
triangular. Its symmetric ramps attain the peak $G_p=S_{\max}T/2$;
integrating the gradient gives $A=G_p^2/S_{\max}$, hence

$$
G_p = \sqrt{A\,S_{\max}}, \qquad T = 2\sqrt{\frac{A}{S_{\max}}}.
$$

Here $G_p$ is the peak amplitude (Hz/m), $A$ the gradient area (1/m),
$S_{\max}$ the slew-rate limit (Hz/m/s) and $T$ the lobe duration (s).

If the triangular peak exceeds the amplitude limit $G_{\max}$ (Hz/m),
the minimum-duration lobe is a trapezoid. Each ramp lasts
$G_{\max}/S_{\max}$ and the plateau lasts
$A/G_{\max}-G_{\max}/S_{\max}$ (s).

For example, $A=500$ 1/m and $S_{\max}=200$ T/m/s give a continuous
triangular lobe of 48.5 mT/m and 0.485 ms. At $G_{\max}=40$ mT/m, the
continuous trapezoid has 0.2 ms ramps and a 0.094 ms plateau.
With a 10 µs gradient raster, `make_trapezoid` instead returns the
triangular lobe with 0.26 ms ramps and a peak of 45.2 mT/m, and the
amplitude-limited lobe with 0.2 ms ramps, a 0.1 ms plateau and a peak of
39.1 mT/m. Both rasterized events retain the prescribed area.

```{figure} ../generated/figures/lobe_against_slew_and_amplitude_limits.png
The lobe of area 500 1/m at 200 T/m/s under `max_grad` of 100 mT/m and of
40 mT/m, with the continuous triangle as a dotted line. The lower limit adds a
plateau; both designed lobes are slightly longer and lower than the
triangle because their durations are rounded up to the raster.
```

The slew-rate check evaluates the gradient derivative **within each block**.
A separate continuity check compares the final amplitude of each block with
the initial amplitude of the next. On each rotated axis, the criterion is

$$
|\Delta G| \le S_{\max}\,\Delta t_{\mathrm{grad}},
$$

where $\Delta G$ is the boundary amplitude difference (Hz/m) and
$\Delta t_{\mathrm{grad}}$ is the gradient raster time (s). For a limit of
200 T/m/s and a 10 µs raster, this is a 2 mT/m difference. The continuity
check also requires the final gradient amplitude of every axis to be zero.

## Per-axis limits and rotation

A block's rotation transforms its stored channel gradients to logical
coordinates. A prescription rotation then transforms them to the scanner's
physical axes. The amplitude, slew-rate and continuity checks evaluate the
rotations already present in the sequence; a prescription must first be
composed into these rotations using `TransformFOV` for the comparisons to
refer to the physical axes. The PNS, resonance and sound-pressure checks
also accept a separate prescription rotation.

Rotation preserves the Euclidean magnitude of the gradient vector but not
its individual components. A gradient along the logical readout axis at
$G_{\max}$, when rotated by 45 degrees about the slice axis, has physical
components $G_{\max}/\sqrt2$ on the two in-plane axes. Conversely, two
simultaneous in-plane components of $G_{\max}$ have vector magnitude
$\sqrt2\,G_{\max}$; an in-plane prescription that aligns this vector with
one physical axis exceeds its amplitude limit.

The amplitude and slew-rate checks compare the largest per-axis peak with
the corresponding limit. They also report the largest simultaneous vector
magnitude, e.g. $\max_t|\mathbf G(t)|$, without comparing it to a limit.
This magnitude does not in general equal the root-sum-square of the
independently attained axis peaks.

For example, in one gradient echo designed under a 32 mT/m per-axis limit,
the largest amplitude is 30.5 mT/m on the slice axis, during slice
rephasing. The concurrent readout prewinder and phase-encoding gradient
have amplitudes of 9.1 and 9.0 mT/m, respectively. Their simultaneous
vector magnitude is $\sqrt{30.5^2+9.1^2+9.0^2}=33.1$ mT/m. The per-axis
amplitude check passes in the axis-aligned prescription but fails in a
prescription aligned with this vector.

## Peripheral nerve stimulation

A changing gradient field induces an electric field in the body. When it depolarises a peripheral nerve the subject feels stimulation. For a rectangular stimulus of duration $\tau$, the rheobase-chronaxie model gives the slew rate at the threshold of stimulation for unit response scale (Irnich and Schmitt, 1995):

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
R_a(t) = \frac{\alpha_a}{S_{\mathrm{rh},a}}\left|\int_{0}^{t} S_a(t')\,\frac{c}{\left(c+t-t'\right)^2}\,\mathrm{d}t'\right|,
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

For a constant slew rate of magnitude $S$ over $\tau$, integration of the
kernel gives $R=\alpha S\tau/[S_{\mathrm{rh}}(c+\tau)]$, reproducing the
strength-duration relationship. The response is evaluated over the entire
sequence from rest and compared with unity; the reported peak must be below
1 for the PNS check to pass. In the chronaxie model a rotation leaves the
combined response unchanged if all axis coefficients are equal. Otherwise
the response depends on the prescription.

A SAFE gradient-coil model instead combines three exponentially weighted
responses with axis-dependent coefficients, using both the signed slew
rate and its magnitude. Either model requires coefficients for the coil
and must not be interpreted as a universal stimulation threshold.

```{figure} ../generated/figures/strength_duration.png
Slew rate at unity response against ramp duration for a demonstration
chronaxie model and the PyPulseq SAFE example hardware description. Each
curve approaches its rheobase for long ramps and rises by a factor of 2 at
the chronaxie.
```

For a demonstration model with $S_{\mathrm{rh}}=20$ T/m/s, $\alpha=1$ and
$c=0.4$ ms, consider ramps of equal slew rate (30 T/m/s). A duration of
0.4 ms gives $R=0.75$ at the end of the ramp, whereas one of 4 ms gives
$R=1.364$. The latter exceeds unity despite the unchanged slew rate.

```{figure} ../generated/figures/ramp_duration_and_nerve_response.png
Response of a trapezoid with a ramp of 0.4 ms and of 4 ms, both slewing at
30 T/m/s, with a plateau of 2 ms. The response rises on each ramp, peaks at
its end and decays on the plateau; the longer ramp passes the threshold
although the slew rate is equal.
```

## Mechanical resonances

The interaction of the gradient-coil current with the main magnetic field
produces Lorentz forces. Spectral components near a mechanical resonance
can excite vibration in the gradient coil. A forbidden-band table specifies
frequency ranges for one or more gradient axes, with tolerances for the
commanded waveform.

The spectrum is taken over windows of duration $T_W$. Each window of samples $g_n$ on one physical axis is mean-subtracted, tapered by a Hann window $w_n$, zero-padded and transformed to $X_k$. The amplitude of bin $k$ is

$$
A_k = \frac{2\,|X_k|}{\sum_n w_n},
$$

Where:

- $A_k$ is the amplitude of the line in bin $k$ (mT/m, after conversion with $\gamma$).
- $X_k$ is the discrete Fourier transform of $w_n\,(g_n - \bar g)$ (Hz/m).
- $w_n$ is the Hann taper, $\sum_n w_n$ its coherent gain.

A sustained sinusoid of amplitude $A$ at a bin frequency yields a reading
of $A$. The Hann main lobe has a half-width of $2/T_W$ (100 Hz for a
20 ms window); a large component outside a band can therefore contribute
to an in-band estimate. Re-evaluating the spectrum on a longer window helps
distinguish a sustained component outside the band from a short train
inside it.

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

The fundamental lies at $1/(2\Delta t)$, 1 kHz for an echo spacing of 0.5 ms, with an amplitude between $8G/\pi^2$ (triangular, $r = P/2$) and $4G/\pi$ (square, $r\to0$). For $G = 30$ mT/m, $\Delta t = 0.5$ ms and $r = 0.15$ ms the hand values are $b_1 = 38.20\cdot0.9636 = 36.80$ mT/m, $b_3 = 8.90$ mT/m and $b_5 = 2.29$ mT/m. The spectrum of a 20 ms window of this train, read by `mech_resonance_spectrum`, gives 36.79, 8.88 and 2.29 mT/m. A band from 900 to 1100 Hz with a tolerance of 0 (threshold 10 mT/m) is violated by this train, and a band with a tolerance of 40 mT/m is not.

```{figure} ../generated/figures/trapezoid_train_line_spectrum.png
A trapezoidal train of 30 mT/m with 0.5 ms echo spacing and the amplitude
spectrum of a 20 ms Hann window of it. The lines at 1, 3, 5 and 7 kHz
coincide with the closed-form harmonics; the line width is that of the
window's main lobe.
```

The tolerance in an echo-spacing lockout table may instead be defined as a
gradient amplitude. With `tolerance_limits="gradient"`, the check evaluates
both the spectral line and the gradient magnitude in its window.
For spiral and cones trajectories, the gradient vector has a local
rotation frequency
$|\mathbf g\times\dot{\mathbf g}|/(2\pi|\mathbf g|^2)$ (Hz), where
$\mathbf g$ is the gradient vector and $\dot{\mathbf g}$ its slew-rate
vector in the chosen gradient frame. Resonance constraints can also be
included during trajectory design with `traj_to_grad`.

The criterion applies to the commanded waveform. It models neither the transfer function of the coil nor its acoustic output.

## Acoustic noise

The same gradient-coil forces generate sound. The acoustic transfer
function relates each physical-axis gradient waveform to sound pressure
(Hedeen and Edelstein, 1997).
The check selects the repetition with the largest time integral of the
sum of squared gradient amplitudes. It treats this repetition as periodic
to estimate its steady-state sound pressure (rather than evaluating the
pressure of every repetition):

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

The peak and A-weighted RMS levels are compared with the check's defaults
of 140 dB and 99 dB(A), respectively, based on IEC 60601-2-33. For illustration only, a synthetic flat transfer function of 0.5 Pa per
mT/m on one physical axis yields a pressure proportional to its gradient
waveform. A train of trapezoids of 30 mT/m with ramps of 0.3 ms and plateaus of 1.4 ms, one per 2 ms, has $p_{\max} = 15$ Pa, a level of 117.50 dB, and a mean square $G^2(1.4 + 2\cdot0.3/3)/2 = 0.8\,G^2$, so $p_{\mathrm{rms}} = 13.4$ Pa and 116.53 dB. `check_spl` reports 117.52 dB and 116.53 dB, and 105.3 dB(A) once the weighting is applied, above the 99 dB(A) limit.

## Specific absorption rate

Specific absorption rate (SAR) is the RF power absorbed per unit mass
(W/kg). For a transmit array, the local SAR at position $\mathbf r$ is
quadratic in the vector $\mathbf v$ of complex transmit-channel drives:

$$
\mathrm{SAR}(\mathbf{r}) = \mathbf{v}^{\mathsf H} Q(\mathbf{r})\,\mathbf{v},
$$

Where:

- $\mathbf{v}$ is the vector of channel drive amplitudes, $N_c$ complex entries, in the drive unit of the matrices.
- $Q(\mathbf{r})$ is the Hermitian $N_c\times N_c$ sensitivity matrix at position $\mathbf{r}$ (W/kg per unit drive squared), from an electromagnetic simulation of the coil and a body model.
- $\mathbf{v}^{\mathsf H}$ is the conjugate transpose.

SAR is therefore quadratic in the drive: doubling every channel amplitude quadruples it. Virtual observation points (VOPs) $Q_k$ compress the per-point matrices into a small set whose largest value $\max_k \mathbf{v}^{\mathsf H}Q_k\mathbf{v}$ bounds the local SAR over the body model (Eichfelder and Gebhardt, 2011). Global SAR, averaged over the exposed region (here the head), uses one matrix $Q_G$ per body model.

The drive of channel $c$ is $v_c(t)=d_c\,s_c\,b_c(t)$, where $b_c(t)$ is
the RF waveform in Hz, $s_c$ the dimensionless shim weight and $d_c$ the
drive per hertz. An unshimmed single-channel pulse is applied to every
channel with equal weights of magnitude $1/\sqrt{N_c}$ by default; the
RF shim or a supplied default may specify different weights.

SAR is averaged over windows defined by the sequence's repetitions
(with a separate window for blocks outside a complete repetition).
A sequence with no repetition forms one window. No regulatory averaging
interval is applied:

$$
\mathrm{SAR}_{\mathrm{local}}(W) = \frac{M}{T_W}\max_k\int_W \mathbf{v}^{\mathsf H}Q_k\,\mathbf{v}\,\mathrm{d}t, \qquad
\mathrm{SAR}_{\mathrm{global}}(W) = \frac{M_G}{T_W}\int_W \mathbf{v}^{\mathsf H}Q_G\,\mathbf{v}\,\mathrm{d}t.
$$

Where:

- $W$ is the averaging window, one repetition, and $T_W$ its duration (s).
- $M \ge 1$ and $M_G \ge 1$ are the local and global SAR safety factors, respectively, supplied with the VOP model or the check.
- $Q_k$ is the $k$-th VOP and $Q_G$ the global matrix, the largest over the body models being reported.
- $\mathbf{v}(t)$ is the drive in the unit of the matrices.

The check compares each window with the specified limits, with defaults of
10 W/kg local and 3.2 W/kg global (IEC 60601-2-33 normal-mode head values).
Global SAR is evaluated only if global matrices are supplied.

Take two channels with $Q_1 = \bigl(\begin{smallmatrix}2&0.5\\0.5&1\end{smallmatrix}\bigr)$, $Q_2 = \mathrm{diag}(1,5)$, $Q_G = 0.1\,I$, a 1 ms hard pulse of $90^\circ$, which has $B = 1/(4\tau) = 250$ Hz, and $d = 0.01$ per Hz. The default shim is $\mathbf{s} = (1,1)/\sqrt2$, so $\mathbf{s}^{\mathsf H}Q_1\mathbf{s} = 2$, $\mathbf{s}^{\mathsf H}Q_2\mathbf{s} = 3$ and $\mathbf{s}^{\mathsf H}Q_G\mathbf{s} = 0.1$. With $d^2B^2\tau/T_W = 0.625$ in squared drive units for $T_W = 10$ ms, the local SAR is 1.875 W/kg, from $Q_2$, and the global SAR is 0.0625 W/kg. `check_sar` returns these values. A safety factor $M = 1.5$ gives 2.8125 W/kg, doubling $d$ gives 7.5 W/kg, and $T_W = 20$ ms halves the average to 0.9375 W/kg.

## Reference-pulse ratios

The RF-drive calibration may not be known outside the scanner. If the
sequence and a reference pulse are evaluated with identical VOPs and
relative channel gains, a common drive scale cancels in the ratio of their
SAR estimates. A scanner's global SAR estimate for the reference can
therefore be used to scale the sequence's estimated SAR:

$$
r_{\mathrm{local}} = \max_W \frac{\mathrm{SAR}_{\mathrm{local}}(W)}{\min_b \mathrm{SAR}^{\mathrm{ref}}_{G_b}}, \qquad
r_{\mathrm{global}} = \max_{W,b}\frac{\mathrm{SAR}_{G_b}(W)}{\mathrm{SAR}^{\mathrm{ref}}_{G_b}}.
$$

Where:

- $\mathrm{SAR}^{\mathrm{ref}}_{G_b}$ is the global SAR of the reference in body model $b$, in its window of largest global SAR (W/kg).
- $\mathrm{SAR}_{G_b}(W)$ is the global SAR of the sequence in window $W$ and body model $b$ (W/kg).
- $r_{\mathrm{local}}$ and $r_{\mathrm{global}}$ are dimensionless.

The smallest reference SAR over the body models sets the largest drive scale, so it sets the local ratio; the global ratio is taken body by body, because a subject's global SAR is that of one body. The package also reports energy ratios, each window's term multiplied by $T_W/T^{\mathrm{ref}}$, with $T^{\mathrm{ref}}$ the duration of the reference's window.

Under the model, if the scanner's estimate places the reference at the
global limit $L_G$ at its minimum repetition time, the corresponding local
SAR estimate is bounded by $r_{\mathrm{local}}L_G$. For a fixed RF energy
deposition per repetition, the model's minimum repetition time is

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

## References

- Irnich W, Schmitt F. Magnetostimulation in MRI. *Magnetic Resonance in Medicine*. 1995;33(5):619–623. [doi:10.1002/mrm.1910330506](https://doi.org/10.1002/mrm.1910330506).

- Hedeen RA, Edelstein WA. Characterization and prediction of gradient acoustic noise in MR imagers. *Magnetic Resonance in Medicine*. 1997;37(1):7–10. [doi:10.1002/mrm.1910370103](https://doi.org/10.1002/mrm.1910370103).

- Eichfelder G, Gebhardt M. Local specific absorption rate control for parallel transmission by virtual observation points. *Magnetic Resonance in Medicine*. 2011;66(5):1468–1476. [doi:10.1002/mrm.22927](https://doi.org/10.1002/mrm.22927).

```{note}
API: {func}`~pypulseqpp.safety.check_max_grad`, {func}`~pypulseqpp.safety.check_max_slew`, {func}`~pypulseqpp.safety.check_grad_continuity`, {func}`~pypulseqpp.apply_system_derates`, {func}`~pypulseqpp.cap_system`, {func}`~pypulseqpp.safety.check_pns`, {class}`~pypulseqpp.safety.ChronaxieModel`, {func}`~pypulseqpp.safety.read_safe_model`, {func}`~pypulseqpp.safety.check_mech_resonance`, {func}`~pypulseqpp.safety.mech_resonance_spectrum`, {func}`~pypulseqpp.safety.check_spl`, {func}`~pypulseqpp.safety.check_sar`, {class}`~pypulseqpp.safety.VopModel`, {func}`~pypulseqpp.traj_to_grad`, {doc}`../api/safety`. Rules and formulas: {doc}`../developer-guide/internals/safety-checks`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/07_hardware_and_safety_checks`.
```
