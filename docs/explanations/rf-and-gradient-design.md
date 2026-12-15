# Slice excitation

```{admonition} TL;DR
:class: tldr

- An RF pulse rotates the magnetisation; under a gradient its spectrum maps to a slice, $\Delta z = \mathrm{BW}/(\bar\gamma G)$.
- The small-tip Fourier relation fails at large flip angles; SLR designs from the exact rotation, adiabatic pulses tolerate $B_1$ variation.
- A rephaser cancels the phase accrued after the pulse centre; gradients for arbitrary k-space paths come from the time-optimal solver.
```

An MR scan starts by tipping the magnetisation of a chosen region away from $B_0$. This page derives how the envelope of an RF pulse and the gradient played under it decide which spins are tipped and by how much: the rotation produced by a hard pulse, slice selection and its rephasing, the Shinnar-Le Roux (SLR), adiabatic and multidimensional pulses, and the time-optimal gradient that traces a prescribed k-space path. A *hard pulse* is a rectangular RF pulse short enough that off-resonance acts as a small perturbation; a *selective* pulse is played under a gradient so that its profile maps to position.

## A 2D gradient echo

The numbers on these pages are those of the RF-spoiled 2D gradient echo of {doc}`lesson 1 of the Course <../generated/gallery/01-course/01_first_gradient_echo>`. One repetition excites a 5 mm slice with a 12° pulse, encodes one line of k-space with a phase-encoding gradient, reads it out under a readout gradient, and waits for the rest of a 20 ms repetition time; 128 repetitions fill a 128 × 128 image of a 220 mm field of view. It is not an ideal scan: it runs on a gradient system limited to 32 mT/m and 130 T/m/s, and its short repetition time leaves magnetisation behind from one repetition to the next.

```pycon
>>> import numpy as np
>>> import pypulseqpp as pp
>>> system = pp.Opts(
...     max_grad=32, grad_unit="mT/m", max_slew=130, slew_unit="T/m/s",
...     rf_dead_time=100e-6, rf_ringdown_time=20e-6, adc_dead_time=10e-6,
... )
>>> print(f"{system.max_grad:.0f} Hz/m, {system.max_slew:.3g} Hz/m/s")
1362432 Hz/m, 5.53e+09 Hz/m/s
```

- Pulseq states a gradient as the frequency offset it adds per metre, so 32 mT/m is $32\times10^{-3}\cdot42.576\times10^{6}=1\,362\,432$ Hz/m.
- The dead and ringdown times are the intervals the RF and ADC hardware need around each event; every design below respects them.

This page designs the excitation: which spins the pulse tips, and by how much.

## Rotation by an RF field

On the rotating frame, magnetisation $\mathbf{M}$ precesses about the effective field, a vector of three components in Hz: the RF field in the transverse plane and the off-resonance along $z$. Relaxation during a pulse of a few milliseconds is neglected, since the duration is small against $T_1$ and, for most tissues, against $T_2$. The Bloch equation is then a rotation:

$$
\frac{d\mathbf{M}}{dt} = 2\pi\,\mathbf{b}_{\mathrm{eff}}(t)\times\mathbf{M},
\qquad
\mathbf{b}_{\mathrm{eff}} = \bigl(\operatorname{Re} b_1,\ \operatorname{Im} b_1,\ b_z\bigr).
$$

Where:

- $\mathbf{M}$ is the magnetisation, in units of the equilibrium magnetisation $M_0$.
- $b_1(t)$ is the complex RF envelope, in Hz; $\operatorname{Re}$ and $\operatorname{Im}$ are its components along $x$ and $y$.
- $b_z$ is the field along $z$, in Hz: the off-resonance $\Delta f$ plus, under a gradient $G$, the term $(\gamma/2\pi)\,G z$ at position $z$.
- $\gamma/2\pi = 42.576$ MHz/T is the proton gyromagnetic ratio over $2\pi$, so $\gamma = 2\pi\times 42.576\times10^{6}$ rad/s/T.
- $t$ is time, in s.

The sense is right-handed about the effective field, so $b_1 = 250$ Hz along $x$ turns $+z$ towards $-y$. A pulse of constant $b_1$ and duration $T$ on resonance rotates $\mathbf{M}$ by the flip angle

$$
\theta = 2\pi \int_0^T |b_1(t)|\,dt ,
$$

Where:

- $\theta$ is the flip angle, in rad.
- $|b_1|$ is the envelope magnitude, in Hz, and $T$ the pulse duration, in s.

so 250 Hz held for 1 ms is a 90° flip ($2\pi\cdot250\cdot10^{-3}=\pi/2$). With off-resonance $\Delta f$ the axis tilts towards $z$ and the angle grows to $\varphi = 2\pi T\sqrt{b_1^2+\Delta f^2}$.

A hard pulse rotates every spin inside the transmit coil by nearly the same angle. It has no spatial selectivity, and a 2D gradient echo needs a 5 mm slice.

## Slice-selective excitation

Under a gradient $G$ along $z$, a spin at position $z$ is off resonance by $\Delta f(z)=(\gamma/2\pi)\,G z$, so a pulse that excites a band of frequencies excites a slab, the slice. For small flip angles the Bloch equation is linear in $b_1$, and with $G$ constant the transverse magnetisation after the pulse is a Fourier transform of the envelope:

$$
M_{xy}(z) \approx i\,2\pi M_0 \int_0^T b_1(t)\,e^{\,i\gamma G z (t - T)}\,dt .
$$

Where:

- $M_0$ is the equilibrium magnetisation.
- $b_1(t)$ is the RF envelope, in Hz, and $T$ the pulse duration, in s.
- $G$ is the selection gradient, in T/m, and $z$ the position along it, in m.
- $\gamma$ is in rad/s/T, so the exponent is the phase, in rad, accrued from time $t$ to the end of the pulse.

A sinc envelope has a rectangular spectrum and therefore a rectangular profile. The *time-bandwidth product* $\mathrm{TBW}=T\cdot\mathrm{BW}$ measures the sharpness of the profile: for a given duration it fixes the bandwidth, and a larger product gives a narrower transition relative to the slab. The slice thickness and the selection gradient follow from the bandwidth:

$$
\Delta z = \frac{\mathrm{BW}}{(\gamma/2\pi)\,G},
\qquad
G = \frac{\mathrm{TBW}}{T\,(\gamma/2\pi)\,\Delta z}.
$$

Where:

- $\Delta z$ is the slice thickness, in m.
- $\mathrm{BW}$ is the pulse bandwidth, in Hz, and $\mathrm{TBW}$ the dimensionless time-bandwidth product.
- $G$ is the selection gradient amplitude, in T/m.

### Rephasing

While $b_1$ acts, spins at different $z$ accrue different phases. For a small flip angle, the transverse magnetisation of a symmetric pulse is dephased as if it had been excited at the pulse centre, so a gradient lobe of opposite sign, whose area cancels the phase accrued from the centre to the end of the selection gradient, rephases the slice:

$$
A_{\mathrm{reph}} = -\bigl(A_{\mathrm{flat}}\,(1-c) + A_{\mathrm{fall}}\bigr).
$$

Where:

- $A_{\mathrm{reph}}$ is the rephaser area, in 1/m.
- $A_{\mathrm{flat}} = (\gamma/2\pi)\,G\,T$ is the area of the flat top, in 1/m.
- $c\in[0,1]$ is the effective centre as a fraction of the pulse duration (`center_pos`), so $c=\tfrac12$ for a symmetric pulse.
- $A_{\mathrm{fall}}$ is the area of the falling ramp of the selection gradient, in 1/m.

### Worked example: a 5 mm slice

```pycon
>>> rf, gz, gz_reph = pp.make_sinc_pulse(
...     flip_angle=np.deg2rad(12), duration=2e-3, slice_thickness=5e-3,
...     apodization=0.5, time_bw_product=4, delay=system.rf_dead_time,
...     system=system, use="excitation", return_gz=True,
... )
>>> print(f"G = {gz.amplitude:.0f} Hz/m, flat area {gz.flat_area:.0f} 1/m, ramps {1e6 * gz.rise_time:.0f} us")
G = 400000 Hz/m, flat area 800 1/m, ramps 80 us
>>> print(f"rephaser {gz_reph.area:.0f} 1/m at {gz_reph.amplitude / 42.576e3:.1f} mT/m")
rephaser -416 1/m at -30.5 mT/m
```

- The selection gradient follows from the bandwidth and the slice thickness, as the equation above states.
- The rephaser cancels half the flat top plus the falling ramp.
- It is played as fast as the limits allow, and its amplitude, 30.5 mT/m, is close to the 32 mT/m limit; {doc}`safety-checks` returns to it.

The sinc pulse has $\mathrm{TBW}=4$ and $T=2$ ms, so $\mathrm{BW}=4/2\ \mathrm{ms}=2000$ Hz. A 5 mm slice needs $G=2000/(42.576\times10^6\cdot0.005)=9.39$ mT/m, which is 400 000 Hz/m. `make_sinc_pulse(..., return_gz=True)` returns exactly this gradient with 80 µs ramps, so the flat top has area $A_{\mathrm{flat}}=400\,000\cdot2\times10^{-3}=800$ 1/m and each ramp $\tfrac12\cdot80\ \mu\mathrm{s}\cdot400\,000=16$ 1/m. The rephaser is $-(400+16)=-416$ 1/m, the area of the returned rephasing lobe. Played in 240 µs of ramps and 80 µs of flat top, it reaches 30.5 mT/m, close to the 32 mT/m limit; {doc}`safety-checks` returns to this lobe.

The relation is small-tip. A 3 ms SLR pulse with the same flat-top area of 800 1/m shows where it fails: at 10 degrees, `sim_bloch` gives a phase slope of 400.3 cycles/m, half the flat-top area; at 90 degrees, the slope is 425.7 cycles/m: the rotation is not linear in $b_1$, the phase of the profile is not linear in time, and a residual of about 0.09 cycle across the 5 mm slice remains after the rephaser (figure, right). The profile magnitude is flat over the 5 mm with the transition bands outside it; with `cancel_alpha_phase=True` the slope of the 90 degree pulse becomes 397.0 cycles/m and the effective centre moves to 1.58 ms.

```{figure} ../generated/figures/slice_profile_and_phase.png
Left: $|M_{xy}|$ of a 90 degree excitation of $\mathrm{TBW}=4$ and 3 ms under 6.26 mT/m, from `sim_bloch`; the lines mark $\pm2.5$ mm. Right: the phase across the central part of the slice before (dashed) and after (solid) the rephasing lobe. The 10 degree pulse is rephased to a flat phase; the 90 degree pulse keeps a residual curvature.
```

The Fourier relation between envelope and profile holds only while the flip angle is small. Beyond it the rotation is not linear in $b_1$, and a design for a 90° or 180° pulse needs a description of the rotation itself.

## Spinors and Cayley-Klein parameters

A rotation of the magnetisation vector is described by a $2\times2$ unitary matrix of unit determinant, a *spinor* (an element of SU(2)). A rotation by $\varphi$ about the unit axis $\mathbf{n}=(n_x,n_y,n_z)$ has the matrix with entries

$$
\alpha = \cos\tfrac{\varphi}{2} - i\,n_z\sin\tfrac{\varphi}{2},
\qquad
\beta = -i\,(n_x + i\,n_y)\sin\tfrac{\varphi}{2},
\qquad |\alpha|^2+|\beta|^2 = 1 ,
$$

Where:

- $\alpha,\beta$ are the Cayley-Klein parameters, dimensionless and complex.
- $\varphi$ is the rotation angle, in rad, and $n_x,n_y,n_z$ are the components of the rotation axis.

For magnetisation starting on $+z$, the result is read from the parameters:

$$
M_{xy} = M_x + iM_y = 2\,\alpha^{*}\beta\,M_0,
\qquad
M_z = M_0\bigl(1-2|\beta|^2\bigr).
$$

Where:

- $M_{xy}$ is the transverse magnetisation, and $M_z$ the longitudinal one, both in the units of $M_0$.
- $\alpha^{*}$ is the complex conjugate of $\alpha$.

A refocusing (spin-echo) pulse acts on transverse magnetisation through $\beta^2$, with a profile of magnitude $|\beta|^2$; an inversion leaves $M_z=1-2|\beta|^2$ from the same expression.

### Worked example: one hard pulse

Take $b_1=250$ Hz for $T=1$ ms and an off-resonance $\Delta f=250$ Hz. The effective field has length $\sqrt{250^2+250^2}=353.55$ Hz, so $\varphi = 2\pi(0.35355)=2.2214$ rad (127.28 degrees), with $\mathbf{n}=(1,0,1)/\sqrt2$. Then $\cos\varphi=-0.6057$, $\sin\varphi=0.7957$, and

$$
\alpha = 0.4440 - 0.6336\,i,\qquad \beta = -0.6336\,i ,
$$

Where:

- $\alpha,\beta$ are the Cayley-Klein parameters of this pulse, dimensionless.

so $M_{xy} = 2\alpha^{*}\beta = 0.8028 - 0.5626\,i$ and $M_z = 1-2(0.4014) = 0.1972$. Rodrigues' rotation formula gives the same vector directly: $M_x=\tfrac12(1-\cos\varphi)=0.8028$, $M_y=-\sin\varphi/\sqrt2=-0.5626$, $M_z=\tfrac12(1+\cos\varphi)=0.1972$. `sim_bloch` on a 250 Hz, 100-step, 1 ms pulse with a constant 250 Hz field returns $(0.80285,\,-0.56264,\,0.19715)$, and on resonance exactly $(0,-1,0)$. The figure shows the agreement for every offset.

```{figure} ../generated/figures/hard_pulse_rotation_against_offset.png
The three components of the magnetisation after one hard pulse of 250 Hz and 1 ms, from the closed-form rotation (lines) and from `sim_bloch` (markers). On resonance the flip is 90 degrees and $M_y=-1$; away from it the axis tilts, the flip is incomplete and $M_z$ does not reach zero.
```

The spinor composes rotations exactly, but it does not say which envelope produces a prescribed profile. That inverse problem is solved by the SLR transform.

## Shinnar-Le Roux transform

The small-tip relation fails at large flip angles. A pulse of $N$ hard-pulse steps of duration $\Delta t$ is a product of $N$ rotations of the kind above. Their product is a spinor whose parameters are polynomials $A(z)$ and $B(z)$ in $z=e^{-i2\pi f\Delta t}$, with $f$ the frequency offset, in Hz; their values on the unit circle are $\alpha$ and $\beta$ at each offset. The SLR transform maps the $N$ complex RF samples one to one onto the $N$ coefficients of $B$, with $A$ the minimum-phase polynomial fixed by

$$
|A(z)|^2 = 1 - |B(z)|^2 .
$$

Where:

- $A(z)$ and $B(z)$ are the polynomials of the Cayley-Klein parameters, dimensionless.
- $z$ is the complex variable on the unit circle that encodes the frequency offset; it is not the position along the gradient.

Pulse design is then filter design. $|B|$ is specified as a finite impulse response filter with a passband (the slice), a stopband, a transition and ripples $\delta_1$ and $\delta_2$, and the inverse transform returns the RF samples whose hard-pulse rotation has that profile at any flip angle. The ripples are converted per pulse type before the filter is designed, because the magnetisation depends on $\beta$ differently for each pulse use. `make_slr_pulse` takes `time_bw_product`, `passband_ripple`, `stopband_ripple`, a `pulse_type` (`st` small-tip, `ex` excitation, `se` spin echo, `inv` inversion, `sat` saturation) and a `filter_type` (`ls` least squares, `pm` Parks-McClellan, `ms` windowed sinc, `min` minimum phase, `max` maximum phase).

### Linear phase and minimum phase

A symmetric filter gives a *linear-phase* pulse, symmetric in time with its energy at the centre, which is where the echo time is measured from. A *minimum-phase* filter has all its roots inside the unit circle and puts the energy at the end of the pulse. The effective centre moves to the end (`center_pos=1.0`), the rephasing lobe shortens and the echo time can be shorter for the same slice; the profile phase is not linear in position. `max` is the time reverse of `min`.

With `root_flip=True` roots of $B$ are flipped between inside and outside the unit circle to lower the peak $|b_1|$ for the same $|B|$, by a search over $2^n$ patterns of $n$ passband roots; the profile phase is then not linear either.

```{figure} ../generated/figures/designed_pulse_and_gradient.png
A linear-phase and a minimum-phase SLR excitation of one time-bandwidth product, the transverse magnetisation `sim_bloch` gives for each across off-resonance, and the gradient magnitude `traj_to_grad` assigns to a spiral against `max_grad`. The two profiles share their magnitude, the minimum-phase envelope has its energy at the end of the pulse, and the spiral ramps at the slew limit and then holds the amplitude limit.
```

An SLR pulse reaches its flip angle only where $b_1$ has its nominal value. At high field the transmit field varies across the head, and the flip angle varies with it.

## Adiabatic pulses

A pulse whose frequency sweeps through resonance at large $b_1$ makes the effective field rotate slowly enough for the magnetisation to follow it, and the rotation then does not depend on $b_1$. The condition at the crossing is

$$
(\gamma B_1)^2 \ge K\,\left|\frac{d\omega}{dt}\right| ,
$$

Where:

- $B_1$ is the RF amplitude at the crossing, in T.
- $\omega$ is the instantaneous angular frequency of the sweep, in rad/s, so $d\omega/dt$ is in rad/s$^2$.
- $K$ is the adiabaticity factor (`adiabaticity`), dimensionless; it has to be well above 1, and below the threshold the rotation depends on $b_1$.

`make_adiabatic_pulse` builds `hypsec` (hyperbolic secant), `wurst`, `goia_wurst` (a gradient modulated with the sweep so every position sees the same adiabaticity) and `bir4`, a rotation by a chosen flip angle independent of $b_1$; `make_half_passages` builds half sweeps. The cost is a minimum peak $b_1$, high RF energy and a long duration.

Adiabatic pulses buy that robustness with energy and duration. Other acquisitions need selectivity in more than one dimension instead: several slices at once, or position and frequency together.

## Multiband, spectral-spatial and 2D-selective pulses

A *multiband* pulse multiplies a single-slice envelope by

$$
m(t)=\sum_b w_b\,e^{2\pi i f_b t},
$$

Where:

- $w_b$ is the complex weight of band $b$, dimensionless.
- $f_b$ is the frequency offset of band $b$, in Hz, which places the slice at $z_b = f_b/((\gamma/2\pi)G)$.
- $t$ is time from the start of the pulse, in s.

One gradient then excites several slices. In-phase bands raise the peak amplitude, and `make_sms_pulse` offers phase schedules (`quadratic`, `wong`, `malik`) that lower it. A *spectral-spatial* pulse (`make_spsp_pulse`) plays spatial subpulses on an alternating gradient under a spectral envelope, both SLR designs, selective in position and in frequency. A *2D-selective* pulse (`make_2d_selective_pulse`) follows a spiral k-space path, and in the small-tip regime its profile is the two-dimensional Fourier transform of the RF weighted by the path.

A 2D-selective pulse needs its gradient to trace a prescribed k-space path, a waveform that trapezoids cannot express.

## Time-optimal gradient from a k-space path

The transverse phase of a spin at $\mathbf{r}$ is $2\pi\,\mathbf{k}\cdot\mathbf{r}$, with

$$
\mathbf{k}(t) = \frac{\gamma}{2\pi}\int_0^t \mathbf{G}(\tau)\,d\tau ,
\qquad
\mathbf{G} = \frac{2\pi}{\gamma}\,\frac{d\mathbf{k}}{dt}.
$$

Where:

- $\mathbf{k}$ is the k-space position, in 1/m.
- $\mathbf{G}$ is the gradient vector, in T/m (the package stores it in Hz/m, which equals $d\mathbf{k}/dt$).
- $\tau$ and $t$ are time, in s.

A readout or a 2D pulse is specified as a path in 1/m, which carries no timing. The hardware bounds the amplitude and the slew rate:

$$
|\mathbf{G}|\le G_{\max},\qquad \left|\frac{d\mathbf{G}}{dt}\right|\le S_{\max}.
$$

Where:

- $G_{\max}$ is the amplitude limit, in T/m, and $S_{\max}$ the slew limit, in T/m/s, applied to the vector magnitude.

The shortest gradient traverses the path at the largest speed both limits allow, slew-limited where the path curves and amplitude-limited elsewhere; this is `traj_to_grad` with `time_optimal=True`. A ramp from rest to $G_{\max}$ takes $G_{\max}/S_{\max}$: at 22 mT/m and 150 T/m/s, $22/150=0.147$ ms, which is the initial ramp of the spiral in the figure. With `time_optimal=False` the samples are taken to lie on the gradient raster and are differentiated with no limit enforced.

With a single transmit channel the pulse has the same shape everywhere, scaled by the coil sensitivity, which no design on that channel can undo.

## Parallel transmission

With $C$ transmit channels of sensitivity $s_c(\mathbf r)$, the small-tip transverse magnetisation of an excitation under a path $\mathbf{k}(t)$ is

$$
M_{xy}(\mathbf r) \approx i\,2\pi M_0 \sum_{c=1}^{C} s_c(\mathbf r)\int_0^T b_c(t)\,e^{\,i2\pi\,\mathbf r\cdot\mathbf{k}(t)}\,dt .
$$

Where:

- $b_c(t)$ is the RF envelope of channel $c$, in Hz.
- $s_c(\mathbf r)$ is the relative transmit sensitivity of channel $c$, dimensionless, with a map of ones as nominal amplitude.
- $\mathbf r$ is the position, in m, and $\mathbf{k}(t)$ the excitation k-space path, in 1/m.

A static *RF shim* applies one complex weight $w_c$ per channel to a common waveform, fitted to give a uniform magnitude $|\sum_c w_c s_c|$ over a mask with free phase. A *spokes* pulse plays one slice-selective sub-pulse per lobe of an alternating gradient, with in-plane blips between lobes, and fits the per-channel weight of each spoke. A *dynamic* pTx pulse carries an arbitrary waveform per channel. The designers compute events from this small-tip model and a simulated profile does not establish how a pulse behaves on a scanner.

## Conventions

- RF amplitudes and frequency offsets are in Hz, phase offsets in rad, flip angles in rad and durations in s. B1 amplitudes given as inputs of the B1-encoding designers are in T; returned events are in Hz.
- Gradient amplitudes are in Hz/m, slew rates in Hz/m/s and k-space in 1/m, along the channel axes. `make_wave_gradients` takes its amplitude in T/m.
- Rotations are right-handed about $(\operatorname{Re}b_1,\operatorname{Im}b_1,b_z)$; magnetisation starts on $+z$ unless given.
- `center_pos` is a fraction of the duration in $[0,1]$; by default it is the magnitude peak of the designed waveform. A minimum-phase pulse is used at `center_pos=1.0`.

## Wrapping up

After the rephaser, the slice of the gradient echo carries transverse magnetisation of uniform phase. All of it contributes to one signal: the excitation selects the slice but carries no information about position within it. {doc}`sequence-analysis` encodes that position with gradients.

```{note}
API: {func}`~pypulseqpp.make_slr_pulse`, {func}`~pypulseqpp.make_recursive_slr_pulses`, {func}`~pypulseqpp.make_sms_pulse`, {func}`~pypulseqpp.make_spsp_pulse`, {func}`~pypulseqpp.make_2d_selective_pulse`, {func}`~pypulseqpp.make_adiabatic_pulse`, {func}`~pypulseqpp.make_half_passages`, {func}`~pypulseqpp.make_bloch_siegert_pulse`, {func}`~pypulseqpp.sim_bloch`, {func}`~pypulseqpp.sim_rf`, {func}`~pypulseqpp.traj_to_grad`, {doc}`../api/rf`. Rules and formulas: {doc}`../developer-guide/internals/rf-and-gradient-design`.
```

```{tip}
Gallery: {doc}`../generated/gallery/02-tours/02_slice_selective_excitation`, {doc}`../generated/gallery/02-tours/09_minimum_phase_excitation`.
```
