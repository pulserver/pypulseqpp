# RF and gradient design

```{admonition} TL;DR
:class: tldr

- Slice selectivity follows from the RF bandwidth and selection gradient; a rephasing gradient compensates the phase accrued during excitation.
- The small-tip Fourier approximation is useful at low flip angles. Shinnar–Le Roux (SLR) design accounts for finite rotations, and adiabatic pulses reduce sensitivity to transmit-field variations above an amplitude threshold.
- Arbitrary k-space trajectories can be converted into gradient waveforms subject to amplitude and slew-rate limits.
```

An RF pulse rotates the magnetisation in the rotating frame. Spatially selective excitation combines this rotation with a gradient, which makes the local resonance frequency depend on position. For a prescribed spatial or spectral profile, RF design determines the waveform that produces the required rotation; gradient design determines the field variation in space and time.

## Rotation by an RF field

Neglecting relaxation during the pulse, the motion of the magnetisation is a rotation about the effective field:

$$
\frac{d\mathbf{M}}{dt} = 2\pi\,\mathbf{b}_{\mathrm{eff}}(t)\times\mathbf{M},
\qquad
\mathbf{b}_{\mathrm{eff}} = \bigl(\operatorname{Re} b_1,\ \operatorname{Im} b_1,\ b_z\bigr).
$$

The complex RF envelope $b_1(t)$ and the longitudinal field $b_z(t)$ are expressed in Hz. In the presence of a physical gradient $G$ (T/m), $b_z=\Delta f+\bar\gamma G z$, where $\Delta f$ denotes off-resonance (Hz), $z$ is position (m) and $\bar\gamma=\gamma/(2\pi)=42.576$ MHz/T is the proton gyromagnetic ratio in Hz/T. The time $t$ is in seconds.

For an on-resonance pulse of constant phase, the flip angle is

$$
\theta = 2\pi\int_0^T |b_1(t)|\,dt ,
$$

where $\theta$ is in radians and $T$ is the pulse duration in seconds. A rectangular pulse (hard pulse) of amplitude 250 Hz and duration 1 ms therefore rotates the magnetisation by 90°. In the right-handed rotation convention used by `sim_bloch`, a real positive $b_1$ rotates $+z$ towards $-y$, and a positive $b_z$ rotates $+x$ towards $+y$. A hard pulse does not provide spatial selectivity in the absence of a gradient. Off-resonance tilts its rotation axis and changes the resulting magnetisation.

## Slice selection

A constant gradient along $z$ maps position to resonance frequency, $\Delta f(z)=\bar\gamma Gz$. In the small-tip approximation, $M_z\approx M_0$, the equilibrium magnetisation, and the rotation equation becomes linear in $b_1$. With $M_{xy}=M_x+iM_y$ and initially longitudinal magnetisation,

$$
M_{xy}(z,T)\approx -i\,2\pi M_0 \int_0^T b_1(t)\,e^{\,i\gamma Gz(T-t)}\,dt .
$$

This is a Fourier relation between the RF envelope and the spatial profile. Here $\gamma=2\pi\bar\gamma$ (rad/s/T), $G$ is in T/m and $z$ is in metres. The phase factor accounts for the time between excitation at $t$ and the end of the pulse. An ideal sinc envelope produces a rectangular profile; truncation and apodization modify the passband and transition. For a pulse of bandwidth $\mathrm{BW}$ (Hz) and time-bandwidth product $\mathrm{TBW}=T\,\mathrm{BW}$, the slice thickness $\Delta z$ (m) determines the selection gradient:

$$
\Delta z = \frac{\mathrm{BW}}{\bar\gamma G},
\qquad
G = \frac{\mathrm{TBW}}{T\,\bar\gamma\,\Delta z}.
$$

Increasing the time-bandwidth product at fixed duration narrows the relative transition width but increases the bandwidth and therefore the required gradient at fixed slice thickness.

### Rephasing

Spins excited at different positions acquire different phases during the selection gradient. For a symmetric small-tip pulse the effective excitation occurs at its centre. A gradient lobe of opposite sign compensates the gradient area between that centre and the end of the selection gradient:

$$
A_{\mathrm{reph}} = -\bigl[A_{\mathrm{flat}}(1-c)+A_{\mathrm{fall}}\bigr].
$$

The flat-top area is $A_{\mathrm{flat}}=\bar\gamma GT$, the falling-ramp area is $A_{\mathrm{fall}}$, and $c$ is the effective RF centre as a fraction of the pulse duration (`center_pos`). The areas are in 1/m; $c=1/2$ for a symmetric pulse.

### Example: excitation of a 5 mm slice

Consider a 12° sinc excitation with a duration of 2 ms and $\mathrm{TBW}=4$, prescribed on a system with a gradient limit of 32 mT/m and a slew-rate limit of 130 T/m/s. Its bandwidth is 2000 Hz, giving a selection gradient of 9.39 mT/m (400 000 Hz/m) for a 5 mm slice. The returned event accounts for the system's hardware timing and gradient limits.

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

The flat-top area is $400\,000\times 2\times10^{-3}=800$ 1/m. Each 80 µs ramp contributes 16 1/m, so the rephaser requires $-(400+16)=-416$ 1/m. The rephasing lobe reaches 30.5 mT/m.

At large flip angles the small-tip assumption fails and the phase across the passband need not be linear. The figure compares Bloch simulations of 3 ms SLR excitations with nominal flip angles of 10° and 90°. The small-tip rephaser produces a nearly flat phase for the 10° excitation; the 90° excitation retains residual phase variation and curvature. The phase profile is an additional design criterion for a finite-tip excitation.

```{figure} ../generated/figures/slice_profile_and_phase.png
Left: $|M_{xy}|$ of a 90 degree excitation of $\mathrm{TBW}=4$ and 3 ms under 6.26 mT/m, from `sim_bloch`; the lines mark $\pm2.5$ mm. Right: the phase across the central part of the slice before (dashed) and after (solid) the rephasing lobe. The 10 degree pulse is rephased to a flat phase; the 90 degree pulse keeps a residual curvature.
```

## Finite rotations and SLR design

A three-dimensional rotation can be represented using the Cayley–Klein parameters $\alpha$ and $\beta$ of a spinor. For a rotation of angle $\varphi$ about a unit vector $\mathbf n=(n_x,n_y,n_z)$,

$$
\alpha=\cos\tfrac{\varphi}{2}-i n_z\sin\tfrac{\varphi}{2},
\qquad
\beta=-i(n_x+i n_y)\sin\tfrac{\varphi}{2},
\qquad |\alpha|^2+|\beta|^2=1.
$$

These dimensionless complex parameters specify the action of the rotation. For initially longitudinal magnetisation,

$$
M_{xy}=2\alpha^*\beta M_0,
\qquad
M_z=M_0(1-2|\beta|^2).
$$

For refocusing of initially transverse magnetisation, the refocused component is proportional to $\beta^2$, with magnitude $|\beta|^2$. The same parameters describe excitation, refocusing and inversion.

For example, the 250 Hz hard pulse of duration 1 ms at 250 Hz off-resonance has $\varphi=2\pi T\sqrt{250^2+250^2}=2.2214$ rad and $\mathbf n=(1,0,1)/\sqrt2$. Substitution gives $\alpha=0.4440-0.6336i$, $\beta=-0.6336i$ and $(M_x,M_y,M_z)/M_0=(0.80285,-0.56264,0.19715)$, in agreement with Bloch simulation.

```{figure} ../generated/figures/hard_pulse_rotation_against_offset.png
The three components of the magnetisation after one hard pulse of 250 Hz and 1 ms, from the closed-form rotation (lines) and from `sim_bloch` (markers). On resonance the flip is 90 degrees and $M_y=-1$; away from it the axis tilts, the flip is incomplete and $M_z$ does not reach zero.
```

### Shinnar–Le Roux transform

The Shinnar–Le Roux (SLR) transform represents a discretized RF pulse as a sequence of rotations. Their composition has Cayley–Klein parameters described by polynomials $A(z)$ and $B(z)$, where $z=\exp(-i2\pi f\Delta t)$, $f$ is off-resonance in Hz and $\Delta t$ is the sample interval in seconds. For points on the unit circle,

$$
|A(z)|^2 = 1-|B(z)|^2.
$$

Designing the RF pulse reduces to specifying $B$ as a finite impulse response filter with a passband, transition region and stopband, constructing the corresponding $A$, and applying the inverse transform to recover the RF samples (Pauly et al., 1991). The prescribed ripple in the magnetisation profile is converted to the corresponding ripple in the filter according to the pulse's intended use.

The temporal arrangement of the RF energy affects the pulse's effective centre and the phase of its excitation profile. A linear-phase pulse is symmetric, whereas the minimum-phase design in pypulseqpp concentrates RF energy towards its end, reducing the time from the effective centre to the subsequent readout. A non-linear phase profile cannot in general be completely rephased by a single gradient lobe. Root flipping redistributes the RF energy to reduce peak amplitude while retaining the profile magnitude. A comparison of the envelopes and profiles appears together with an example of a gradient waveform in the figure below.

```{figure} ../generated/figures/designed_pulse_and_gradient.png
A linear-phase and a minimum-phase SLR excitation of one time-bandwidth product, the transverse magnetisation `sim_bloch` gives for each across off-resonance, and the gradient magnitude `traj_to_grad` assigns to a spiral against `max_grad`. The two profiles share their magnitude, the minimum-phase envelope has its energy at the end of the pulse, and the spiral ramps at the slew limit and then holds the amplitude limit.
```

## Adiabatic pulses

In a frequency-swept pulse, the direction of the effective field changes as the frequency approaches and traverses resonance. When the sweep is sufficiently slow compared with precession about that field, the magnetisation approximately follows it. At resonance crossing a design condition is

$$
(\gamma B_1)^2\ge K\left|\frac{d\omega}{dt}\right|,
$$

where the RF amplitude $B_1$ is in T, $\omega$ is instantaneous angular frequency (rad/s) and $K$ is a dimensionless adiabaticity factor. The adiabatic regime requires $K$ to be sufficiently greater than one (Baum, Tycko and Pines, 1985). Above the corresponding RF-amplitude threshold, the rotation is less sensitive to $B_1$ variations than a conventional pulse. This robustness is obtained at the cost of RF amplitude, energy and duration.

Different sweep shapes and combinations of adiabatic passages support inversion, refocusing and rotations by a prescribed angle. Gradient modulation during the sweep provides additional control of adiabaticity in a spatially selective pulse.

## Multidimensional selectivity

A multiband pulse is obtained from a single-band RF envelope by modulation with

$$
m(t)=\sum_b w_b e^{2\pi i f_b t},
$$

where $w_b$ is a complex dimensionless weight and $f_b$ is the frequency offset of band $b$ in Hz. Under a constant selection gradient, these frequency offsets specify slices at $z_b=f_b/(\bar\gamma G)$. The phases of the weights affect the peak amplitude even when the magnitude of the excitation in each band is unchanged.

Spectral-spatial excitation combines spatially selective subpulses with modulation over their sequence to select both a spatial region and a frequency band. Two-dimensional spatial excitation uses gradients along two axes; the corresponding small-tip design is based on the spatial Fourier relationship between RF and the excitation k-space trajectory.

## Time-optimal gradients

A physical gradient waveform $\mathbf G(t)$ (T/m) determines the trajectory in k-space (1/m):

$$
\mathbf k(t)=\bar\gamma\int_0^t\mathbf G(\tau)\,d\tau ,
\qquad
\mathbf G(t)=\frac{1}{\bar\gamma}\frac{d\mathbf k(t)}{dt}.
$$

A geometric path by itself specifies no timing. Time-optimal gradient design determines a traversal that satisfies the vector amplitude and slew-rate limits,

$$
|\mathbf G|\le G_{\max},\qquad
\left|\frac{d\mathbf G}{dt}\right|\le S_{\max},
$$

where $G_{\max}$ is in T/m and $S_{\max}$ in T/m/s. The traversal speed may be limited by amplitude on relatively straight sections and by slew rate during acceleration, deceleration or along curved sections. A ramp from zero to 22 mT/m at 150 T/m/s takes approximately 0.147 ms.

The `traj_to_grad` solver (Luo et al., 2026) determines the waveform from the supplied geometric path by default. When `time_optimal=False`, the input samples are interpreted as already spaced on the gradient raster, and differentiation does not itself enforce the limits. The returned gradient and slew rate use the Pulseq frequency-based units Hz/m and Hz/m/s.

## Parallel transmission

For $C$ transmit channels with relative complex sensitivities $s_c(\mathbf r)$, the small-tip excitation response is

$$
M_{xy}(\mathbf r,T)\approx -i\,2\pi M_0
\sum_{c=1}^C s_c(\mathbf r)\int_0^T b_c(t)
  e^{\,i2\pi\,\mathbf r\cdot\mathbf k_{\mathrm{exc}}(t)}\,dt,
\qquad
\mathbf k_{\mathrm{exc}}(t)=\bar\gamma\int_t^T\mathbf G(\tau)\,d\tau .
$$

Here $\mathbf r$ is position (m), $b_c$ is the complex RF envelope (Hz), $s_c$ is dimensionless and $\mathbf k_{\mathrm{exc}}$ (1/m) is the remaining gradient integral from the time of excitation to the end of the pulse. This definition neglects off-resonance in the spatial excitation model above. Unlike the trajectory of an acquisition, this integral references the end of the excitation.

A static RF shim combines the transmit fields using one complex weight per channel applied to a common waveform. The weights may be fitted to make the magnitude of $\sum_c w_c s_c(\mathbf r)$ uniform over a prescribed mask. In a spokes design, channel weights additionally vary between spatially selective subpulses, providing further spatial control (Grissom et al., 2006). Dynamic parallel transmission permits a distinct waveform on each channel. These designs and their simulations use a model of excitation; a simulated profile does not establish how a pulse behaves on a scanner.

## Package conventions

RF and ADC frequency offsets are in Hz, RF amplitudes in Hz, flip angles and phase offsets in radians and durations in seconds. Some B1-encoding design functions take RF amplitudes in T. Gradients are represented in Hz/m and their areas in 1/m; the amplitude of `make_wave_gradients` is an input in T/m. The effective pulse centre is a fraction of the waveform duration and is determined by the designed waveform unless specified. In this implementation a minimum-phase pulse can be used with `center_pos=1.0` to reference its end. Bloch simulations use the right-handed convention stated above and neglect relaxation during the simulation.

```{note}
API: {doc}`../api/rf`, {doc}`../api/gradients`, {doc}`../api/trajectories` and {doc}`../api/modules`. Detailed design algorithms and conventions: {doc}`../developer-guide/internals/rf-and-gradient-design`.
```

```{tip}
Examples: {doc}`../generated/gallery/02-tours/02_slice_selective_excitation`, {doc}`../generated/gallery/02-tours/09_minimum_phase_excitation`, {doc}`../generated/gallery/02-tours/10_rf_pulses_and_preparations` and {doc}`../generated/gallery/02-tours/13_ptx_and_gradient_tools`.
```

## References

Pauly, J., Le Roux, P., Nishimura, D. and Macovski, A. (1991). Parameter relations for the Shinnar-Le Roux selective excitation pulse design algorithm. *IEEE Transactions on Medical Imaging*, 10(1), 53–65. [DOI](https://doi.org/10.1109/42.75611).

Baum, J., Tycko, R. and Pines, A. (1985). Broadband and adiabatic inversion of a two-level system by phase-modulated pulses. *Physical Review A*, 32(6), 3435–3447. [DOI](https://doi.org/10.1103/PhysRevA.32.3435).

Grissom, W. et al. (2006). Spatial domain method for the design of RF pulses in multicoil parallel excitation. *Magnetic Resonance in Medicine*, 56(3), 620–629. [DOI](https://doi.org/10.1002/mrm.20978).

Luo, R. et al. (2026). Real-time gradient waveform design for arbitrary k-space trajectories. *IEEE Transactions on Biomedical Engineering*, 73(10), 3491–3502. [DOI](https://doi.org/10.1109/TBME.2026.3654117).
