# RF and gradient design

```{admonition} TL;DR
:class: tldr

- Designers return RF and gradient events from a prescription and the system limits.
- `sim_bloch` and `sim_rf` simulate the result without relaxation.
- A designed waveform is a computed shape, not a measured profile on a scanner.
```

An excitation has to select a slice with a given time-bandwidth product,
tolerate the B1 field of the coil, and fit inside the RF and gradient
limits. A designer takes the flip angle, duration and limits; the event it
returns is simulated against off-resonance or B1 and placed in a block, as
in the excitation of the {doc}`Tour on slice selection
<../generated/gallery/02-tours/02_slice_selective_excitation>`.

## Background

### Slice-selective excitation

An RF pulse of complex envelope $b_1(t)$ in Hz rotates the magnetisation on
resonance by the flip angle $\theta = 2\pi\int b_1\,dt$; a constant 250 Hz held
for 1 ms is a 90 degree flip. Under a gradient $G$ along $z$ the resonance
frequency offset varies with position, $\Delta f(z) = (\gamma/2\pi)\,G z$, with
$\gamma/2\pi = 42.58$ MHz/T for protons, so a pulse that excites a band of
frequencies excites a slab, the slice. For small flip angles the linearised
Bloch equation gives the transverse magnetisation after the pulse as a Fourier
transform of the envelope:

$$
m_{xy}(z) \approx i\,2\pi M_0 \int_0^T b_1(t)\,e^{\,i\gamma G z (t - T)}\,dt ,
$$

with $M_0$ the equilibrium magnetisation and $T$ the duration. A sinc envelope
gives a rectangular profile. The *time-bandwidth product*
$\mathrm{TBW} = T\,\mathrm{BW}$ fixes the bandwidth for a given duration and
measures the sharpness of the profile: a larger product gives a narrower
transition relative to the slab. The slice thickness and the selection
gradient follow from the bandwidth:

$$
\Delta z = \frac{\mathrm{BW}}{(\gamma/2\pi)\,G}, \qquad
G = \frac{\mathrm{TBW}}{T\,(\gamma/2\pi)\,\Delta z}.
$$

A pulse with $\mathrm{TBW}=4$ and $T=3$ ms has $\mathrm{BW}=1.33$ kHz, so a
5 mm slice needs $G \approx 6.3$ mT/m. `make_slr_pulse` with `return_gz` returns
the pulse, the selection gradient for `slice_thickness` and the *rephasing
lobe*: spins at different $z$ accrue different phases while $b_1$ acts, and a
gradient lobe of opposite sign cancels the phase accrued from the pulse's
effective centre to the end of the selection gradient. Its area is the
flat-top area after the centre plus the area of the falling ramp, so for a
centred pulse it is half the flat-top area plus that ramp.

### Shinnar-Le Roux transform

The small-tip relation fails at large flip angles, where the rotation is not
linear in $b_1$. A pulse of $N$ hard-pulse steps is a product of rotations,
each a $2\times2$ unitary *spinor* (an SU(2) rotation) with *Cayley-Klein
parameters* $\alpha,\beta$, $|\alpha|^2+|\beta|^2=1$. The product is described by
polynomials $A(z)$ and $B(z)$ in $z=e^{-i2\pi f\Delta t}$ ($f$ the frequency
offset, $\Delta t$ the sample spacing), and their values on the unit circle are
$\alpha$ and $\beta$ at each offset. From $+z$, an excitation leaves
$m_{xy}=2\alpha^{*}\beta\,M_0$, an inversion leaves $M_z = M_0(1-2|\beta|^2)$, and a
spin-echo (refocusing) pulse acts on transverse magnetisation through $\beta^2$,
with a profile of magnitude $|\beta|^2$. The Shinnar-Le Roux (SLR) transform
maps the $N$ complex RF samples one-to-one onto the coefficients of $B$, with
$A$ the minimum-phase polynomial fixed by $|A|^2 = 1-|B|^2$.

Pulse design is then filter design: $|B|$ is specified as a finite impulse
response filter with a passband (the slice), a stopband, a transition and
ripples, and the inverse transform returns the RF samples whose hard-pulse
rotation has that profile at any flip angle. `make_slr_pulse` takes `time_bw_product`,
`passband_ripple`, `stopband_ripple`, a `pulse_type` (`st` small-tip, `ex`
excitation, `se` spin echo, `inv` inversion, `sat` saturation) and a
`filter_type` (`ls` least squares, `pm` Parks-McClellan, `ms` windowed sinc,
`min` minimum phase, `max` maximum phase).

A symmetric filter gives a *linear-phase* pulse, symmetric in time with its
energy at the centre, which is where the echo time is measured from. A
*minimum-phase* filter has all its roots inside the unit circle and puts the
energy at the end of the pulse. The effective centre moves to the end
(`center_pos=1.0`), the rephasing lobe shortens and TE can be shorter for the
same slice; the profile phase is not linear in $z$. `max` is the time reverse
of `min`. With `root_flip=True` roots of $B$ are flipped between inside and
outside the unit circle to lower the peak $|b_1|$ for the same $|B|$, by a
search over $2^n$ patterns of $n$ passband roots; the phase is then not linear
either.

### Simulation with the Bloch equation

The Bloch equation describes the precession of the magnetisation about the
effective field $(\mathrm{Re}\,b_1, \mathrm{Im}\,b_1, b_z)$ in Hz, where $b_z$
collects off-resonance and the gradient term $\gamma G z/2\pi$. It holds at any
flip angle and field. `sim_bloch` integrates it without relaxation in
hard-pulse steps, each a rotation by $2\pi\,\Delta t$ times the field's
length, with one field shared by all positions or one per position, so a B1
map or an off-resonance map enters directly. `sim_rf` applies it across a
frequency axis with a rephasing interval after the pulse and returns $M_z$ and
$M_x+iM_y$ against frequency. Relaxation during a pulse of a few
milliseconds is neglected, as small against $T_1$ and, for most tissues,
against $T_2$. The profile is computed, not
measured on a scanner.

### Adiabatic pulses

A pulse whose frequency sweeps through resonance at large $b_1$ makes the
effective field rotate slowly enough that the magnetisation follows it, and the
rotation then does not depend on $b_1$. The condition at the crossing is

$$
(\gamma B_1)^2 \ge K\,\left|\frac{d\omega}{dt}\right| ,
$$

with $\omega$ the angular frequency of the sweep and $K$ the adiabaticity
factor (`adiabaticity`), which has to exceed 1 for the following to be close;
below the threshold the rotation depends on $b_1$. `make_adiabatic_pulse` builds
`hypsec` (hyperbolic secant), `wurst`, `goia_wurst` (a gradient modulated with
the sweep) and `bir4`, a rotation by a chosen flip angle independent of $b_1$;
`make_half_passages` builds half sweeps. The cost is a minimum peak $b_1$, a high RF energy and a long duration.

### Multiband, spectral-spatial and 2D-selective pulses

A *multiband* pulse multiplies a single-slice envelope by
$\sum_b w_b e^{2\pi i f_b t}$, one offset $f_b$ and weight $w_b$ per slice, so
one gradient excites several slices. In-phase bands raise the peak amplitude,
and `make_sms_pulse` offers phase schedules (`quadratic`, `wong`, `malik`) that
lower it. A *spectral-spatial* pulse (`make_spsp_pulse`) plays spatial subpulses on an
alternating gradient under a spectral envelope, both SLR designs, selective in
position and in frequency. A
*2D-selective* pulse (`make_2d_selective_pulse`) follows a spiral k-space path,
and in the small-tip regime its profile is the two-dimensional Fourier transform of
the RF weighted by the path.

### Gradient design from a k-space path

The transverse phase of a spin at $\mathbf{r}$ is $2\pi\,\mathbf{k}\cdot\mathbf{r}$, with

$$
\mathbf{k}(t) = \frac{\gamma}{2\pi}\int_0^t \mathbf{G}(\tau)\,d\tau ,
$$

so a readout or a 2D pulse is specified as a path in 1/m and the gradient is
its derivative, $\mathbf{G} = (2\pi/\gamma)\,d\mathbf{k}/dt$. The hardware
bounds the amplitude, $|\mathbf{G}|\le G_{\max}$, and the slew rate,
$|d\mathbf{G}/dt|\le S_{\max}$. A path carries no timing. The shortest gradient
traverses it at the largest speed both limits allow, slew-limited where the
path curves and amplitude-limited elsewhere; this is `traj_to_grad` with
`time_optimal=True`. At 22 mT/m and 150 T/m/s a ramp from rest to $G_{\max}$
takes $22/150 = 0.15$ ms. With `time_optimal=False` the samples lie on the
gradient raster and are differentiated with no limit enforced. The rules are in
{doc}`../developer-guide/internals/rf-and-gradient-design` and the objects in
{doc}`../api/rf`, {doc}`../api/gradients` and {doc}`../api/trajectories`.

## Capabilities

:::{container} capabilities

- **Designs Shinnar-Le Roux pulses with five filter types and optional root flipping.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_slr_pulse` with `filter_type=` and `root_flip=`. Tests: *every filter design selects the slice it was designed for*; *root flipping never raises the peak*; *the compiled search picks the pattern an exhaustive numpy search does* (`test_slr_design.py`).

  </details>
- **Designs minimum-phase excitation and records its effective centre.**

  <details><summary>Show code and tests</summary>

  Code: `filter_type="min"` and `center_pos=` of {func}`~pypulseqpp.make_slr_pulse`. Tests: *minimum and maximum phase pulses load opposite ends*; *an slr pulse records its centre at its magnitude peak*; *the rephaser refocuses from the centre the pulse records* (`test_slr_design.py`).

  </details>
- **Designs recursive SLR trains, multiband modulation and spectral-spatial and 2D-selective pulses.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_recursive_slr_pulses`, {func}`~pypulseqpp.make_sms_pulse`, {func}`~pypulseqpp.make_spsp_pulse`, {func}`~pypulseqpp.make_2d_selective_pulse`. Tests: *every pulse of a recursive train excites the same magnetisation*; *a phase schedule lowers the peak of the band sum*; *a spsp pulse rides an alternating gradient that ends balanced* (`test_b1_and_recursive_pulses.py`, `test_slr_design.py`, `test_pypulseq_base_factories.py`).

  </details>
- **Designs adiabatic pulses: hyperbolic secant, WURST, BIR-4, GOIA-WURST and half passages.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_adiabatic_pulse`, {func}`~pypulseqpp.make_half_passages`. Tests: *a bir4 pulse tips by its flip angle whatever the b1*; *a goia wurst pulse inverts its slice and leaves the rest*; *the half passages are exact mirrors* (`test_adiabatic.py`, `test_design_preparation.py`).

  </details>
- **Designs B1-encoding pulses, including adiabatic Bloch-Siegert.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_bloch_siegert_pulse`, {func}`~pypulseqpp.make_b1_selective_pulse`, {func}`~pypulseqpp.make_gslider_pulse` and {func}`~pypulseqpp.make_hadamard_pulse` with `selection="b1"`. Tests: *a bloch siegert phase grows with the square of b1*; *a bloch siegert pulse leaves the magnetisation along z* (`test_b1_and_recursive_pulses.py`).

  </details>
- **Stores a dynamic pTx pulse as one RF event holding every channel in turn.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_ptx_pulse`, {func}`~pypulseqpp.split_ptx_pulse`. Tests: *the time base restarts once per channel*; *a pulse lasts one channel however many it drives*; *the layout survives writing and reading*; *upstream reads the same channels* (`test_ptx.py`).

  </details>
- **Sums channels in flip angle, power and bandwidth, each channel on its own time base.**

  <details><summary>Show code and tests</summary>

  Code: {meth}`~pypulseqpp.Sequence.test_report`, {func}`~pypulseqpp.calc_rf_power`, {func}`~pypulseqpp.calc_rf_bandwidth`, {func}`~pypulseqpp.calc_rf_center`. Tests: *the report sums channels played in phase*; *the report cancels channels played in antiphase*; *a pulse is as wide as the sum of its channels*; *a pulse is centred on the peak of the root sum square of its channels* (`test_ptx.py`).

  </details>
- **Designs RF shims, spokes and 2D-selective pTx pulses from B1+ maps.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.calc_rf_shim`, {func}`~pypulseqpp.make_rf_shim`, {func}`~pypulseqpp.make_spokes_pulse`. Tests: *a shim delivers the magnitude asked for*; *spokes flatten a b1 that one spoke cannot*; *a spokes pulse plays what its design predicts*; *two blocks shimmed alike share one row* (`test_ptx_design.py`, `test_rf_shim.py`).

  </details>
- **Simulates a pulse without relaxation, across positions or per-position fields.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.sim_bloch`, {func}`~pypulseqpp.sim_rf`. Tests: *sim bloch is the step by step rotation*; *each position can see its own field*; *sim rf is the quaternion composition simrf performs* (`test_sim_bloch.py`).

  </details>
- **Times a k-space path into the shortest gradient within the amplitude and slew limits.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.traj_to_grad`, {func}`~pypulseqpp.calc_spiral_trajectory`, {func}`~pypulseqpp.calc_rosette_trajectory`, {func}`~pypulseqpp.make_arbitrary_grad`. Tests: *the time optimal gradient obeys both limits everywhere*; *resampling the same path does not change the gradient*; *differentiating reproduces upstream exactly* (`test_pypulseq_base_factories.py`).

  </details>

:::

## Division of responsibility

- **PyPulseq designs the basic events.**
  {func}`~pypulseqpp.make_sinc_pulse`, {func}`~pypulseqpp.make_gauss_pulse`,
  {func}`~pypulseqpp.make_block_pulse`, {func}`~pypulseqpp.make_trapezoid`
  and {func}`~pypulseqpp.make_extended_trapezoid` are upstream's designs,
  re-exported by pypulseqpp and converted to compiled events.
- **PyPulseq designs the adiabatic sweeps `hypsec` and `wurst`.**
  `make_adiabatic_pulse` calls its factory for those two.
- **Its time-optimal solver is not used.** With `time_optimal=False`,
  `traj_to_grad` differentiates the path as upstream does.

## Method

```{figure} ../generated/figures/designed_pulse_and_gradient.png
A linear-phase and a minimum-phase SLR excitation of one time-bandwidth
product, the transverse magnetisation `sim_bloch` gives for each across
off-resonance, and the gradient magnitude `traj_to_grad` assigns to a spiral
against `max_grad`.
```

### Selection gradients and effective centre

A designer returns an RF event, and with `return_gz` the selection gradient
and its rephaser, on the system's rasters. The rephaser refocuses from the
effective centre the event records, which a minimum-phase pulse places at its
end, so `center_pos` sets both the rephaser area and the instant an echo time
is measured from.

### Dynamic pTx layout

The channels of a dynamic pTx pulse lie one after another in a single RF
event, so a file and an interpreter that know nothing of pTx still read one
pulse of one channel's duration. The channel count is read back from the
samples, not stored.

### Time-optimal gradient design

A k-space path carries no timing. `traj_to_grad` resamples it and assigns the
time at which each point is reached, so the vector gradient and slew
magnitudes reach their limits wherever the geometry allows, as in the figure, where the
spiral ramps at the slew limit and then holds `max_grad`.

The full rules, units and the pTx layout are in
{doc}`../developer-guide/internals/rf-and-gradient-design`.

## Examples

- {doc}`../generated/gallery/02-tours/02_slice_selective_excitation`: a
  designed slice profile against the simulated one.
- {doc}`../generated/gallery/02-tours/09_minimum_phase_excitation`: a
  minimum-phase excitation module against the linear-phase one.
- {doc}`../generated/gallery/02-tours/06_spiral`: a spiral readout designed
  at several slew limits and sampling rates.
- {doc}`../api/rf`, {doc}`../api/gradients` and {doc}`../api/trajectories`:
  the designers and their units.
