# Safety checks

```{admonition} TL;DR
:class: tldr

- Each check reads the gradients and RF as they are played and compares them with a limit.
- PNS, mechanical resonance, sound pressure and SAR need scanner data no `.seq` file holds.
- A passing check does not establish that a sequence is safe to run on a scanner or on a subject.
```

An oblique slice puts two logical axes on one gradient coil, and an
echo-planar train can drive the coil at one of its mechanical resonances.
`pypulseqpp.safety` evaluates the sequence a function returns against the
scanner's limits and models before the scan, as in
lesson 7 of the {doc}`Course <../examples/course>`.

## Background

### Why a sequence is checked against limits

Limits on a sequence are of two kinds. Hardware limits (gradient amplitude,
slew rate) are properties of the amplifiers and coil. Physiological and
regulatory limits (nerve stimulation, acoustic noise, specific absorption rate)
bound the effect of the fields on the subject. Each is a property of the played
waveforms, so it is computed from the gradients and RF the sequence contains,
as an estimate under a stated model and source.

### Gradient amplitude and slew rate

Amplitude $G$ (Hz/m, or mT/m through $\gamma$) is limited by the amplifier
current; slew rate $S = \mathrm{d}G/\mathrm{d}t$ (Hz/m/s) is
limited by the amplifier voltage available against the coil inductance. The limits `max_grad` and
`max_slew` of the system description apply to each gradient axis separately.
A lobe of area $A$ (1/m) at slew rate $S$ is shortest as a triangle with peak
$\sqrt{AS}$ and duration $2\sqrt{A/S}$; when the peak would exceed `max_grad` it acquires a
flat top. For $A = 500$ 1/m and $S = 200$ T/m/s ($8.5\times10^{9}$ Hz/m/s) the
triangle peaks at about $2.1\times10^{6}$ Hz/m (48 mT/m) in 0.48 ms. At a block boundary the amplitude may change by at most
$\mathtt{max\_slew}\cdot\mathtt{grad\_raster\_time}$, and every axis ends the
sequence at zero.

### Coordinate frames of the limits

The limits are stated on the physical axes of the gradient coils, while a
design is written on logical axes. A rotation moves a gradient vector between
axes without changing its magnitude. A readout along x at
$G = G_{\max}$ rotated by 45 degrees about z puts $G_{\max}/\sqrt{2}$ on x and on y. Conversely, a design
with two logical axes at $G_{\max}$ at the same time has magnitude
$\sqrt{2}\,G_{\max}$ and exceeds the per-axis limit at oblique orientations;
only axis-aligned orientations leave both components within it. The
simultaneous vector magnitude is reported but not compared with a limit. The
checks read the waveforms after each block's own rotation and, where one is
given, the prescription rotation.

### Peripheral nerve stimulation

A changing gradient field induces an electric field in the body. When it
depolarises a peripheral nerve the subject feels stimulation. The
strength-duration relation of the rheobase-chronaxie model gives the slew
rate that stimulates for a rectangular stimulus of duration $\tau$:

$$
S(\tau) = S_{\mathrm{rh}}\left(1 + \frac{c}{\tau}\right),
$$

where the rheobase $S_{\mathrm{rh}}$ is the threshold for a long stimulus and
the chronaxie $c$ is the duration at which the threshold is $2\,S_{\mathrm{rh}}$.
For an illustrative $c = 0.4$ ms, a 0.4 ms ramp stimulates at $2\,S_{\mathrm{rh}}$
and a 4 ms ramp at $1.1\,S_{\mathrm{rh}}$. A short ramp therefore tolerates a
higher slew rate than a long one. A real response depends on the preceding slew history, so each axis's slew waveform
is convolved with the model, the three axis responses combine as
$R=\sqrt{R_x^2+R_y^2+R_z^2}$, and the whole sequence is evaluated from rest.
The result is a fraction of the stimulation threshold. The coefficients come from a stated model or from a SAFE
description of a specific gradient coil.

### Mechanical resonances and forbidden bands

Gradient coils sit in a static field, so a current in them produces Lorentz forces,
and the coil structure has mechanical resonances. A gradient waveform with a
strong spectral line at one of them excites vibration. A scanner states
forbidden bands, frequency ranges on one or all axes in which the gradient
amplitude must stay below a tolerance. Echo-planar readouts are the typical
case: a train alternating at echo spacing $\Delta t$ has its fundamental at
$1/(2\,\Delta t)$, so an echo spacing of 0.5 ms puts the line at 1 kHz. The
check takes the spectrum of tapered windows and compares the amplitude in
mT/m inside each band with its threshold. A strong line just outside a band
leaks into it through the window's main lobe; a longer window separates such leakage from a
short train in the band.

### Acoustic noise

The same forces make the gradient coil radiate sound. The sound pressure is
estimated by filtering the gradient waveform of the loudest repetition, played
without end, by the acoustic transfer function of each axis. The peak level in
dB and the A-weighted RMS level in dB(A) are compared with the limits of IEC 60601-2-33,
`PEAK_LIMIT_DB` and
`AVERAGE_LIMIT_DBA`, the defaults of the check.

### Specific absorption rate

RF power absorbed in tissue heats it. The specific absorption rate, in W/kg, is the
absorbed power per unit mass, and local SAR depends on position. For
a transmit array with channel drive vector $\mathbf{v}$ (complex amplitudes),
the local SAR at a point is the quadratic form $\mathbf{v}^{\mathsf H} Q\,\mathbf{v}$ with a
sensitivity matrix $Q$ that comes from an electromagnetic simulation of the
coil and a body model. Virtual observation points (VOPs) $Q_k$ compress the per-point matrices to a
small set whose largest value bounds the local SAR over the body model.
SAR is quadratic in the drive: doubling every channel amplitude quadruples it.
It is averaged over a window; the package evaluates each repetition as one window
and applies no regulatory averaging interval. Local SAR and global SAR (averaged over the exposed region, here the head) have
separate limits; the defaults are 10 W/kg local and 3.2 W/kg global, the head
values of the normal operating mode of IEC 60601-2-33. Safety factors
that the VOP file carries multiply local and global SAR separately.

### Reference-pulse ratios

The conversion from RF amplitude to coil drive is a calibration that is often
unavailable outside the scanner. The ratio of the SAR of a sequence to the SAR
of a reference pulse the scanner knows, played under the same VOPs and drive,
is independent of it, because the drive scale cancels. If the scanner holds the
reference at the global limit, the ratio gives the repetition time at which the
sequence stays within both limits, under the assumptions stated in
{doc}`../developer-guide/internals/safety-checks`.

### What a passing check establishes

A check returns whether the computed quantity stays within its limit, with a
report of the quantity. It does not establish that a sequence
is safe to run on a scanner or on a subject: the models are partial
(the chronaxie coefficients, VOPs and acoustic response are inputs, and
the vendor's own monitoring, RF coil heating and gradient heating are not
modelled), and only what is listed under *Capabilities* is evaluated.

## Capabilities

:::{container} capabilities

- **Checks gradient amplitude and slew rate per axis, after each block's rotation.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_max_grad`, {func}`~pypulseqpp.safety.check_max_slew`. Tests: *a gradient stronger than the scanner allows is refused*; *a rotated sequence is weighed on the axes it plays* (`test_safety.py`).

  </details>
- **Reports the largest simultaneous vector amplitude, which a rotation can put on one axis.**

  <details><summary>Show code and tests</summary>

  Code: the report's `vector`. Tests: *the vector peak is what a rotation could put on one axis*; *the vector peak is taken where the axes slew at once* (`test_safety.py`).

  </details>
- **Checks every block boundary for a gradient step, and that every axis ends at zero.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_grad_continuity`. Tests: *a gradient that starts where the last did not end is a jump*; *a sequence that leaves a gradient on has not ramped down* (`test_safety.py`).

  </details>
- **Checks against another scanner's limits, derated or capped.**

  <details><summary>Show code and tests</summary>

  Code: `system=`, {func}`~pypulseqpp.apply_system_derates`, {func}`~pypulseqpp.cap_system`. Test: *a sequence can be weighed against another scanner* (`test_safety.py`).

  </details>
- **Estimates PNS with a chronaxie or SAFE nerve model, over the whole sequence.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_pns`, {class}`~pypulseqpp.safety.ChronaxieModel`, {func}`~pypulseqpp.safety.read_safe_model`. Tests: *a rectangular slew follows the strength-duration curve*; *the SAFE response is upstream's*; *a response over threshold is refused* (`test_pns.py`).

  </details>
- **Turns the gradients to the prescription after each block's own rotation.**

  <details><summary>Show code and tests</summary>

  Code: `rotation=` of {func}`~pypulseqpp.safety.check_pns`, {func}`~pypulseqpp.safety.check_mech_resonance` and {func}`~pypulseqpp.safety.check_spl`; {class}`~pypulseqpp.TransformFOV` for the others. Test: *the prescription is turned after the block's own rotation* (`test_pns.py`, `test_mech_resonance.py`).

  </details>
- **Compares the windowed gradient spectrum with the coil's forbidden bands.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_mech_resonance`, {class}`~pypulseqpp.safety.ForbiddenBand`, {func}`~pypulseqpp.safety.read_forbidden_bands`, {func}`~pypulseqpp.safety.mech_resonance_spectrum`. Tests: *a sustained sinusoid reads its own amplitude*; *a band guards only the axis it names*; *the spectrum reads the amplitude the check reports*; *a steady line beside a band is leakage on the longer read*; *a short train in a band stays a violation on the longer read*; *a stated tolerance limits the gradient, not the line*; *a wide band reads the same verdict capped as read whole* (`test_mech_resonance.py`).

  </details>
- **Holds the loudest repetition, played without end, to the peak and average sound-level limits.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_spl`, {func}`~pypulseqpp.safety.read_acoustic_response`. Tests: *the repetition of most gradient energy is evaluated*; *a level above its limit fails the check* (`test_acoustic.py`).

  </details>
- **Estimates local and global SAR per repetition from VOPs, single-channel or pTx.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.check_sar`, {class}`~pypulseqpp.safety.VopModel`, {func}`~pypulseqpp.safety.read_vops`. Tests: *the worst repetition decides*; *SAR goes with the square of the drive*; *the global SAR is the largest over the body models* (`test_sar.py`).

  </details>
- **Applies the VOP file's safety factor to local SAR only.**

  <details><summary>Show code and tests</summary>

  Code: `VopModel.metadata`, `safety_factor=`. Test: *the safety factor multiplies local SAR and its ratio, not global* (`test_sar.py`).

  </details>
- **Applies the VOP file's global safety factor to global SAR only.**

  <details><summary>Show code and tests</summary>

  Code: `VopModel.metadata`, `global_safety_factor=`. Tests: *the global safety factor multiplies global SAR and its ratio, not local*; *scaling the global matrices changes no ratio to the reference* (`test_sar.py`).

  </details>
- **Expresses SAR as a ratio to a reference pulse, which needs no drive calibration.**

  <details><summary>Show code and tests</summary>

  Code: `reference=` of {func}`~pypulseqpp.safety.check_sar`. Tests: *the ratios do not depend on the drive calibration*; *the global ratio is taken body by body* (`test_sar.py`).

  </details>
- **Reads the VOP files mariepy writes, and MARIE's and MATLAB's layouts.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.safety.read_vops`. Tests: *a one-body npz file as mariepy writes it is read*; *a mat file stack is read batch first* (`test_sar.py`).

  </details>
- **Plays the gradients as audio, as MATLAB Pulseq's `sound` does.**

  <details><summary>Show code and tests</summary>

  Code: {meth}`~pypulseqpp.Sequence.sound`. Test: *sound follows MATLAB Pulseq's definition* (`test_sound.py`).

  </details>

:::

## Division of responsibility

- **Its own checks before the scan, and hardware monitoring during it.**
  Pulserver runs the checks on this page on every design, with the limits the
  scanner sends.
- **SAR, RF coil heating and gradient heating, by the vendor's routines.**
  {func}`~pypulseqpp.safety.check_sar` is an estimate under the VOPs and drive
  supplied to it; on a scanner, VOP ratios are the input the vendor's routine needs
  for pTx.
- **Resampling onto its own rasters.** pypulseqpp checks timing on the rasters
  the sequence declares ({doc}`pulseq-file`).

## Method

```{figure} ../generated/figures/safety_checks_on_one_sequence.png
Three checks on one echo-planar shot, each a played quantity against its
limit: the gradient amplitude against `max_grad`, the nerve response against
its threshold, and a 20 ms window's spectrum against a forbidden band placed
on the train's fundamental.
```

### Per-axis limits and rotation

`max_grad` and `max_slew` are per-axis limits. The axes peak at different
times, so the vector peak is below the root-sum-square of the axis peaks; but
a rotation keeps the vector and moves it between axes. A design with two axes
at `max_grad` at once exceeds it at some oblique prescriptions.

### Nerve response and gradient spectra

A short ramp needs a larger slew rate to stimulate, $S(\tau) =
S_{\mathrm{rh}}(1 + c/\tau)$, and the response depends on the slew history, so
the whole sequence is evaluated from rest. A readout train alternating at echo
spacing $\Delta t$ concentrates its gradient spectrum at $1/(2\,\Delta t)$: for
EPI, the echo spacing is what a forbidden band constrains. A spiral or cone
sweeps its rotation frequency instead, so {func}`~pypulseqpp.traj_to_grad`
reads the interleaf's own spectrum and, for a band it fails, lowers the
amplitude where the rotation frequency lies in the band, bending the envelope
below it; an interleaf whose spectrum passes is left as the limits shape it.

### Reference-pulse SAR ratios

The drive per Hz of $B_1$ is a calibration that is rarely available. A pulse the
scanner knows, held at the global limit, fixes it: SAR as a ratio to that
pulse, played under the same VOPs, is independent of the calibration.

The full rules, units and formulas are in
{doc}`../developer-guide/internals/safety-checks`.

## Examples

- {doc}`../generated/gallery/01-course/07_hardware_and_safety_checks`: every
  check on the radial MPRAGE, with its PNS trace and gradient spectrum.
- {doc}`../api/safety`: the functions and their reports.
