# Sampling and view order

```{admonition} TL;DR
:class: tldr

- Undersampling by $R$ folds the image into $R$ replicas; a fully sampled calibration block lets parallel imaging separate them.
- The order in which views are played sets contrast and artefacts without changing the support.
- Quadratic RF phase increments (117°) spoil the transverse magnetisation a short TR leaves behind.
```

The gradient echo acquires one line per repetition, so its duration is the number of lines times the repetition time. This page derives which lines can be left out and what the image loses when they are, how the order in which lines are played sets contrast, why golden-angle increments keep any window of radial spokes uniform, and why the RF phase changes from one repetition to the next. A *view* is one readout line (or spoke) of one encoding step, a *support* is the set of views acquired, and an *order* assigns each view of the support to a repetition, shot and echo.

## K-space grid

{doc}`sequence-analysis` places the samples of a readout in k-space. In a Cartesian acquisition the samples lie on a grid of $n_y \times n_z$ encoding steps: the readout gradient samples one line along $k_x$, and a phase-encoding gradient whose area is proportional to the step number selects the line. One line is one view, indexed by `LIN` for the phase-encoding step and `PAR` for the partition. Adjacent lines are $\Delta k = 1/\mathrm{FOV}$ apart along an encoding axis, with $\mathrm{FOV}$ the field of view (m) along it; for the gradient echo $\Delta k = 4.55$ 1/m. The k-space centre, at index `(n_y // 2, n_z // 2)`, carries the lowest spatial frequencies, which set the image contrast and most of its signal-to-noise ratio; the outer views carry edges and fine detail.

## Support and order

Two decisions define an acquisition. The support is the set of views acquired; the order is the repetition, shot and echo at which each view is played. A different support changes the image that can be reconstructed from the data. A different order with the same support changes the contrast and the artefacts of the same image. The two are independent: Poisson-disc sampling changes the first, T2 Shuffling the second, and either is used without the other. The shipped fast-spin-echo sequence combines them under `ordering='shuffling'`.

None of the routines of the package creates events. Each returns an array, such as views, angles or phases, computed once before the scan loop, and the sequence function applies it: a view scales the phase-encoding gradient and sets `LIN` and `PAR`, an angle rotates the readout gradients, and a phase offsets the RF and ADC events ({doc}`sequence-modules`).

## Undersampling and aliasing

Keeping every $R$-th line of a grid of $N$ lines increases the line spacing to $R\,\Delta k$. The unaliased field of view along that axis shrinks to $\mathrm{FOV}/R$, and signal outside it folds back onto the image. With zero-filled missing lines, the inverse discrete Fourier transform of the masked data is

$$
\hat{x}[p] = \frac{1}{R}\sum_{m=0}^{R-1} x\!\left[\left(p + m\frac{N}{R}\right) \bmod N\right],
$$

Where:

- $x[p]$ is the object sampled on the $N$ pixels of the fully sampled grid.
- $\hat{x}[p]$ is the image reconstructed from the undersampled data.
- $p$ is the pixel index, $0 \le p < N$.
- $m$ indexes the $R$ replicas, each displaced by $N/R$ pixels, that is by $\mathrm{FOV}/R$.
- $R$ is the acceleration factor: the ratio of the number of lines of the fully sampled grid to the number acquired. The factor is dimensionless and $N/R$ is assumed an integer.

The $R$ pixels that superpose are separated by parallel imaging, which weights them with the sensitivities of a receiver array. The reconstruction then needs a calibration block: a small, fully sampled region around the k-space centre, the autocalibration signal (ACS), from which sensitivities or interpolation kernels are estimated.

The lattice of {func}`~pypulseqpp.make_cartesian_axis_sampling` is the set of indices

$$
\mathcal{L} = \{\, i : (i - \lfloor n/2 \rfloor) \bmod R = 0 \,\},
$$

Where:

- $i$ is the zero-based line index, $0 \le i < n$.
- $n$ is the number of lines on the axis.
- $\lfloor n/2 \rfloor$ is the index of the k-space centre.

so the centre line is acquired for every $R$, and lines inside the calibration block are not repeated in the imaging list.

## Worked example: sixteen lines at twofold acceleration

Take $n = 16$ lines, $R = 2$ and 4 calibration lines. The k-space centre is line $\lfloor 16/2 \rfloor = 8$, so the lattice is the even lines. The calibration block is the 4 lines centred on 8, lines 6 to 9, and the imaging list holds the remaining lattice lines:

```python
>>> import pypulseqpp as pp
>>> pp.make_cartesian_axis_sampling(16, 2, 4)
([6, 7, 8, 9], [0, 2, 4, 10, 12, 14])
```

The odd lines 1, 3, 5, 11, 13 and 15 are not acquired; lines 7 and 9 are, through the calibration block. The support has 10 views, an effective acceleration of 16/10 = 1.6 on the whole axis.

*Aliasing.* Let the object have two non-zero pixels, $x[3] = 4$ and $x[13] = 2$. With $R = 2$ the replicas are displaced by $N/R = 8$ pixels, and the two pixels fold onto $\{3, 11\}$ and $\{13, 5\}$. The zero-filled reconstruction without the calibration lines gives $\hat{x}[3] = \hat{x}[11] = 4/2 = 2$ and $\hat{x}[5] = \hat{x}[13] = 2/2 = 1$, which a direct discrete Fourier transform of the masked data reproduces. The pixel at 3 is indistinguishable from the one at 11 except through coil sensitivities.

*Ordering.* Offsets from the centre are $c = i - 8$. The ten views have $c \in \{-8, -6, -4, -2, -1, 0, 1, 2, 4, 6\}$, and are played in two shots of five echoes, so `train_length = 5`. The routines return row numbers into $c$; the views they select are:

| Order | Shot 0, echoes 0 to 4 | Shot 1, echoes 0 to 4 |
| --- | --- | --- |
| linear, `center_echo=2` | -8, -4, -1, 1, 4 | -6, -2, 0, 2, 6 |
| centric | 0, 2, 4, 6, -6 | 1, -1, -2, -4, -8 |
| adaptive radial, `center_echo=2` | 6, 2, 0, 4, -6 | -4, -1, 1, -2, -8 |

In the linear order the ranked views are cut into bands $\{-8,-6\}$, $\{-4,-2\}$, $\{-1,0\}$, $\{1,2\}$, $\{4,6\}$, band $e$ is echo $e$, and its two views are dealt to the two shots in order. The band holding the view nearest the origin is band 2, so $e_c = 2$ already and `center_echo=2` leaves the order unchanged. The centric order ranks the views by distance, $\{0,1\}$, $\{-1,2\}$, $\{-2,4\}$, $\{-4,6\}$, $\{-6,-8\}$, and plays the first band at echo 0. The adaptive radial order uses the same bands but plays band 0 at echo 2 and the next bands at echoes 1, 3, 0 and 4, so that distance grows monotonically away from echo 2 in both directions. In terms of the echo spacing, the centric order has $T_{E,\mathrm{eff}} \approx T_{\mathrm{esp}}$ and the other two, $e_c = 2$, have $T_{E,\mathrm{eff}} \approx 3\,T_{\mathrm{esp}}$.

```{figure} ../generated/figures/sampling_worked_example.png
The ten views of the worked example, as offsets from the k-space centre, at the
echo at which each order plays them, for the two shots. The centre line, at
offset 0, is at echo 2 in the linear and adaptive radial orders and at echo 0
in the centric order; the adaptive radial order has the largest offsets at both
ends of the train.
```

The same routine applied to 128 lines, with twofold acceleration and a calibration block of 24 lines:

```pycon
>>> calibration, lattice = pp.make_cartesian_axis_sampling(128, 2, 24)
>>> print(len(calibration), len(lattice), calibration[0], calibration[-1], lattice[:4])
24 52 52 75 [0, 2, 4, 6]
>>> print(f"{(len(calibration) + len(lattice)) * 20e-3:.2f} s per slice")
1.52 s per slice
```

- The calibration block covers lines 52 to 75 around the centre line 64, and the lattice takes every second line outside it.
- 76 of 128 lines are played, so the slice takes 1.52 s instead of 2.56 s. The calibration block costs the rest of the factor of two.

## Other supports

Three variations change which views are dropped.

- Partial Fourier omits the views before the centre, down to a fraction `partial_fourier` of the grid. For 16 lines with a fraction of 0.75, the indices below $16 - \mathrm{round}(0.75 \cdot 16) = 4$ are removed from the imaging list, which becomes 4, 10, 12, 14, while the calibration block is kept. The conjugate symmetry of k-space of a real-valued object, $s(-\mathbf{k}) = s^*(\mathbf{k})$, makes the omitted half recoverable, within the limit set by phase errors.
- In a ky-kz plane, a CAIPIRINHA lattice displaces the sampled partitions by `caipi_shift` on each acquired line, so aliased replicas are shifted in both directions and overlap less than those of a rectangular lattice, which reduces the noise amplification of the unfolding [^caipi-bg]. On an $8 \times 8$ grid with $R_y = R_z = 2$, a shift of 0 acquires the even partitions on every acquired line, and a shift of 1 acquires the even partitions on lines 0 and 4 and the odd ones on lines 2 and 6.
- A Poisson-disc draw places views at random with a minimum distance that grows with the distance from the centre. The aliasing it produces is incoherent, which suits compressed-sensing reconstructions. Equal seeds give equal masks.

[^caipi-bg]: Breuer FA, Blaimer M, Mueller MF, et al. Controlled aliasing in
    volumetric parallel imaging (2D CAIPIRINHA). *Magn Reson Med*
    2006;55(3):549-556. doi:10.1002/mrm.20787

Every support decides which lines are acquired, not when. In a scan that acquires several lines after one excitation, or one that prepares the magnetisation before a train of lines, the time at which a line is played changes what it records.

## View order and contrast

In a sequence that acquires several views after one preparation, the signal evolves while the views are played. A view played at time $t$ after the preparation is weighted by the state of the magnetisation at $t$:

$$
w_{\mathrm{FSE}}(e) = e^{-(e+1)\,T_{\mathrm{esp}}/T_2},
\qquad
w_{\mathrm{IR}}(t) = 1 - 2\,e^{-t/T_1}.
$$

Where:

- $w_{\mathrm{FSE}}(e)$ is the relative echo amplitude of the zero-based echo $e$ of a fast-spin-echo train, neglecting stimulated echoes and refocusing flip-angle effects.
- $T_{\mathrm{esp}}$ is the echo spacing (s).
- $T_2$ is the transverse relaxation time (s).
- $w_{\mathrm{IR}}(t)$ is the longitudinal magnetisation, in units of the equilibrium magnetisation, a time $t$ (s) after an ideal inversion.
- $T_1$ is the longitudinal relaxation time (s).

Because the k-space centre dominates the contrast, the effective contrast is that of the moment at which the centre views are played, and the order assigns views to those moments. For a train with the views nearest the centre at the zero-based echo $e_c$,

$$
T_{E,\mathrm{eff}} \approx (e_c + 1)\,T_{\mathrm{esp}},
$$

Where:

- $T_{E,\mathrm{eff}}$ is the effective echo time (s).
- $e_c$ is the zero-based index of the echo that acquires the views nearest the centre.

The echo-train routines take `center_echo` as $e_c$ and the views as offsets from the k-space centre.

| Order | Assignment of views to echoes | Effect |
| --- | --- | --- |
| {func}`~pypulseqpp.make_linear_order` | Raster order, cut into `train_length` bands; `center_echo` rotates the bands so that the central band is acquired at that echo. | Centre at a chosen echo; smooth amplitude change across k-space. |
| {func}`~pypulseqpp.make_centric_order` | Ranked by distance from the centre, nearest first. | Centre at the first echoes; contrast set by the start of the train. |
| {func}`~pypulseqpp.make_radial_adaptive_order` | Distance bands that grow in both directions from `center_echo`. | Centre at a chosen echo and no discontinuity of amplitude at the centre. |
| {func}`~pypulseqpp.make_shuffling_order` | Seeded random permutation of the echo positions within each train. | Each view sees a random echo time. |

T2 Shuffling[^tamir-bg] uses the random order deliberately. Views of one k-space neighbourhood are acquired at different echo times, so the decay curve is sampled across k-space at the cost of a data set in which each time point is undersampled. The reconstruction restores each time point from the whole data set with a low-rank temporal model, which the sampling routine does not provide.

[^tamir-bg]: Tamir JI, Uecker M, Chen W, et al. T2 shuffling: sharp, multicontrast,
    volumetric fast spin-echo imaging. *Magn Reson Med* 2017;77:180-195.

The same distinction applies to loops over slices or partitions: {func}`~pypulseqpp.make_loop_order` permutes the positions of one axis as sequential, reverse, interleaved, centre-out, outside-in or random. For six positions, `'interleaved'` visits 0, 2, 4, 1, 3, 5.

Cartesian lines are a fixed grid. A radial acquisition has a choice the grid does not offer: the angle of each spoke.

## Golden-angle radial sampling

A radial readout samples a line through the k-space centre at an angle $\theta_k$ for spoke $k$. Uniform angles $\theta_k = k\pi/n$ cover the half circle once, but an acquisition stopped early, or a retrospective choice of subset, leaves a gap. The golden-angle increments are

$$
\Delta\theta = \frac{\pi}{\phi},
\qquad
\Delta\theta_{\mathrm{full}} = \frac{2\pi}{\phi^{2}},
\qquad
\Delta\theta_N = \frac{\pi}{\phi + N - 1},
$$

Where:

- $\Delta\theta$ is the angular step between consecutive spokes over the half circle (rad), $\pi/\phi = 111.246^\circ$.
- $\phi = (1+\sqrt{5})/2$ is the golden ratio.
- $\Delta\theta_{\mathrm{full}}$ is the step for spokes covering the full circle, as spiral arms do (rad), $137.508^\circ$.
- $\Delta\theta_N$ is the tiny golden-angle step of index $N \ge 1$ (rad); $N = 1$ is the golden angle $\pi/\phi$.

The golden ratio is irrational, so no spoke repeats a direction and any window of consecutive spokes is close to uniformly distributed over the half circle. Tiny golden angles shorten the step, which makes the gradient steps between consecutive spokes smaller. For $N = 7$ the step is $\pi/(\phi + 6) = 23.628^\circ$. The angles accumulate modulo $2\pi$, the direction of a spoke being periodic in $\pi$. The first six golden angles are $0^\circ$, $111.246^\circ$, $222.492^\circ$, $333.738^\circ$, $84.984^\circ$ and $196.231^\circ$.

RAGA draws angles from a finite equidistant set, so they repeat exactly after the set is exhausted. A 3D projection shell, {func}`~pypulseqpp.calc_projection_shell`, plays the same role for spokes in three dimensions.

```{figure} ../generated/figures/sampling_support_order_and_angles.png
A Poisson-disc support with its calibration block, each view coloured by the
echo at which the adaptive radial order plays it with the centre at echo 4 of
16, and the first 21 spokes of the golden and tiny golden angles, coloured by
acquisition order.
```

Whatever the support and the order, every repetition of the gradient echo starts with the magnetisation the previous one left behind.

## RF spoiling

When the repetition time is shorter than $T_2$, as 20 ms is for most tissues, transverse magnetisation remains at the next excitation and forms echoes that contaminate the signal. Gradient spoiling dephases it within a voxel; RF spoiling additionally changes the RF phase from repetition to repetition so that the contributions of earlier repetitions do not add coherently. With the quadratic schedule the phase of the zero-based repetition $n$ is

$$
\varphi_n = \frac{n\,(n - 1)}{2}\,\Delta\varphi \bmod 2\pi,
$$

Where:

- $\varphi_n$ is the RF and ADC phase of repetition $n$ (rad).
- $n$ is the zero-based repetition index.
- $\Delta\varphi$ is the quadratic increment (rad), $117^\circ$ by default.

The linear increment $\varphi_{n+1} - \varphi_n = n\,\Delta\varphi$ grows by $\Delta\varphi$ per repetition, and starts at zero, so the first two phases are equal. For $\Delta\varphi = 117^\circ$ the multipliers $n(n-1)/2$ are 0, 0, 1, 3, 6, so the phases are $0^\circ$, $0^\circ$, $117^\circ$, $351^\circ$ and $702^\circ \bmod 360^\circ = 342^\circ$. The ADC phase follows the RF phase, so the demodulated signal of the spoiled magnetisation has a constant phase, and the signal approaches a steady state close to that of an ideal spoiled gradient echo, the form assumed by the signal equation of spoiled gradient-echo imaging.

Balanced SSFP requires the opposite: the signal is brought to a steady state with a phase cycle, usually $(0, \pi)$, that alternates the RF phase by $\pi$ on each repetition and keeps the spin precession of consecutive repetitions in step. {func}`~pypulseqpp.make_phase_cycling_schedule` returns such a cycle.

For the gradient echo, the schedule is computed once before the loop and each repetition reads its entry:

```pycon
>>> import numpy as np
>>> phases = pp.make_rf_spoiling_schedule(5)
>>> print(np.round(np.rad2deg(phases), 1))
[  0.   0. 117. 351. 342.]
```

- The loop sets `rf.phase_offset` and `adc.phase_offset` to the same entry, so the receiver follows the transmitter.

## Conventions

- Encoded view indices $(y, z)$ are zero-based, $0 \le y < n_y$, as the `LIN` and `PAR` labels count them; the k-space centre is `(n_y // 2, n_z // 2)`.
- The echo-train orderings take centred coordinates, the offsets $(y - n_y // 2,\ z - n_z // 2)$ from the centre, in encoding steps. They measure distance and angle from the centre, which is a property of the grid rather than of the acquired set: with an even matrix, partial Fourier or an asymmetric support the centroid of the views is not the centre, and an ordering that used it would play the wrong view at the target echo.
- The orderings return row numbers into the array passed to them, not coordinates, so the same index selects the encoded view that scales the gradient. Echo indices are zero-based.
- Angles are in radians and phases in radians, reduced to $[0, 2\pi)$.
- Equal seeds give equal masks and orders.

## Wrapping up

The gradient echo is now a loop of 128 repetitions, each of four blocks, in which the phase-encoding amplitude, the RF phase and the ADC phase change from one repetition to the next and every other event repeats. The scanner needs all 512 blocks, in order, with the timing of each event fixed on its hardware clock. {doc}`pulseq-file` describes how a Pulseq file stores them.

```{note}
API: {func}`~pypulseqpp.make_cartesian_axis_sampling`, {func}`~pypulseqpp.make_cartesian_plane_sampling`, {func}`~pypulseqpp.make_linear_order`, {func}`~pypulseqpp.make_centric_order`, {func}`~pypulseqpp.make_radial_order`, {func}`~pypulseqpp.make_radial_adaptive_order`, {func}`~pypulseqpp.make_shuffling_order`, {func}`~pypulseqpp.make_loop_order`, {func}`~pypulseqpp.calc_golden_angles`, {func}`~pypulseqpp.calc_tiny_golden_angles`, {func}`~pypulseqpp.make_rf_spoiling_schedule`, {func}`~pypulseqpp.make_phase_cycling_schedule`, {doc}`../api/sampling`. Rules and formulas: {doc}`../developer-guide/internals/sampling-and-ordering`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/05_radial_sampling`, {doc}`../generated/gallery/01-course/03_spoiling`.
```
