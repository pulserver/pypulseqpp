# Sampling and ordering

```{admonition} TL;DR
:class: tldr

- Which views or directions are acquired, when each is played, and the per-repetition RF values are three separate answers, each a function returning an array.
- None of them creates events or labels; the sequence function turns the arrays into gradients, labels and RF offsets.
```

A sequence has to decide which k-space samples it acquires, in what order,
and with which RF phase on each repetition. These decisions stay out of
the scan loop: a view-selection, ordering or schedule rule that a sequence
needs is a function of the package, called once before the loop, and the loop
reads its result. The shipped sequences are written that way, as in
{doc}`lesson 5 of the Course <../generated/gallery/01-course/05_radial_sampling>`.

## Background

### K-space sampling

The signal of a readout is the Fourier transform of the transverse magnetisation, sampled along a trajectory in k-space. In a Cartesian acquisition the samples lie on a grid of $n_y \times n_z$ encoding steps; the readout gradient samples one line along $k_x$ and a phase-encoding gradient of area proportional to the step number selects the line. One line is one view, indexed by `LIN` for the phase-encoding step and `PAR` for the partition. The k-space centre, at index `(n_y // 2, n_z // 2)`, carries the signal of the lowest spatial frequencies, which sets the image contrast and most of its signal-to-noise ratio; the outer views carry edges and fine detail.

Two decisions define an acquisition, and the package keeps them separate. The support is the set of views acquired. The order is the repetition, shot and echo at which each view is played. A different support changes the image that can be reconstructed from the data; a different order, with the same support, changes the contrast and the artefacts of the same image.

### Undersampling and aliasing

Sampling every $R$-th line on a grid of spacing $\Delta k = 1/\mathrm{FOV}$ increases the spacing to $R\,\Delta k$ and reduces the unaliased field of view along that axis to $\mathrm{FOV}/R$. Signal outside it folds back onto the image, as $R$ replicas shifted by $\mathrm{FOV}/R$. The acceleration factor $R$ is the ratio of the number of lines of the fully sampled grid to the number acquired. Parallel imaging separates the replicas with the sensitivities of a receiver array, so the reconstruction needs a calibration block: a small, fully sampled region around the k-space centre, the autocalibration signal (ACS), from which sensitivities or interpolation kernels are estimated.

{func}`~pypulseqpp.make_cartesian_axis_sampling` returns the two lists. For 16 lines, $R = 2$ and 4 calibration lines it returns lines 6 to 9 as the calibration block and the even lines 0, 2, 4, 10, 12 and 14 as the imaging lattice. The lattice is $\{ i : (i - \lfloor n/2 \rfloor) \bmod R = 0 \}$, so the centre line is acquired for every $R$, and lines inside the calibration block are not repeated in the imaging list.

Three variations change which views are dropped.

- Partial Fourier omits the views before the centre, down to a fraction `partial_fourier` of the grid. The conjugate symmetry of k-space of a real-valued object makes the omitted half recoverable, within the limit set by phase errors.
- In a ky-kz plane, a CAIPIRINHA lattice displaces the sampled partitions by `caipi_shift` on each acquired line, so aliased replicas are shifted in both directions and overlap less than those of a rectangular lattice, which reduces the noise amplification of the unfolding [^caipi-bg]. A shift of 0 gives the rectangular lattice.
- A Poisson-disc draw places views at random with a minimum distance that grows with the distance from the centre. The aliasing it produces is incoherent, which suits compressed-sensing reconstructions. Equal seeds give equal masks.

[^caipi-bg]: Breuer FA, Blaimer M, Mueller MF, et al. Controlled aliasing in
    volumetric parallel imaging (2D CAIPIRINHA). *Magn Reson Med*
    2006;55(3):549-556. doi:10.1002/mrm.20787

### View ordering and contrast

In a sequence that acquires several views after one preparation, the signal evolves while the views are played: after an inversion, as $M_z$ recovers with $T_1$; in a fast-spin-echo train, as the echo amplitude decays with $T_2$. A view played at time $t$ after the preparation is weighted by the state of the magnetisation at $t$. Because the k-space centre dominates the contrast, the effective contrast is that of the moment at which the centre views are played, and the order assigns views to those moments.

In a fast-spin-echo train with echo spacing $T_{\mathrm{esp}}$, the echo at which the views nearest the centre are acquired sets the effective echo time, which is close to $(e_c + 1)\,T_{\mathrm{esp}}$ for the zero-based echo index $e_c$. The echo-train routines take `center_echo` as that index, and the views are passed as offsets from the k-space centre.

| Order | Assignment of views to echoes | Effect |
| --- | --- | --- |
| {func}`~pypulseqpp.make_linear_order` | Raster order, cut into `train_length` bands; `center_echo` rotates the bands so that the central band is acquired at that echo. | Centre at a chosen echo; smooth amplitude change across k-space. |
| {func}`~pypulseqpp.make_centric_order` | Ranked by distance from the centre, nearest first. | Centre at the first echoes; contrast set by the start of the train. |
| {func}`~pypulseqpp.make_radial_adaptive_order` | Distance bands that grow in both directions from `center_echo`. | Centre at a chosen echo and no discontinuity of amplitude at the centre. |
| {func}`~pypulseqpp.make_shuffling_order` | Seeded random permutation of the echo positions within each train. | Each view sees a random echo time. |

The orderings return indices into the array passed, not coordinates, so the same index selects the view that scales the phase-encoding gradient.

T2 Shuffling[^tamir-bg] uses the random order deliberately. Views of one k-space neighbourhood are acquired at different echo times, so the decay curve is sampled across k-space at the cost of a data set in which each time point is undersampled. The reconstruction restores each time point from the whole data set with a low-rank temporal model, which the sampling routine does not provide.

[^tamir-bg]: Tamir JI, Uecker M, Chen W, et al. T2 shuffling: sharp, multicontrast,
    volumetric fast spin-echo imaging. *Magn Reson Med* 2017;77:180-195.

The same distinction applies to loops over slices or partitions: {func}`~pypulseqpp.make_loop_order` permutes the positions of one axis as sequential, reverse, interleaved, centre-out, outside-in or random. For six positions, `'interleaved'` visits 0, 2, 4, 1, 3, 5.

### Angular increments in radial sampling

A radial readout samples a line through the k-space centre at an angle $\theta_k$ for spoke $k$. Uniform angles $\theta_k = k\pi/n$ cover the half circle once, but an acquisition stopped early, or a retrospective choice of subset, leaves a gap. The golden-angle increment $\Delta\theta = \pi/\phi$, with the golden ratio $\phi = (1 + \sqrt{5})/2$, is $111.246^\circ$ and is irrational relative to $\pi$, so no spoke repeats a direction and any window of consecutive spokes is close to uniformly distributed over the half circle. For spokes covering the full circle, as in spiral arms, the increment is $2\pi/\phi^2 = 137.508^\circ$. Tiny golden angles reduce the increment to $\pi/(\phi + N - 1)$ for index $N$, which shortens the angular step between consecutive spokes, so that the gradient steps between them are smaller. RAGA draws angles from a finite equidistant set, so they repeat exactly after the set is exhausted. A 3D projection shell, {func}`~pypulseqpp.calc_projection_shell`, plays the same role for spokes in three dimensions.

### RF spoiling and steady state

When the repetition time is shorter than $T_2$, transverse magnetisation remains at the next excitation and forms echoes that contaminate the signal. Gradient spoiling dephases it within a voxel; RF spoiling additionally changes the RF phase from repetition to repetition so that the contributions of earlier repetitions do not add coherently. With the quadratic schedule the phase of repetition $n$ is

$$
\varphi_n = \frac{n\,(n + 1)}{2}\,\Delta\varphi \bmod 2\pi,
$$

where $\Delta\varphi$ is the increment, $117^\circ$ by default. The first phases for $\Delta\varphi = 117^\circ$ are $0^\circ$, $0^\circ$, $117^\circ$, $351^\circ$, $342^\circ$. The ADC phase follows the RF phase, so the demodulated signal of the spoiled magnetisation has a constant phase, and the signal approaches a steady state close to that of an ideal spoiled gradient echo, the form assumed by the signal equation of spoiled gradient-echo imaging.

Balanced SSFP requires the opposite: the signal is brought to a steady state with a phase cycle, usually $(0, \pi)$, that alternates the RF phase by $\pi$ on each repetition and keeps the spin precession of consecutive repetitions in step. {func}`~pypulseqpp.make_phase_cycling_schedule` returns such a cycle.

### Arrays in the scan loop

None of the routines creates events. Each returns an array, such as views, angles or phases, and the sequence function applies it: a view scales the phase-encoding gradient and sets `LIN` and `PAR`, an angle rotates the readout gradients, and a phase offsets the RF and ADC events ({doc}`sequence-modules`). The conventions behind the arrays are in {doc}`../developer-guide/internals/sampling-and-ordering`.

## Capabilities

:::{container} capabilities

- **Selects the views of a Cartesian axis or ky-kz plane, as a calibration block and an imaging lattice, with partial Fourier and an elliptical crop.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_cartesian_axis_sampling`, {func}`~pypulseqpp.make_cartesian_plane_sampling`. Tests: *the centre view is acquired whatever the undersampling*; *the calibration block and the lattice do not overlap*; *partial Fourier drops the views before the centre and no others* (`test_sampling_cartesian.py`).

  </details>
- **Selects the acquired views of a Cartesian ky-kz plane on a CAIPIRINHA lattice or a variable-density Poisson-disc draw.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_cartesian_plane_sampling`. Tests: *a caipirinha shift climbs one partition per acquired line* (`test_sampling_cartesian.py`); *one seed gives one mask*; *the calibration block is always fully sampled*; *a request is either met or refused for a reason it states* (`test_sampling_poisson.py`).

  </details>
- **Orders selected views into shots and echoes: linear, centric, radial, radial about a target echo, and T2 Shuffling.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_linear_order`, {func}`~pypulseqpp.make_centric_order`, {func}`~pypulseqpp.make_radial_order`, {func}`~pypulseqpp.make_radial_adaptive_order`, {func}`~pypulseqpp.make_shuffling_order`. Tests: *every ordering covers its views once* (`test_sampling_orderings.py`); *an ordering returns indices not coordinates*; *the adaptive order puts the kspace centre not the centroid at the target*; *shuffling is reproducible by seed and keeps clustered membership* (`test_sampling_contracts.py`).

  </details>
- **Permutes the positions of one loop axis: sequential, reverse, interleaved, centre-out, outside-in or random.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_loop_order`. Test: *a sampling routine returns its recorded result* (`test_sampling_regression.py`).

  </details>
- **Gives the within-shot phase-encoding offsets of an EPI shot: linear, segmented blipped-CAIPI or zigzag.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_epi_shot_offsets`. Tests: *epi offsets start at the origin*; *segmented shots interleave to every accelerated line*; *caipi offsets tile the caipirinha lattice* (`test_sampling_contracts.py`).

  </details>
- **Computes per-shot angles for radial, spiral and blade readouts: uniform, golden, tiny golden and rational approximate golden (RAGA), and a 3D projection shell.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.calc_uniform_angles`, {func}`~pypulseqpp.calc_golden_angles`, {func}`~pypulseqpp.calc_tiny_golden_angles`, {func}`~pypulseqpp.calc_raga_angles`, {func}`~pypulseqpp.calc_projection_shell`. Tests: *default golden is the pi periodic radial angle*; *full circle golden is the classic 137 degree angle*; *diametric uniform never repeats a direction* (`test_sampling_angles.py`).

  </details>
- **Computes per-repetition RF phase schedules (quadratic spoiling, repeated cycles) and a refocusing flip-angle schedule.**

  <details><summary>Show code and tests</summary>

  Code: {func}`~pypulseqpp.make_rf_spoiling_schedule`, {func}`~pypulseqpp.make_phase_cycling_schedule`, {func}`~pypulseqpp.make_traps_schedule`. Tests: *every slice is rf spoiled by its own excitation count* (`test_examples.py`); *a sampling routine returns its recorded result* (`test_sampling_regression.py`).

  </details>

:::

## Division of responsibility

- **The sequence function turns the arrays into a sequence.** It scales each phase-encoding gradient
  from a view, rotates a readout by an angle, offsets the RF and ADC phase by a
  schedule value, and writes the `LIN`, `PAR`, `ECO`, `IMA`, `SEG`, `SLC`, `SET`
  and `REP` labels from the view and its place in the loop
  ({doc}`sequence-modules`).
- **The sequence function decides what is played first:** calibration views,
  prescans and the origin of each EPI shot.

## Method

```{figure} ../generated/figures/sampling_support_order_and_angles.png
A Poisson-disc support with its calibration block, each view coloured by the
echo at which the adaptive radial order plays it with the centre at echo 4 of
16, and the first 21 spokes of the golden and tiny golden angles, coloured by
acquisition order.
```

### Support and ordering

The support is the set of views acquired; the order is the repetition, shot and
echo at which each is played. Poisson-disc sampling changes the first and
T2 Shuffling the second, and either can be used without the other. The
shipped fast-spin-echo sequence combines them under `ordering='shuffling'`.

The orderings return row numbers into the array passed to them, not coordinates, so
the same index selects the encoded view that scales the gradient. They measure
distance and angle from the k-space centre, which is a property of the grid
rather than of the acquired set: with an even matrix, partial Fourier or an
asymmetric support the centroid of the views is not the centre, and an ordering
that used it would play the wrong view at the target echo. Views are passed as
offsets from the centre.

### Golden-angle increments

A fixed increment of $\pi/\phi$ keeps any window of consecutive spokes close to
uniformly spread, so a retrospective choice of window still covers the circle.
Tiny golden angles shrink the increment to $\pi/(\phi + N - 1)$ for index
$N$, which reduces the angular step between consecutive spokes.
RAGA draws the angles from a finite equidistant set, so they repeat exactly.

### RF spoiling and phase cycling

Quadratic RF spoiling steps the phase by an increment that itself grows by
117 degrees per repetition, and the schedule applies to the excitation and the
ADC alike. A phase cycle such as $(0, \pi)$ alternates for balanced SSFP.

The definitions, frames and index conventions are in
{doc}`../developer-guide/internals/sampling-and-ordering`.

## Examples

- {doc}`../generated/gallery/01-course/05_radial_sampling`: golden-angle spokes in a radial gradient echo.
- {doc}`../generated/gallery/01-course/03_spoiling`: RF spoiling and the spoiler gradients.
- {doc}`../generated/gallery/01-course/09_sequence_modules`: a sequence function that calls the sampling routines.
- {doc}`../generated/gallery/02-tours/05_segmented_epi`: EPI shot offsets and interleaving.
- {doc}`../sequences`: the shipped sequences that use them.
- {doc}`../api/sampling`: the routines, their inputs and returns.
