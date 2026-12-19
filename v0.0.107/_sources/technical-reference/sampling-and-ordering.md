# Sampling and ordering internals

Definitions, index conventions and algorithms for sampling, view ordering,
orientation schedules and RF schedules. For the conceptual overview, see
{doc}`../explanations/sampling-and-ordering`.

These routines are implemented in the private modules `_masks`, `_ordering`, `_epi`,
`_angles` and `_schedules`, re-exported by name from the package namespace
(`_SAMPLING` in `pypulseqpp/__init__.py`). They return plain Python and NumPy
values and create no events or labels. A sequence function combines them in
its scan loop.

```text
acquisition prescription     matrix, acceleration, ACS, partial Fourier, CAIPI
        │
        ▼
acquired support             encoded view indices (y, z), split into
        │                    calibration and imaging views
        ▼
temporal ordering            loop order, or [shot][echo] indices into the views
        │
        ▼
scan loop                    one iteration per repetition
        │
        ├─▶ gradient scaling      phase and partition encodes from (y, z)
        └─▶ Pulseq labels         LIN, PAR, ECO, SEG, IMA, ...
```

## Kinds of value

The routines distinguish encoded indices, centred coordinates, ordering
indices, relative offsets and orientation or RF schedules.

| Kind | Example | Produced by | Meaning |
| --- | --- | --- | --- |
| A. Encoded view indices | `(y, z)` with `0 ≤ y < n_y` | {func}`~pypulseqpp.make_cartesian_axis_sampling`, {func}`~pypulseqpp.make_cartesian_plane_sampling` | Zero-based line and partition numbers on the encoding grid, as the `LIN` and `PAR` labels count them. The k-space centre is `(n_y // 2, n_z // 2)`. |
| B. Centred coordinates | `(y - n_y // 2, z - n_z // 2)` | the caller | Offsets from the k-space centre in encoding steps. The echo-train orderings measure distance and angle in this frame. |
| C. Ordering indices | `trains[s][e]` | `make_*_order` | Row numbers into the array the caller passed, grouped by shot `s` and echo `e`. Not coordinates. |
| D. EPI relative offsets | `(Δky, Δkz)` per echo | {func}`~pypulseqpp.make_epi_shot_offsets` | Offsets from echo 0 of one shot. The scan loop chooses each shot's origin. |
| E. Orientation schedules | angle per shot, or 3D directions | `calc_*_angles`, {func}`~pypulseqpp.calc_projection_shell` | Rotations applied to a non-Cartesian readout, in radians. |
| F. RF schedules | phase or flip angle per repetition | `make_*_schedule` | Values applied to the RF (and ADC) events of each repetition. |

Centred coordinates are the input of the geometric echo-train orderings
because distance and angle are defined relative to the centre of the encoding
grid, not the centroid of the acquired views. With an even matrix, partial Fourier or an asymmetric
undersampled support, the centroid of the acquired views is not the centre,
and an ordering that measured distance from it would acquire the wrong view
at the target echo. The conversion is explicit:

```python
calibration, imaging = pp.make_cartesian_plane_sampling(
    (n_y, n_z), (2, 2), (24, 24), partial_fourier=(0.75, 1.0)
)
views = np.array(calibration + imaging)       # A: encoded indices
centred = views - (n_y // 2, n_z // 2)        # B: centred coordinates
trains = pp.make_radial_adaptive_order(       # C: [shot][echo] indices
    centred, etl, center_echo=te_echo
)
view_of = [[tuple(views[i]) for i in train] for train in trains]
```

The same indices `i` select the encoded view `views[i]`, from which the scan
loop scales the phase-encoding gradient and writes the `LIN` and `PAR` labels.

## Support

The sampling routines return acquired view indices without assigning their
acquisition order, shot or echo index. Calibration and
imaging views are returned as two disjoint lists whose union is the acquired
support; neither is an acquisition order.

### One axis

With $R$ = `acceleration`, the lattice of
{func}`~pypulseqpp.make_cartesian_axis_sampling` is

$$
\{\, i : (i - \lfloor n/2 \rfloor) \bmod R = 0 \,\},
$$

so the centre view is acquired for every $R$. Partial Fourier removes the
indices below $n - \mathrm{round}(\text{partial\_fourier}\cdot n)$, keeping the
centre and the far edge; `partial_fourier` lies in $(0.5, 1]$. The
calibration region is the `n_acs` contiguous views centred on `n // 2`, fully
sampled and clipped by partial Fourier; it is empty when `acceleration` is 1
or `n_acs` is 0. This axis can represent the phase-encoding lines of a 2D acquisition or the
partition encodes of a stack-of-stars or stack-of-spirals acquisition.

### A ky-kz plane

{func}`~pypulseqpp.make_cartesian_plane_sampling` takes `sampling='lattice'` or
`'poisson'`. For the CAIPIRINHA lattice [^caipi], with $R_y, R_z$ = `acceleration` and
$\Delta$ = `caipi_shift`, line $y$ is acquired when
$(y - n_y // 2) \bmod R_y = 0$; on the $j$-th acquired line from the centre
line, $j = (y - n_y // 2) // R_y$, partition $z$ is acquired when
$(z - n_z // 2 - \Delta j) \bmod R_z = 0$. The centre view is always
acquired and $\Delta = 0$ gives a rectangular lattice.

For `'poisson'` the support is a Poisson-disc draw (below)
at nominal acceleration $R_y R_z$, and `caipi_shift` is ignored. A rectangular
calibration region is seeded into the draw as a fully sampled block; an
elliptical one (`elliptical_acs=True`) is not, so the corners of its bounding
rectangle follow the draw and only the ellipse is acquired in full.

For either scheme, partial Fourier and the `elliptical` crop apply to the
views outside the calibration region, and the calibration region is acquired in
full within partial Fourier. `elliptical=False` removes no view for lying
outside the inscribed ellipse.

### Poisson-disc draw

The `'poisson'` support places views by Bridson's dart throwing, adapted from
`sigpy.mri.samp.poisson`. The minimum distance between acquired views grows
with the distance $r$ from the centre as $1 + s r$, and the slope $s$ is found
by bisection so that the realised acceleration matches the nominal one. The
calibration block, rows `n_y // 2 - c_y // 2` to `n_y // 2 + (c_y + 1) // 2 - 1`
and likewise for columns, is seeded into the draw, so no other view is placed
within the minimum distance of it. With `elliptical=True`, views whose
normalised distance outside the calibration block is at least 1 are removed:
with no calibration block, the views outside the ellipse inscribed in the grid.
For identical inputs and seeds, the acquired support is reproducible. If the
requested acceleration cannot be achieved on the grid, the routine raises
`ValueError`.

[^caipi]: Breuer FA, Blaimer M, Mueller MF, et al. Controlled aliasing in
    volumetric parallel imaging (2D CAIPIRINHA). *Magn Reson Med*
    2006;55(3):549-556. doi:10.1002/mrm.20787

## Ordering

{func}`~pypulseqpp.make_loop_order` returns a permutation `p` of
`range(n)`; the loop visits position `p[0]` first. The indices can refer to slices, selected phase-encoding lines or other items.
Apply the permutation to the list using `[items[i] for i in p]`. `'interleaved'` visits the even
positions and then the odd ones, `'center_out'` starts at the middle position
and alternates outward with the lower position first on a tie, `'outside_in'`
is its reverse, and `'random'` is seeded.

The echo-train orderings take centred coordinates, an `(N, 2)` array of
`(ky, kz)` or an `(N,)` array of `ky`, in the units supplied; a boolean mask or the number of views alone is not accepted. `train_length` is at least 1 and the number of shots
is `ceil(N / train_length)`. They return `trains`, with `trains[s][e]` the row
index of the view acquired at echo `e` of shot `s`; every row appears exactly
once and an empty input gives `[]`. `pad=True` pads every train to
`train_length` with `None` for an echo that acquires no view, so that position
in a train is the echo index. The `center_echo` must be a valid echo index; values outside the train are
rejected rather than wrapped. They do not change the support.

| Routine | Rule |
| --- | --- |
| {func}`~pypulseqpp.make_linear_order` | Sort views in raster order, by `kz` then `ky`. Partition them into `train_length` bands of `ceil(N / train_length)` views. Assign band `e` to echo `e`, distributing its views across shots in `ky` order. `center_echo` rotates the band order so that the band holding the view nearest the origin is acquired at that echo. |
| {func}`~pypulseqpp.make_centric_order` | Sort by distance from the origin, breaking ties by polar angle; partition into bands as above and distribute each band across shots by polar angle. The first echo of each shot is then near the centre. `center_echo` rotates the band order and moves the effective echo time without changing train membership. |
| {func}`~pypulseqpp.make_radial_order` | Sort by polar angle and cut into angular wedges of `train_length` views, one per shot; within a wedge, by increasing distance, so every shot acquires its view nearest the centre at echo 0. This is the view ordering of 3D fast spin echo, not a radial trajectory. |
| {func}`~pypulseqpp.make_radial_adaptive_order` | Partition views by distance as in the centric order. Assign the innermost band to `center_echo` and successive bands to echoes increasingly distant from the target echo, alternating before and after. Distance thus increases monotonically in both directions away from the target echo, with no discontinuity at the centre. Distribute views within each band across shots by polar angle. |
| {func}`~pypulseqpp.make_shuffling_order` | With `cluster=True`, trains are contiguous views in raster order and the echo positions within each train are randomly permuted; with `False`, train membership is a random partition too. Seeded: equal seeds give equal orders. |

The linear, radial and adaptive radial orders follow schemes A to C of
Buonincontri et al. (ISMRM abstract 566-05-007, Fig. 2); the shuffled echo
trains follow Tamir et al.[^tamir]

[^tamir]: Tamir JI, Uecker M, Chen W, et al. T2 shuffling: sharp, multicontrast,
    volumetric fast spin-echo imaging. *Magn Reson Med* 2017;77:180-195. doi:10.1002/mrm.26102

Poisson-disc sampling defines the acquired views; T2 Shuffling defines their
assignment to echoes and shots. The built-in fast spin-echo and MPRAGE
sequences use lattice sampling with radial view ordering. Custom sequences
can combine Poisson-disc sampling with `make_shuffling_order`.

The sequence function determines calibration acquisition order, any
reordering of the support and the labels assigned to each repetition: `LIN` and `PAR` from the encoded view, `ECO` from the echo
index, `IMA` from membership of the calibration list, and `SEG`, `SLC`, `SET`
or `REP` from its position in the loop. {meth}`~pypulseqpp.Sequence.evaluate_labels`
recovers the ADC order from the sequence, so a sampling figure can show the
implemented order.

## EPI shot offsets

{func}`~pypulseqpp.make_epi_shot_offsets` returns an `(etl, 2)` integer array
of `(Δky, Δkz)`, in encoded lines and partitions, relative to echo 0 of the
same shot; row 0 is `(0, 0)`. For a shot whose first echo acquires `(y0, z0)`,
echo `e` acquires `(y0, z0) + offsets[e]`. The acquisition loop specifies `(y0, z0)`. The offset function neither
selects the sampling support nor creates labels.

With $R_y$ = `acceleration` and $S$ = `segments`, `'linear'` and `'caipi'` have
$\Delta k_{y,e} = e S R_y$. $S$ shots with origins $y_0, y_0 + R_y, \dots,
y_0 + (S - 1) R_y$ interleave to acquire every $R_y$-th line. `'caipi'` adds
the partition offset of the CAIPIRINHA lattice with $R_z$ =
`partition_acceleration` and shift `caipi_shift`, reduced modulo $R_z$, following {func}`~pypulseqpp.make_cartesian_plane_sampling` so that the offsets
cover the same lattice. `'zigzag'` alternates an outward and a return pass across `extent`
lines, the return pass displaced by half a blip, which acquires the same lines
at several echo times; `extent` is required for it and rejected by the others,
and $\Delta k_z = 0$ for `'linear'` and `'zigzag'`. Segmented blipped-CAIPI
follows Stirnberg and Stöcker[^stirnberg] and the zigzag traversal follows Dong et al.[^dong]

[^stirnberg]: Stirnberg R, Stöcker T. Segmented k-space blipped-controlled
    aliasing in parallel imaging for high spatiotemporal resolution EPI.
    *Magn Reson Med* 2021;85(3):1540-1551. doi:10.1002/mrm.28486

[^dong]: Dong Z, Wald LL, Polimeni JR, Wang F. Single-shot echo planar
    time-resolved imaging for multi-echo functional MRI and distortion-free
    diffusion imaging. *Magn Reson Med* 2025;93(3):993-1013.
    doi:10.1002/mrm.30327

## Orientation schedules

The angle routines return one in-plane rotation angle per shot (spoke,
interleaf or blade), in radians, accumulated modulo $2\pi$ for the golden
family; the scan loop applies each as a rotation of the readout trajectory.

| Routine | Angles |
| --- | --- |
| {func}`~pypulseqpp.calc_uniform_angles` | $k\,\mathrm{span}/n$ over $[0, \mathrm{span})$; `span` $= \pi$ for diametric spokes, $2\pi$ (default) for full-turn arms. |
| {func}`~pypulseqpp.calc_golden_angles` | Increment $\pi/\phi$ (default, $\pi$-periodic radial or blade angle) or, with `full_circle=True`, $2\pi/\phi^2$ (the 137.5° spiral angle) [^golden]. |
| {func}`~pypulseqpp.calc_tiny_golden_angles` | Increment $\pi/(\phi + N - 1)$ for index $N \ge 1$; $N = 1$ is the radial golden angle [^tiny]. |
| {func}`~pypulseqpp.calc_raga_angles` | A finite equidistant support of `fib(approximation_order, tiny_index)` angles, visited in a golden-angle-like order and repeating when `n` exceeds the support [^raga]. |
| {func}`~pypulseqpp.calc_projection_shell` | See below. |

$\phi$ is the golden ratio; its irrationality keeps any window of consecutive
golden-angle spokes near-uniformly distributed.

[^golden]: Winkelmann S, Schaeffter T, Koehler T, Eggers H, Doessel O. An
    optimal radial profile order based on the golden ratio for time-resolved
    MRI. *IEEE Trans Med Imaging* 2007. doi:10.1109/TMI.2006.885337

[^tiny]: Wundrak S, Paul J, Ulrici J, et al. Golden ratio sparse MRI using tiny
    golden angles. *Magn Reson Med*. doi:10.1002/mrm.25831

[^raga]: Scholand N, Schaten P, Graf C, et al. Rational approximation of golden
    angles: accelerated reconstructions for radial MRI. *Magn Reson Med*
    2025;93(1):51–66.
    doi:10.1002/mrm.30247

{func}`~pypulseqpp.calc_projection_shell` returns the unit directions of a
pole-to-pole base shell, shape `(n_views, 3)` with `n_views` at least 3, and
`n_shots` rotation matrices about $z$, shape `(n_shots, 3, 3)`, one for rotating the base shell to the orientation of each shot. The poles are shared by the rotated
shells and each non-polar ring has one spoke per shot. `'spiral'` places
neighbours at equal angular separation on equal-area rings, winding pole to
pole, so the base shell is approximately uniform and consecutive directions have
equal angular separation. The polar gap nearest the pole determines this
separation; the spherical cosine relation then determines each increment in
azimuth. A single shell contains only one direction per ring; the rotated
shots supply the remaining directions. `'quiet'` keeps the spiral's rings and the sphere the shots
sample, and reduces each azimuth increment modulo the shot turn `2*pi/n_shots`
to the nearest equivalent increment. This permutes the directions among
shots without changing their union. The resulting base shell is close to a
meridian, and consecutive directions are separated by approximately one ring
gap except at the poles. `'meridian'` is a half great circle in the
x-z plane at equal polar steps, simpler and oversampling the poles. Every
generated shell is symmetric about the equator, so a half turn about a
horizontal axis maps it onto itself in reverse order; `ZteReadout` publishes
that turn as `reversal`: applying this rotation to alternate quiet shells allows the next shell to
start at the pole where the previous shell ended.
`calc_projection_shell` and `ZteReadout` default to `'spiral'`.

## RF schedules

Each routine returns one value per repetition or echo, applied by the scan loop
to the RF and ADC events of that repetition.

- {func}`~pypulseqpp.make_rf_spoiling_schedule` returns quadratic phases in
  $[0, 2\pi)$: the phase advances by a linear increment, which itself advances by
  `increment` (117° by default) every repetition. With the default zero initial
  increment the first two phases are equal (0°, 0°, 117°, 351°, ...). The
  phase applies to both excitation and ADC offsets.
- {func}`~pypulseqpp.make_phase_cycling_schedule` repeats a non-empty,
  one-dimensional, finite cycle, `(0, π)` by default, reduced modulo $2\pi$,
  for balanced SSFP.
- {func}`~pypulseqpp.make_traps_schedule` returns refocusing flip angles in
  radians for an echo train of at least one echo and a positive target. With
  `variable=False` the target is held constant. Otherwise the first angle
  is raised above the target, near $\pi/2 + \text{target}/2$ for
  pseudo-steady-state stabilisation[^alsop], and the later angles decay towards
  the target by a factor of two per echo. Only that initial stabilising
  transition is implemented, not the smooth flip-angle trains of TRAPS[^traps].

[^alsop]: Alsop DC. The sensitivity of low flip angle RARE imaging. *Magn Reson
    Med* 1997;37(2):176-184. doi:10.1002/mrm.1910370206

[^traps]: Hennig J, Weigel M, Scheffler K. Multiecho sequences with variable
    refocusing flip angles: optimization of signal behavior using smooth
    transitions between pseudo steady states (TRAPS). *Magn Reson Med*
    2003;49(3):527-535. doi:10.1002/mrm.10391
