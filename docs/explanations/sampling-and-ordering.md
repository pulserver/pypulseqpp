# Sampling and view order

```{admonition} TL;DR
:class: tldr

- The sampling support specifies which views are acquired; the view order specifies when they are acquired.
- Cartesian undersampling reduces acquisition time at the cost of aliasing; view order also affects image contrast and artefacts when the signal evolves over a train.
- Radial orientation schedules and RF phase schedules define further variations between repetitions.
```

In a Cartesian acquisition, each readout samples a line of k-space,
selected by the phase-encoding gradients. One such line, or one radial
spoke in a non-Cartesian acquisition, is a *view*. The *sampling support*
is the set of acquired views, whereas the *view order* associates each
view with a repetition, shot or echo. These two choices can be made
independently when designing a sequence.

## Cartesian sampling support

For a Cartesian matrix of dimensions $n_y \times n_z$ along the
phase-encoding and partition axes, the logical k-space grid has spacing
$\Delta k = 1/\mathrm{FOV}$ (1/m) along each axis, where $\mathrm{FOV}$
is the corresponding field of view (m). A phase-encoding gradient
selects a line by its gradient area. The sequence function converts the
selected views to gradient amplitudes and assigns the corresponding
Pulseq labels, such as LIN and PAR.

### Undersampling and aliasing

Retaining every $R$th line of a grid of $N$ lines increases the
spacing to $R\,\Delta k$, reducing the unaliased field of view to
$\mathrm{FOV}/R$. For a regular undersampling lattice containing the
k-space centre, zero-filling the missing lines and applying the inverse
discrete Fourier transform gives

$$
\hat{x}[p] = \frac{1}{R}\sum_{m=0}^{R-1} x\!\left[\left(p + m\frac{N}{R}\right) \bmod N\right].
$$

Here $x[p]$ is the object on the fully sampled grid, $\hat{x}[p]$ is
the zero-filled reconstruction, $p$ is the pixel index ($0 \leq p < N$),
and $m$ indexes the $R$ replicas. The dimensionless nominal acceleration
factor $R$ is assumed to divide $N$. The replicas are displaced by
$\mathrm{FOV}/R$.

Parallel imaging distinguishes superposed signals through differences in
receiver coil sensitivities. In an autocalibrated acquisition, a fully
sampled central k-space region, the autocalibration signal (ACS), provides
data for sensitivity map or interpolation kernel estimation.

In pypulseqpp, the regularly undersampled Cartesian lattice comprises the
zero-based indices

$$
\mathcal{L} = \{\, i : (i - \lfloor N/2 \rfloor) \bmod R = 0 \,\}.
$$

Thus the k-space centre is acquired for any acceleration factor. The
calibration and imaging lists are disjoint, avoiding duplicate
acquisitions of the same view in the ACS region.

For example, consider an encoding axis with 16 lines, a nominal acceleration
factor of 2 and four ACS lines:

```python
>>> import pypulseqpp as pp
>>> pp.make_cartesian_axis_sampling(16, 2, 4)
AxisSampling(calibration=[6, 7, 8, 9], imaging=[0, 2, 4, 10, 12, 14])
```

The acquired support contains ten views, giving an effective acceleration
of $16/10 = 1.6$ rather than 2. Without the ACS region, the regular lattice
would cause pixels at indices 3 and 11 to overlap. For an object with just
two nonzero pixels, $x[3]=4$ and $x[13]=2$, zero-filling this lattice
yields amplitudes 2 at indices 3 and 11, and amplitudes 1 at indices
5 and 13. The additional calibration lines are included when calculating
acquisition time.

### Other sampling patterns

Partial Fourier acquisition omits one side of k-space beyond a prescribed
fraction of the matrix. The conjugate symmetry $s(-\mathbf{k}) =
s^*(\mathbf{k})$ of the Fourier transform $s$ of a real-valued image
motivates recovery of the missing samples; in MRI, successful recovery
depends on estimation of the image phase. In the 16-line example, a partial
Fourier fraction of 0.75 excludes indices below 4. The imaging list becomes
4, 10, 12, 14 and the ACS region remains unchanged.

For two phase-encoding axes, a CAIPIRINHA lattice displaces the
sampled partition indices on successive acquired lines. This changes
the relative locations of aliased voxels and can reduce noise amplification
in parallel imaging (Breuer et al., 2006). For instance, for an
$8 \times 8$ matrix accelerated by 2 along each axis, a CAIPI shift of 1
selects even partitions on lines 0 and 4 and odd partitions on lines 2 and 6.

Variable-density Poisson-disc sampling selects irregularly spaced views;
the minimum separation increases with radial distance from the k-space
centre. The resulting more incoherent aliasing is suitable for
compressed-sensing reconstruction. In pypulseqpp a specified random seed
makes a draw reproducible.

## View order and image contrast

When several views are acquired after one excitation or preparation,
magnetisation evolves throughout the acquisition train. For an ideal
fast-spin-echo train with equally spaced echoes and perfect refocusing,
and for longitudinal recovery after an ideal inversion, respectively,

$$
w_{\mathrm{FSE}}(e) = e^{-(e+1)\,T_{\mathrm{esp}}/T_2},
\qquad
w_{\mathrm{IR}}(t) = 1 - 2\,e^{-t/T_1}.
$$

Here $w_{\mathrm{FSE}}(e)$ is the relative amplitude of echo $e$ (zero-based),
$T_{\mathrm{esp}}$ is the echo spacing (s), $T_2$ is the transverse relaxation
time (s), and $w_{\mathrm{IR}}(t)$ is longitudinal magnetisation in units
of the equilibrium value at time $t$ (s) after inversion, with longitudinal
relaxation time $T_1$ (s). The inversion expression describes free
longitudinal recovery and neglects subsequent excitation pulses.

The weighting of each acquired k-space line therefore depends on its
position within the train. Since central k-space predominantly determines
image contrast, an approximate effective echo time for the ideal
fast-spin-echo train is

$$
T_{E,\mathrm{eff}} \approx (e_c+1)\,T_{\mathrm{esp}},
$$

where $e_c$ is the echo index assigned to the central views. This
approximation does not account for stimulated echoes or variable refocusing
flip angles.

Different echo-train orders distribute the same sampling support across
echo times in different ways.

| Order | Distribution of views |
| --- | --- |
| Linear | Bands of views sorted in raster order; the bands may be shifted to select the centre echo. |
| Centric | Views ranked by distance from the k-space centre; the closest views normally occur at the earliest echoes. |
| Adaptive radial | Bands ranked by distance from the centre, with increasing distance on either side of the selected centre echo. |
| Shuffling | Echo positions are randomly permuted within each train. |

T2 Shuffling (Tamir et al., 2017) exploits a randomized echo order to
sample neighbourhoods of k-space at different echo times. The trade-off is
an undersampled data set at each echo time; reconstruction of the image
series relies on a temporal model, such as a low-rank representation.
The ordering routine does not perform that reconstruction.

### Example: ordering the same ten views

The ten views of the preceding 16-line example have centred coordinates
$c = i - 8$, in encoding steps. In two shots of five echoes, the
sequence of views depends on the chosen ordering:

| Order | Shot 0, echoes 0 to 4 | Shot 1, echoes 0 to 4 |
| --- | --- | --- |
| Linear, centre echo 2 | -8, -4, -1, 1, 4 | -6, -2, 0, 2, 6 |
| Centric | 0, 2, 4, 6, -6 | 1, -1, -2, -4, -8 |
| Adaptive radial, centre echo 2 | 6, 2, 0, 4, -6 | -4, -1, 1, -2, -8 |

```{figure} ../generated/figures/sampling_worked_example.png
The same ten views acquired with three echo-train orders. The zero-frequency
line occurs at echo 0 in the centric order (effective echo time approximately
one echo spacing), and at echo 2 in the linear and adaptive radial orders
(approximately three echo spacings).
```

Echo-train ordering functions take coordinates relative to the centre of
the fully sampled grid: the origin does not change when sampling is
asymmetric. They return indices into the supplied array, rather than
coordinates. For routines operating directly on encoded views,
the API reference describes the convenience interface that performs this
conversion. All echo indices are zero-based.

The same distinction between support and order applies to loops over
slices or partitions. For example, interleaved traversal of six slices
visits indices 0, 2, 4, 1, 3, 5.

## Radial orientations

A radial readout acquires a line through the k-space centre at an angle
$\theta_k$. Equally spaced angles $\theta_k = k\pi/n$ cover the half-circle
for $n$ diametric spokes, but an early subset covers only part of that
angular range. Golden-angle sampling instead uses a constant increment
chosen to distribute consecutive subsets of spokes approximately
uniformly (Winkelmann et al., 2007):

$$
\Delta\theta = \frac{\pi}{\phi},
\qquad
\Delta\theta_{\mathrm{full}} = \frac{2\pi}{\phi^{2}},
\qquad
\Delta\theta_N = \frac{\pi}{\phi + N - 1}.
$$

Here $\phi = (1+\sqrt{5})/2$ is the golden ratio, $\Delta\theta$ is the
increment for a half-circle of diametric spokes (111.246°),
$\Delta\theta_{\mathrm{full}}$ is the full-circle increment (137.508°)
suitable for spiral interleaves, and $\Delta\theta_N$ is the tiny golden-angle
increment with integer index $N \geq 1$ (Wundrak et al., 2016). All
angles are expressed in radians in the API and accumulated modulo $2\pi$.

Tiny golden angles reduce the angular change between consecutive views,
which can reduce eddy-current artefacts associated with large changes
in gradient direction. For $N = 7$, the increment is 23.628°.
Rational approximations of the golden angle (RAGA) combine the flexible
temporal binning of golden-angle sampling with a finite angular support
that repeats exactly (Scholand et al., 2025). For a three-dimensional
radial acquisition, the projection-shell routines instead define directions
and their corresponding shot rotations on the sphere.

```{figure} ../generated/figures/sampling_support_order_and_angles.png
Variable-density Poisson-disc support with a fully sampled calibration region;
the same support coloured by echo index for adaptive radial ordering; and
the first 21 spokes of golden-angle and tiny golden-angle sampling,
coloured by acquisition order.
```

## RF spoiling and phase cycling

A sequence also specifies the phase of each excitation pulse. When
$T_R$ is short relative to $T_2$, residual transverse magnetisation
may generate unwanted coherent signal contributions in subsequent
repetitions. Gradient spoiling introduces intravoxel dephasing, while RF
spoiling varies the excitation phase between repetitions to suppress
coherent contributions from earlier excitations (Zur et al., 1991).
With zero initial phase and phase increment, pypulseqpp uses the quadratic
schedule

$$
\varphi_n = \frac{n(n-1)}{2}\,\Delta\varphi \bmod 2\pi ,
$$

where $n$ is the zero-based repetition index and $\Delta\varphi$ is the
quadratic phase increment (radians), 117° by default. The first five phases
are 0°, 0°, 117°, 351° and 342°.

```python
>>> import numpy as np
>>> np.round(np.rad2deg(pp.make_rf_spoiling_schedule(5)), 1)
array([  0.,   0., 117., 351., 342.])
```

Applying the same phase to the excitation RF and the ADC preserves the
relative receiver phase. In contrast, balanced SSFP retains transverse
coherence and typically uses a repeating phase cycle, for example
$(0,\pi)$. Both schedules return phases in radians; the sequence
function applies them to the relevant events.

```{note}
API: {doc}`../api/sampling` covers sampling support, traversal and
echo-train ordering, radial orientations and RF schedules.
Core entry points: {func}`~pypulseqpp.make_cartesian_axis_sampling`,
{func}`~pypulseqpp.make_cartesian_plane_sampling`,
{func}`~pypulseqpp.make_view_trains`,
{func}`~pypulseqpp.calc_golden_angles` and
{func}`~pypulseqpp.make_rf_spoiling_schedule`.
Detailed algorithms: {doc}`../developer-guide/internals/sampling-and-ordering`.
```

```{tip}
Course: {doc}`../generated/gallery/01-course/03_spoiling`,
{doc}`../generated/gallery/01-course/04_labels_and_metadata` and
{doc}`../generated/gallery/01-course/05_radial_sampling`.
```

## References

- Breuer FA, Blaimer M, Mueller MF, et al. (2006). Controlled aliasing in
  volumetric parallel imaging (2D CAIPIRINHA). *Magn Reson Med*, 55(3),
  549–556. [doi:10.1002/mrm.20787](https://doi.org/10.1002/mrm.20787).
- Tamir JI, Uecker M, Chen W, et al. (2017). T2 shuffling: sharp, multicontrast,
  volumetric fast spin-echo imaging. *Magn Reson Med*, 77, 180–195.
  [doi:10.1002/mrm.26102](https://doi.org/10.1002/mrm.26102).
- Winkelmann S, Schaeffter T, Koehler T, Eggers H, Doessel O. (2007).
  An optimal radial profile order based on the golden ratio for
  time-resolved MRI. *IEEE Trans Med Imaging*.
  [doi:10.1109/TMI.2006.885337](https://doi.org/10.1109/TMI.2006.885337).
- Wundrak S, Paul J, Ulrici J, et al. (2016). Golden ratio sparse MRI using
  tiny golden angles. *Magn Reson Med*, 75(6), 2372–2378.
  [doi:10.1002/mrm.25831](https://doi.org/10.1002/mrm.25831).
- Scholand N, Schaten P, Graf C, et al. (2025). Rational approximation of golden
  angles: accelerated reconstructions for radial MRI. *Magn Reson Med*,
  93(1), 51–66. [doi:10.1002/mrm.30247](https://doi.org/10.1002/mrm.30247).
- Zur Y, Wood ML, Neuringer LJ. (1991). Spoiling of transverse magnetization
  in steady-state sequences. *Magn Reson Med*, 21(2), 251–263.
  [doi:10.1002/mrm.1910210210](https://doi.org/10.1002/mrm.1910210210).
