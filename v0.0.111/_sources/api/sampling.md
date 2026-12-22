# Sampling and scan-loop schedules

Cartesian sampling support and view ordering, non-Cartesian shot
orientations, and per-repetition RF phase and flip-angle schedules. These
routines return numerical indices, angles or schedules, not Pulseq events
or labels. Sequence functions use the results to scale gradient events and
assign `LIN`, `PAR`, `ECO` and other labels. See
{doc}`../explanations/sampling-and-ordering`.

```{eval-rst}
.. currentmodule:: pypulseqpp
```

## Cartesian sampling support

Support is returned as zero-based encoded view indices, `y` or `(y, z)` on an
`(n_y, n_z)` grid with the k-space centre at `(n_y // 2, n_z // 2)`, in two
disjoint lists: calibration views and the other acquired views.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_cartesian_axis_sampling` | Prescription of one axis: matrix size, acceleration, ACS, partial Fourier | `(calibration, imaging)`: encoded view indices `y` | Lines of a 2D acquisition, or partitions of a stack-of-* acquisition. |
| {obj}`~pypulseqpp.make_cartesian_plane_sampling` | Prescription of a ky-kz plane, with `sampling='lattice'` or `'poisson'` | `(calibration, imaging)`: encoded view indices `(y, z)` | Views of a 3D Cartesian acquisition. |
| {obj}`~pypulseqpp.count_cartesian_plane_sampling` | The arguments of `make_cartesian_plane_sampling` | `(n_calibration, n_imaging)` | Number of views of a 3D Cartesian acquisition, without listing them. |
| {obj}`~pypulseqpp.calc_cartesian_plane_sampling_probability` | The arguments of `make_cartesian_plane_sampling`, without the seed | `(calibration, imaging)`: probability of each view | Acquisition probabilities for 3D Cartesian views; approximate expected sampling density for Poisson-disc sampling without generating a random mask. |
| {obj}`~pypulseqpp.calc_caipi_shift` | Accelerations `ry`, `rz` | Shift in partitions per `ry` lines | CAIPI shift that maximises the separation of sampling-lattice aliases; the `caipi_shift` of `make_cartesian_plane_sampling` and of simultaneous multislice. |

## Boolean sampling masks

`mask[y, z]` is `True` where the view `(y, z)` is acquired;
`np.argwhere(mask)` lists those views as encoded indices.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |

## Traversal ordering

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_loop_order` | Number of positions, scheme | Permutation of `range(n)` | Loop order over slices, partitions or selected lines; `'golden'` for golden-step lines or spokes. |
| {obj}`~pypulseqpp.make_slice_packets` | Slice count, maximum slices per packet | Slices of each packet, in excitation order | Interleaved slice packets: assign slices cyclically to packets and acquire the even-indexed members of each packet first. |

## Echo-train ordering

Each ordering routine accepts coordinates of selected Cartesian views in an
`(N, 2)` or `(N,)` array, centred at k = 0 (for example,
`views - (n_y // 2, n_z // 2)` for a two-dimensional array of encoded view
indices). The result `trains[s][e]` is the input row index of the view at
echo `e` of shot `s`, not its coordinates. Echo-train ordering changes the
acquisition order, but not the sampling support. For example, T2 Shuffling
can order views selected by
`make_cartesian_plane_sampling(..., sampling='poisson')`.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_linear_order` | Centred coordinates, train length | Indices as `[shot][echo]` | Raster-order bands, one per echo. |
| {obj}`~pypulseqpp.make_centric_order` | Centred coordinates, train length | Indices as `[shot][echo]` | Distance-ranked bands; centre at echo 0 or `center_echo`. |
| {obj}`~pypulseqpp.make_pclo_order` | Centred coordinates, train length, centre echo | Indices as `[shot][echo]` | Rydén PCLO ordering of radial-distance bands with the specified centre echo. A centre echo in the second half of the train is not mirrored; later echoes acquire outer bands. |
| {obj}`~pypulseqpp.make_radial_order` | Centred coordinates, train length | Indices as `[shot][echo]` | One angular wedge per shot, centre-out within it. |
| {obj}`~pypulseqpp.make_radial_adaptive_order` | Centred coordinates, train length | Indices as `[shot][echo]` | Distance bands folded about `center_echo`. |
| {obj}`~pypulseqpp.make_shuffling_order` | Centred coordinates, train length, seed | Indices as `[shot][echo]` | Random echo positions within raster-contiguous trains (T2 Shuffling). |
| {obj}`~pypulseqpp.make_complementary_order` | Centred integer coordinates, train length, seed | Indices as `[shot][echo]` | Echo positions forming a complementary Poisson-disc pattern per echo (Levine et al.). |

{obj}`~pypulseqpp.make_view_trains` applies radial, centric, PCLO or
complementary ordering to encoded views `(y, z)` and returns encoded view
coordinates, `trains[s][e] = (y, z)`, or `None` at padded positions. For the
radial, centric and PCLO orderings, the centred coordinates are normalised
by the matrix size.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_view_trains` | Encoded views, grid shape, train length, ordering | Views as `[shot][echo]` | Echo or inversion trains of a 3D FSE or MPRAGE scan, including coordinate centring and conversion of input indices back to encoded views. |

## EPI shot offsets

The offsets are relative to echo 0 of one shot. The scan loop chooses each
shot's origin `(y0, z0)`; echo `e` then acquires `(y0, z0) + offsets[e]`.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_epi_shot_offsets` | EPI prescription: echo-train length, scheme, acceleration, segments, CAIPI | `(etl, 2)` offsets `(Δky, Δkz)` relative to echo 0 | Linear, segmented blipped-CAIPI and zigzag traversals of one shot. |

## Non-Cartesian orientations

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.calc_uniform_angles` | Count, angular span | Angles (rad) | Equal spacing over the span. |
| {obj}`~pypulseqpp.calc_golden_angles` | Count, half or full circle | Angles (rad), modulo 2π | Golden-angle increment. |
| {obj}`~pypulseqpp.calc_tiny_golden_angles` | Count, tiny-golden index | Angles (rad), modulo 2π | Smaller golden increment. |
| {obj}`~pypulseqpp.calc_raga_angles` | Count, approximation order | Angles (rad) from a finite equidistant set | Rational approximation of the golden angle. |
| {obj}`~pypulseqpp.calc_raga_size` | Requested count, tiny-golden index | RAGA support size nearest in ratio | Select a valid generalised Fibonacci support size. |
| {obj}`~pypulseqpp.calc_projection_shell` | Views per shell, shots, scheme | Unit directions `(n_views, 3)` and rotations `(n_shots, 3, 3)` | 3D radial shell and its per-shot rotations. |

## RF phase and flip schedules

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.make_rf_spoiling_schedule` | Number of repetitions, increment | Phases (rad), one per repetition | Quadratic RF spoiling. |
| {obj}`~pypulseqpp.make_phase_cycling_schedule` | Number of repetitions, cycle | Phases (rad), one per repetition | Repeated phase cycle. |
| {obj}`~pypulseqpp.make_busse_schedule` | Total RF count, minimum/centre/maximum angles, centre echo | Refocusing angles (rad), including startup | Inverse EPG design from a prescribed pseudo-steady-state envelope. Needs the `design` extra. |
| {obj}`~pypulseqpp.select_busse_centre_echo` | Total refocusing-pulse count (including startup), effective TE, echo spacing, first-echo time, minimum/centre/maximum angles | Zero-based acquired echo index | Select the centre echo with contrast-equivalent TE nearest the requested value. Needs the `design` extra. |
| {obj}`~pypulseqpp.fit_busse_schedule` | Total refocusing-pulse count (including startup), echo map, echo timing, repetition time, T1, T2, B1 scales, contrast pair | Refocusing angle array (rad), including startup | Optimise Busse train controls for RF energy and point-spread function width with constraints on contrast and effective TE. Needs the `design` extra. |
| {obj}`~pypulseqpp.make_pd_target_schedule` | RF count, echo spacing, first-echo time, target-signal parameters, maximum angle, reference T1 and T2 | Refocusing angles (rad), including startup | Inverse EPG design of a proton-density-weighted train for a prescribed echo signal. Needs the `design` extra. |
| {obj}`~pypulseqpp.PD_CENTRE` | — | `tuple` of 8 floats | Target-signal parameters of the central train of `make_pd_target_schedule`: first angle (deg), then the seven signal parameters in the function's order. |
| {obj}`~pypulseqpp.PD_PERIPHERY` | — | `tuple` of 8 floats | The same parameters for the peripheral train. |
| {obj}`~pypulseqpp.PD_MAXIMUM_ANGLE_DEG` | — | `float` | Default `maximum_flip_angle` of `make_pd_target_schedule`, in degrees. |
| {obj}`~pypulseqpp.make_traps_schedule` | Echo-train length, target angle | Refocusing angles (rad), one per echo | TRAPS refocusing-angle schedule. |
