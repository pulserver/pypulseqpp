# Safety-check computations

This page specifies the quantities, coordinate frames, units and analysis
intervals of the functions in `pypulseqpp.safety`. For the conceptual overview, see
{doc}`../../explanations/safety-checks`.

## Frames and units

A block's `ROTATIONS` extension maps gradient waveforms from their stored
channel axes to the logical axes. The prescription rotation maps the logical
axes to the physical axes and is applied after the block rotation. Every
gradient check applies the block rotation before evaluating the waveform.
{func}`~pypulseqpp.safety.check_pns`,
{func}`~pypulseqpp.safety.check_mech_resonance` and
{func}`~pypulseqpp.safety.check_spl` take the prescription as `rotation`, a
3x3 orthonormal matrix. The amplitude, slew-rate and continuity checks read
the rotations stored in the sequence. To include a prescription rotation, apply it using
{class}`~pypulseqpp.TransformFOV` before checking.

| Check | Report unit | Interval |
| --- | --- | --- |
| amplitude, slew rate, continuity | Hz/m, Hz/m/s (`system.gamma` converts) | every sample |
| PNS | fraction of threshold | whole sequence, from rest |
| mechanical resonance | mT/m | sliding windows |
| sound pressure | dB, dB(A) | the repetition with the largest time integral of squared gradient magnitude, periodic |
| SAR | W/kg | each repetition |

Every check returns `(is_ok, report)`; the report is returned whether or not
the check passes.

## Gradient amplitude and slew rate

{func}`~pypulseqpp.safety.check_max_grad` evaluates

$$
\max_{t}\;\max_{a \in \{x,y,z\}} |G_a(t)| \;\le\; \mathtt{max\_grad},
$$

and reports each axis peak with its 1-based block and the largest simultaneous
vector magnitude $\max_t |\mathbf{G}(t)|$. The check compares only the per-axis peaks against `max_grad`, the per-axis
limit in the Pulseq system description. The simultaneous vector magnitude is
reported but not compared against a limit. {func}`~pypulseqpp.safety.check_max_slew` evaluates the per-axis slew rate,
$\mathrm{d}G_a/\mathrm{d}t$, within each block. It computes the amplitude
change divided by the ramp time for trapezoids, and the difference between
adjacent samples divided by their time separation for arbitrary gradients.
The simultaneous vector slew-rate magnitude is reported but not compared
against a limit. A nonpositive
limit disables its comparison.

A readout traversing $\Delta k = N/\mathrm{FOV}$ in a window $T$ needs
$G = \Delta k / T$ in Hz/m. For an area $A$ at slew rate $S$, the shortest
lobe is a triangle of peak $\sqrt{AS}$ and duration $2\sqrt{A/S}$; above
`max_grad` it acquires a flat top.

{func}`~pypulseqpp.apply_system_derates` returns a copy of the system limits
with `max_grad` and `max_slew` scaled from base values the copy retains, so
derating does not compound; {func}`~pypulseqpp.cap_system` lowers them to
stated ceilings, and a ceiling applied to a derated copy remains in effect on subsequent
derating. Thus, a trajectory solver that applies derating to previously
derated system limits does not apply the same margin twice.

```{figure} ../../generated/figures/axis_peaks_against_vector.png
A radial gradient echo. The root-sum-square of the three axis peaks is larger
than the largest simultaneous vector magnitude, because the axes peak at
different times.
```

```{figure} ../../generated/figures/rotation_against_per_axis_limit.png
The in-plane gradient vector of a Cartesian gradient echo at the instant its
magnitude is largest, at prescription rotations 15 degrees apart. Left, solved
against `max_grad`, with both axes at the limit: only axis-aligned orientations
keep both components inside. Right, solved against `max_grad` divided by
$\sqrt2$. Below, the largest per-axis amplitude against the prescription angle.
```

## Gradient continuity

{func}`~pypulseqpp.safety.check_grad_continuity` compares, on each axis after
the blocks' rotations, the last amplitude of a block with the first of the
next:

$$
|\Delta G| \leq \mathtt{max\_slew} \cdot \mathtt{grad\_raster\_time}.
$$

It reports the 1-based block, axis, both amplitudes and the implied slew rate.
If the final amplitude on any axis is nonzero, both `ends_at_zero` and
`is_ok` are false. {meth}`~pypulseqpp.Sequence.check_timing` reports the same
as `GRADIENT_DISCONTINUITY` and `GRADIENT_NOT_RAMPED_DOWN`.

```{figure} ../../generated/figures/continuity_seam.png
A boundary step below the one-raster limit passes; a larger step is reported.
```

## Peripheral nerve stimulation

For a rectangular stimulus of duration $\tau$, the chronaxie threshold is
$S(\tau) = S_{\mathrm{rh}}(1 + c/\tau)$, with rheobase $S_{\mathrm{rh}}$ and
chronaxie $c$.[^irnich]

| Model | Coefficients | Source |
| --- | --- | --- |
| {class}`~pypulseqpp.safety.ChronaxieModel` | one chronaxie; rheobase and `alpha` for all axes or per physical axis | stated, or measured on the coil |
| SAFE | three exponential terms, amplitude scale and stimulation limit per axis | Siemens `.asc`, read by {func}`~pypulseqpp.safety.read_safe_model` |

The model evaluates a response $R_a(t)$ to the slew-rate waveform on each
physical axis and combines the responses as
$R(t) = \sqrt{R_x^2 + R_y^2 + R_z^2}$. The check fails where $R$ exceeds the
threshold fraction. The response depends on the preceding slew history, so the
sequence is evaluated in one pass from rest. The chronaxie model evaluates the response at the end of each gradient raster
interval using the slew rate during that interval. The response to a ramp
peaks at the ramp endpoint, so the reported peak is that of the exact
convolution. The SAFE model evaluates the response at the interval midpoint,
following PyPulseq's `calc_pns`. With equal coefficients on every
axis a rotation leaves $R$ unchanged; per-axis coefficients make it depend on
the prescription.

```{figure} ../../generated/figures/pns_response.png
Axis responses, combined response, threshold and reported peak for one EPI
acquisition under a synthetic chronaxie model.
```

## Mechanical resonance

Each physical axis is sampled at the centres of the sequence's gradient raster.
A window of `window_width` (40 ms by default) starts every `stride` (half a
window by default); the last is zero-filled to the end. Each window is
mean-subtracted, multiplied by a Hann taper $w$, zero-padded to
`frequency_oversampling` (3) times its length and transformed, with

$$
A_k = \frac{2\,|X_k|}{\sum_n w_n},
$$

so a sustained sinusoid of amplitude $A$ at a bin frequency has a reported
amplitude of $A$ in mT/m. The check computes direct sums only for the frequency
bins within the forbidden band;
{func}`~pypulseqpp.safety.mech_resonance_spectrum` returns every bin of one
window from a real FFT of the same samples.

A {class}`~pypulseqpp.safety.ForbiddenBand` is an axis (`None` for all three),
an inclusive range in Hz and a tolerance in mT/m. The threshold equals the tolerance if positive, or `min_threshold` (10 mT/m)
otherwise. A window fails the band check if its largest spectral amplitude at
a bin within the band exceeds this threshold along any specified axis. For a
band narrower than the bin spacing, the check evaluates the bin nearest the
band centre. For each band, the report identifies the violating window with the maximum
amplitude (or the window with the maximum amplitude if none violates).
{func}`~pypulseqpp.safety.read_forbidden_bands` reads the acoustic resonances
of a Siemens `.asc` file as centre ± bandwidth/2 on all axes, tolerance 0.

Echo-spacing lockout tables state a tolerance as a gradient amplitude: the
echo spacing is locked when the readout gradient exceeds it. With
`tolerance_limits="gradient"` a band with a positive tolerance is violated by
a window with a spectral line above `min_line` (6 mT/m) in the band and a
gradient magnitude along the specified axis above the tolerance. The latter is
bounded by projecting the extrema on the logical axes onto the physical axis.
This bound is exact when the prescription rotation is absent.

A window's Hann main lobe spans $\pm 2/T_W$, so a strong line just outside a
band leaks into it: $\pm 100$ Hz for a 20 ms window. With `reread` enabled (the default), a window exceeding the threshold is
reanalysed using a window four times longer, with the same centre. The search
frequency range expands the original band by $2/T_W$. If the strongest line
is outside the original band and retains at least 80 % of the amplitude
measured in the short window, the check classifies the result as spectral
`leakage` rather than a violation. A short train has a lower amplitude in the
longer window in proportion to its duration, so such a result remains a
violation if it does not meet the leakage criterion. The additional
calculation is performed only for windows exceeding the original threshold.

The check restricts the frequency range evaluated for a wide band to frequencies
where the spectral threshold could be exceeded. Summing
by parts, a window's reading at $f$ is bounded by

$$
A(f) \le \frac{3\,V}{\sum_n w_n\,\sin(\pi f\,\Delta t)},
$$

where $V$ is the total variation of the axis's samples over the window and
$\Delta t$ the gradient raster. The check bounds $V$ per window from the
corners of the blocks it overlaps, and evaluates a band wider than 256 bins only up to the frequency at which the
bound for the largest $V$ reaches the threshold. This optimisation reduces
computation for bands extending towards Nyquist without changing the result
of the threshold comparison.

A train alternating at echo spacing $\Delta t$ has its fundamental at
$1/(2\,\Delta t)$, with an amplitude between $8/\pi^2$ (triangular) and
$4/\pi$ (square) of the plateau, and odd harmonics. A tolerance stated as a
plateau amplitude is compared unscaled with this spectral amplitude.[^hedeen]
The criterion applies to the commanded waveform; it models neither the coil's
transfer function nor its acoustic output.

```{figure} ../../generated/figures/gradient_spectra.png
The readout-axis spectrum of a 40 ms window at the middle of two 64 x 64
sequences: a spoiled gradient echo and a single-shot echo-planar train.
```

## Sound pressure

{func}`~pypulseqpp.safety.check_spl` selects the repetition (as returned by
{meth}`~pypulseqpp.Sequence.repetition`, counted from block 1) with the largest
time integral of the squared vector gradient magnitude. Ties are resolved by
selecting the earliest repetition. It filters that repetition by the acoustic transfer function of each
physical axis as a periodic waveform and reports the peak in dB, the
A-weighted RMS in dB(A) and the unweighted RMS in dB, against 140 dB and
99 dB(A) by default (IEC 60601-2-33). For a sequence without gradients, the reported sound pressure levels are
`-inf`. {func}`~pypulseqpp.safety.read_acoustic_response` reads the transfer
function from HDF5, per mT/m on its positive bins.

## SAR

Local SAR at a position, for channel phasors $\mathbf{v}$, is
$\mathbf{v}^{\mathsf H} Q \mathbf{v}$. VOPs $\{Q_k\}$ bound the largest value
over the body model by $\max_k \mathbf{v}^{\mathsf H} Q_k \mathbf{v}$.[^eichfelder]
{class}`~pypulseqpp.safety.VopModel` holds the $(N, N_c, N_c)$ stack in W/kg
per unit drive squared, optional global matrices (one, or one per body model)
and metadata whose `safety_factor` $M \geq 1$ multiplies local SAR and whose
`global_safety_factor` $M_G \geq 1$ multiplies global SAR.
{func}`~pypulseqpp.safety.read_vops` reads `.mat` and `.npz`, point-first and
channel-first, including mariepy's population files.

Channel $c$ is driven with $v_c(t) = d_c\,s_c\,b_c(t)$: `drive_per_hz`, the
block's RF shim (or `default_shim` for a single-channel pulse, played on every
channel) and the RF waveform in Hz resampled every microsecond, as
{func}`~pypulseqpp.calc_rf_power` does. In a window $W$ of duration $T_W$,

$$
\mathrm{SAR}_{\mathrm{local}}(W) = \frac{M}{T_W} \max_k \int_W
\mathbf{v}^{\mathsf H} Q_k\, \mathbf{v}\,\mathrm{d}t,
$$

and global SAR is the same integral with the global matrix, with the maximum taken across body models. The windows are consecutive repetitions of `tr_size` blocks
({meth}`~pypulseqpp.Sequence.repetition`, or a valid `TRSize` definition); blocks before the first repetition form a window of their own,
and a sequence that does not repeat is one window. Limits default to 10 W/kg
local and 3.2 W/kg global (IEC 60601-2-33 normal mode, head). The report gives
each window's blocks, duration, local SAR, VOP index, global SAR and body
model. No regulatory averaging interval is applied.

### Reference-pulse ratios

With `reference`, the reference is played under the same model, drive and
default shim. With $\mathrm{SAR}^{\mathrm{ref}}_{G_b}$ its global SAR in body
model $b$, in its window of largest global SAR of duration $T^{\mathrm{ref}}$,

$$
r_{\mathrm{local}} = \max_W \frac{\mathrm{SAR}_{\mathrm{local}}(W)}{\min_b \mathrm{SAR}^{\mathrm{ref}}_{G_b}},
\qquad
r_{\mathrm{global}} = \max_{W,b} \frac{\mathrm{SAR}_{G_b}(W)}{\mathrm{SAR}^{\mathrm{ref}}_{G_b}},
$$

reported as `local_to_head` and `global_sar_ratio`; with each window's term
times $T_W/T^{\mathrm{ref}}$, as `local_to_head_energy` and
`global_energy_ratio`; per window in `windows.local_to_head` and
`windows.global_ratio`. The smallest reference SAR across the body models corresponds to the largest
drive scale and therefore determines the denominator of the local ratio. The
global ratio compares the sequence and reference within the same body model.

If the scanner holds the reference at the global limit $L_G$ at its shortest
repetition time, a window's local SAR is at most $r_{\mathrm{local}} L_G$, and
the sequence meets both limits when each repetition lasts at least

$$
T^{\mathrm{ref}} \max\!\left(r^{E}_{\mathrm{global}},\; r^{E}_{\mathrm{local}}\,\frac{L_G}{L_L}\right),
$$

with $L_L$ the local limit. This rests on the scanner's prediction for the
reference not falling below its true global SAR, and on the VOPs and safety
factor bounding local SAR. The scale of `drive_per_hz` and of the matrices
cancels; relative channel gains and the two safety factors do not, so a
margin on global SAR is $M_G$, not a scale on the global matrices. A report from an earlier call can also be supplied as the reference.

{func}`~pypulseqpp.safety.example_vops` is a synthetic eight-channel loop
array around a uniform cylinder, with no tissue, coupling or conservative
field.

## References

[^irnich]: Irnich W, Schmitt F. Magnetostimulation in MRI. *Magnetic Resonance in Medicine*. 1995;33(5):619–623. [doi:10.1002/mrm.1910330506](https://doi.org/10.1002/mrm.1910330506).

[^hedeen]: Hedeen RA, Edelstein WA. Characterization and prediction of gradient acoustic noise in MR imagers. *Magnetic Resonance in Medicine*. 1997;37(1):7–10. [doi:10.1002/mrm.1910370103](https://doi.org/10.1002/mrm.1910370103).

[^eichfelder]: Eichfelder G, Gebhardt M. Local specific absorption rate control for parallel transmission by virtual observation points. *Magnetic Resonance in Medicine*. 2011;66(5):1468–1476. [doi:10.1002/mrm.22927](https://doi.org/10.1002/mrm.22927).
