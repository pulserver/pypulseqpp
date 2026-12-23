# RF and gradient design internals

This page describes the RF and gradient design algorithms, their units and
implementation conventions. For the conceptual overview, see
{doc}`../explanations/rf-and-gradient-design`.

```{figure} ../generated/figures/designed_pulse_and_gradient.png
Linear-phase and minimum-phase SLR excitations of time-bandwidth product 4 and
duration 3 ms, their profiles from `sim_bloch`, and a spiral timed by
`traj_to_grad` at 22 mT/m and 150 T/m/s.
```

## Units and rasters

RF amplitudes are in Hz, frequency offsets in Hz, phase offsets in rad, flip
angles in rad and durations in s. The B1-selective and B1-encoding design routines take B1 amplitudes in T and
return RF events in Hz. Gradient amplitudes are
in Hz/m, slew rates in Hz/m/s and k-space in 1/m, on the channel axes. RF sampling uses `dwell`, which defaults to the system's
`rf_raster_time` when zero. Gradient waveforms use the gradient raster. `make_wave_gradients`
takes its amplitude in T/m. The solver behind `traj_to_grad` works internally in
Hz per pixel and its output is converted before it is returned.

## Shinnar-Le Roux designs

{func}`~pypulseqpp.make_slr_pulse` follows SigPy's `sigpy.mri.rf.slr` and
`sigpy.util.leja`, and through SigPy Pauly's `rf_tools`; the SLR design is in
`pypulseqpp._slr` in NumPy and SciPy, and the exhaustive root-flip search in
`pypulseqpp._ext.slr` (BSD 3-Clause, `LICENSES/SigPy-BSD-3-Clause.txt`).

| Parameter | Values |
| --- | --- |
| `pulse_type` | `st` small-tip, `ex` excitation, `se` spin echo, `inv` inversion, `sat` saturation |
| `filter_type` | `ls` least squares, `pm` Parks-McClellan, `min` minimum phase, `max` maximum phase (the time reverse of `min`), `ms` windowed sinc |

The passband and stopband ripples are converted per pulse type before the
filter is designed: `ex` uses $\delta_1 \to \sqrt{\delta_1/2}$ and
$\delta_2 \to \delta_2/\sqrt{2}$, `se` $\delta_1/4$ and $\sqrt{\delta_2}$,
`inv` $\delta_1/8$ and $\sqrt{\delta_2/2}$, and `sat` $\delta_1/2$ and
$\sqrt{\delta_2}$. A duration that spans fewer than four RF samples is refused.

**Effective centre.** `center_pos` specifies the RF centre as a fraction of
the RF duration in $[0, 1]$. It determines both the recorded RF centre and
the reference for slice-select rephasing. By default, the centre is the
magnitude peak of the designed waveform, as determined by
{func}`~pypulseqpp.calc_rf_center`. For a minimum-phase pulse, use
`center_pos=1.0` to place the centre at the end of the pulse. The RF centre
determines the slice-rephaser area and the reference time for TE in a readout
module. The rephasing rule assumes the small-tip approximation; at a 90°
flip angle, residual phase curvature remains across the slice (see the
rephasing section of the RF and gradient design explanation).

**Root flipping.** With `root_flip=True` the roots of the SLR beta polynomial
are flipped to minimise the peak B1 for the same profile magnitude (Sharma,
Lustig and Grissom, 2016); the resulting profile has nonlinear phase.

- Root flipping requires a `pulse_type` with a nominal flip angle, excluding small-tip pulses.
- Root flipping cannot be combined with `cancel_alpha_phase`.
- For nominal 90° excitation (`ex`) and saturation (`sat`) pulses, the
  normalization targets a 90° flip at the slice centre. For nominal 180°
  refocusing (`se`) and inversion (`inv`) pulses, passband ripple and the
  bound $|\beta| \leq 1$ can prevent a 180° flip at the centre.
- The search evaluates all $2^n$ subsets of the candidate passband roots
  and rejects designs with more than 30 candidates.
- The compiled and exhaustive NumPy searches select the same pattern,
  independently of the number of threads.
- The roots are Leja-ordered, a permutation that starts from the largest.
- RF amplitude is scaled by the ratio of `flip_angle` to the nominal design
  angle, without area normalisation. With the varying RF phase of a root-flipped
  waveform, amplitude scaling approximates other flip angles. For designs longer
  than 256 samples, the search uses 256 samples and resamples the result,
  preserving the profile of the coarser design.

**Related designs.**

| Function | Rule |
| --- | --- |
| {func}`~pypulseqpp.make_recursive_slr_pulses` | One pulse per segment, with flip angles increasing to 90° for the final pulse. Each generates the same transverse magnetisation in the absence of longitudinal recovery. With `use_mz`, the design uses the longitudinal profile remaining after previous pulses (SigPy's `dz_recursive_rf`). The SLR core spans about `duration / 1.75`; a Blackman taper fills the remaining duration. The events retain their designed amplitudes. |
| {func}`~pypulseqpp.make_sms_pulse` | The envelope is multiplied by $\sum_b w_b e^{2\pi i f_b t}$ with $t$ from the start of the shape, so band phases are referenced to the start, not the centre. Offsets always include 0 Hz; for an even band count the unpaired band is on the positive side. The band amplitude weights are the square roots of the specified relative sideband powers. Phase schedules: `quadratic` (Grissom), `wong` (3 to 16 bands), `malik` (4 to 12 bands, which makes the modulation of symmetric bands real). |
| {func}`~pypulseqpp.make_spsp_pulse` | An SLR envelope on an alternating gradient with zero net area. For thin slabs, the gradient ramps are lengthened as necessary to meet the slew-rate limit. The design raises an error if the requested slab cannot be achieved under the system limits. |
| {func}`~pypulseqpp.make_2d_selective_pulse` | Small-tip design on a centre-out spiral with arc-length weighting and no additional radial density factor. Each interleaf includes an RF-off retrace to the origin; no separate rephaser is required. Excitation k-space is the negative gradient moment from each sample midpoint to the end of the pulse. Without `b1_maps`, the small-tip response is scaled to `flip_angle` at the disc centre. For an explicit target, the mean real response-to-target ratio at the points farthest from the half-maximum contour is set to `flip_angle`. The profile repeats with period `fov` along each axis. |

## Adiabatic pulses

{func}`~pypulseqpp.make_adiabatic_pulse` builds `hypsec` (Baum, Tycko and
Pines 1985) and `wurst` (Kupce and Freeman 1995) through PyPulseq's factory,
and `bir4` (Staewen et al. 1990) and `goia_wurst` (Andronesi et al. 2010)
itself. For each pulse, RF amplitude is chosen to achieve the specified `adiabaticity`
at the zero crossing of the frequency sweep:

$$
(\gamma B_1)^2 = \mathtt{adiabaticity}\,\left|\frac{d\omega}{dt}\right|
\quad (\text{rad/s}).
$$

- `bir4` rotates by `flip_angle` through the phase jumps between the quarters of two
  BIR-1 halves, with `kappa` shaping $\tan(\kappa s)/\tan\kappa$ over each
  quarter; it is non-selective and does not support a selection gradient.
- `goia_wurst` modulates its gradient with the sweep, to maintain the same adiabaticity across the slice:
  $G/G_{\max} = (1 - m) + m\,|\cos(\pi t/T)|^{p}$ with
  $G_{\max} = \mathtt{bandwidth}/\mathtt{slice\_thickness}$, $m$ =
  `gradient_modulation` and $p$ = `gradient_order`. It requires `return_gz`
  and a positive `slice_thickness`, and begins the RF waveform after the gradient ramp-up.
- BIR-4 and GOIA-WURST are referenced to zero phase at the crossing and use a
  multiple of four samples, zero-padded to `duration`; fewer than eight
  samples is refused. The WURST truncation $1 - |\cos(\pi t/T)|^{n}$ has
  $n$ = 40 for `wurst` and 16 for `goia_wurst`.
- {func}`~pypulseqpp.make_half_passages` returns `down`, the first half of a
  sweep, and `up`, `down` time-reversed and conjugated, so the second passage compensates the phase accrued during the first. The default `adiabaticity` is 8,
  twice an inversion's, because a half passage spans only half the frequency sweep.

## B1-encoding pulses

{func}`~pypulseqpp.make_bloch_siegert_pulse` generates a constant-amplitude RF waveform whose frequency sweeps towards
and then away from resonance, symmetrically about the RF centre. Longitudinal magnetisation stays on $z$ and transverse
magnetisation gains a phase proportional to $B_1^2$ (Khalighi, Rutt and Kerr,
Magn Reson Med 70:829, 2013); acquiring with sweeps on opposite sides of resonance and taking the phase
difference yields a B1 map. `duration` is rounded to an even number
of RF samples. The sweep $\gamma B_1 t/k$ must stay below one over half the
pulse, or the design is refused. The preparation module places the pulse in its own block without spoiling. {func}`~pypulseqpp.make_b1_selective_pulse` and the `selection="b1"` form of
{func}`~pypulseqpp.make_gslider_pulse` and {func}`~pypulseqpp.make_hadamard_pulse`
take the amplitude in T and a relative passband.

## Parallel transmit

A dynamic pTx pulse is represented by a single arbitrary RF event containing
the concatenated channel waveforms. The time shape repeats the same time base
for each transmit channel (Roos et al., Magn Reson Med 2025,
doi:10.1002/mrm.30601).

- Following the reference interpreter, the reader determines the channel count
  from the number of occurrences of the first sample time. It recognises multiple
  channels only if the time shape consists of that number of identical copies;
  otherwise it interprets the event as single-channel. The rule is
  `rf_channels` in `src/cpp/pulseq/channels.hpp`.
- {func}`~pypulseqpp.make_ptx_pulse` constructs an event from an array of complex waveforms with shape
  `(channels, samples)`, in Hz. The waveforms are not amplitude-normalised to
  a prescribed flip angle, because the local flip angle depends on the B1 map
  of each transmit channel. {func}`~pypulseqpp.split_ptx_pulse` reads it back.
- `shape_dur` is one channel's duration, so an interpreter unaware of the pTx layout still obtains the correct pulse
  duration. The native timing check evaluates a single channel's time base. A waveform that is not two-dimensional, holds no
  samples or has a time base that does not repeat is refused.
- The flip-angle calculation sums the integral of each channel on its own
  time base, corresponding to unit, in-phase transmit sensitivity on all
  channels. RF power sums
  $|b_c|^2$ over the channels at each time.
- The pulse centre defaults to the peak of the root sum square of the channels'
  magnitudes. The bandwidth is that of the sum of the channels.
- The layout survives writing and reading, and upstream reads the same
  channels.

**RF shim.** {func}`~pypulseqpp.make_rf_shim` creates the `rf_shim` extension event, containing one complex transmit
weight per channel, stored as `complex128`. Each block may contain at most
one shim. Blocks with identical shim weights share a library entry.
{func}`~pypulseqpp.calc_rf_shim` fits magnitude least squares of
$\sum_c w_c b_{1,c}$ over a mask with free phase, with optional Tikhonov
weight on $\sum|w|^2$, initialised using the channel combination that maximises field amplitude over
the mask. The optimisation stops when the relative cost change meets
`tolerance` or after `rounds` phase updates. The B1+ maps may be in any unit
shared by all channels.

**Spokes and 2D-selective pTx.** The design kernels, in
`src/cpp/bindings/ptx.cpp`, follow SigPy's `sigpy.mri.rf.ptx` and shim
(BSD 3-Clause): the spatial-domain method of Grissom et al. (Magn Reson Med
56:620, 2006) solved by conjugate gradients with magnitude-least-squares phase
updates, and greedy spoke selection (Grissom et al., Magn Reson Med 68:1553,
2012). {func}`~pypulseqpp.make_spokes_pulse` plays one small-tip SLR
sub-pulse per lobe of an alternating slice gradient, with in-plane blips
between lobes; One spoke is at the k-space centre. Candidate positions span
`1 / resolution` with spacing `1 / fov`. The design fits the transmit-channel
weights of each spoke to a uniform `flip_angle` over the mask. The `b1_maps` are
relative, a map of ones being nominal amplitude; the model is the small-tip
approximation.

## Bloch simulation

{func}`~pypulseqpp.sim_bloch` rotates the magnetisation in each hard-pulse
step right-handedly about $(\mathrm{Re}\,b_1, \mathrm{Im}\,b_1, b_z)$ by
$2\pi\,\Delta t$ times that vector's length. There is no relaxation. The implementation in `src/cpp/bindings/sim.cpp` composes the SU(2) elements
for each position and converts the product to one rotation. Work is divided
into chunks of positions, one per worker.

| Argument | Shape and unit |
| --- | --- |
| `b1_hz` | $(T,)$ shared or $(P, T)$ per position, complex, Hz |
| `bz_hz` | $(P, T)$, or $(P, 1)$ held throughout, Hz; its rows define the positions |
| `dt` | step, s |
| `initial` | $(3,)$ or $(P, 3)$, $+z$ by default |

The result is $(P, 3)$; fields whose shapes disagree on positions or steps are
refused. {func}`~pypulseqpp.sim_rf` follows MATLAB Pulseq's `simRf` as a
quaternion composition, with no selection gradient, so frequency maps to
position only for a constant selection gradient; it returns $M_z$,
$M_x + iM_y$ from $+z$, $+x$ and $+y$, the frequency axis and a complex
refocusing efficiency whose phase is twice the azimuth of the refocusing axis.
A ppm offset on the pulse is read against the default system's gamma and
$B_0$, with a warning.

## Arbitrary gradients from a k-space path

{func}`~pypulseqpp.traj_to_grad` takes a geometric k-space path in 1/m, with shape $(n,)$, $(2, n)$ or
$(3, n)$ (sample index on the last axis), and returns the gradient in Hz/m and the
slew rate in Hz/m/s. By default MRArbGrad (Luo, Huang, Miao, Xu, Hu and Qi,
IEEE Trans Biomed Eng 2026) finds a minimum-time gradient waveform along the path, subject to the vector
gradient amplitude and slew-rate limits:

- the output length differs from the input's, and resampling the same path
  does not change the gradient;
- `oversampling` is the path-resampling factor the solver works at, and
  `start_at_zero` and `end_at_zero` ramp the waveform from and to zero;
- the solver operates in three dimensions; a one-dimensional path is embedded
  in a pair of axes, and only the requested dimensions are returned;
- with `time_optimal=False` the samples already lie on the raster and are
  differentiated, as upstream does, with no limit enforced; the slew is
  averaged back onto the gradient samples and the output is one gradient
  sample shorter than the path.

{func}`~pypulseqpp.calc_spiral_trajectory` and
{func}`~pypulseqpp.calc_rosette_trajectory` return geometry only, a polyline
with no time parameterisation; `make_arbitrary_grad` wraps one axis of the
result as an event. `calc_ramp` is a separate minimum-time connection of two
k-space points under a fixed raster.

**The vendored solver.** `external/MRArbGrad` is a submodule of a fork of
RyanShanghaitech's MRArbGrad, MIT licensed, pinned to one commit. Three of
its files are compiled (`mag/Mag.cpp`, `utility/global.cpp`,
`utility/v3.cpp`) and the rest is headers pulled in by
`src/cpp/bindings/arbgrad.cpp`, the binding `pypulseqpp._ext.arbgrad`; its own
Python package is not built. The Python acquisition code determines the shot ordering and the rotation
applied to the base interleaf for each shot. A constant-pitch spiral needs no
separate trajectory, since the variable-density one reduces to
$\rho = k_{\rho\phi}\,\phi$ when its two shape parameters are equal.
`tests/test_arbgrad_spiral.py` tests whether the gradient waveforms change after updating the submodule; see `external/NOTICE.md`.

The designers compute events and profiles from a model, and the checks of
{doc}`../explanations/safety-checks` read the events as played. A simulated
profile does not establish how a pulse behaves on a scanner.
