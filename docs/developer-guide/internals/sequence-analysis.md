# Sequence-analysis computations

This page specifies the quantities, coordinate frames and units used by the
analysis functions of {class}`pypulseqpp.Sequence` and
{class}`~pypulseqpp.TransformFOV`. For the conceptual overview, see
{doc}`../../explanations/sequence-analysis`.

```{figure} ../../generated/figures/kspace_reset_and_unbroken.png
One gradient, two integrals: the unbroken area that shift phases use and the
trajectory that echo anchoring uses.
```

## Waveforms and times

{meth}`~pypulseqpp.Sequence.waveforms_and_times` returns gradient channels as
`(2, n)` arrays of time (s) and amplitude (Hz/m), and an optional complex RF
channel in Hz. Each block's rotation is applied, so the channels are the
logical axes. A trapezoidal waveform is represented by its corner points. With a time
range, times are relative to the beginning of the sequence; with a block range,
times are relative to the beginning of the selected range. The two range
arguments are mutually exclusive.

With `compat=True`, the result follows PyPulseq's five-value interface: `wave_data`,
`tfp_excitation`, `tfp_refocusing`, `t_adc`, `fp_adc`. With `compat=False` a
named result includes all seven Pulseq RF uses, per-sample ADC phases and the
1-based block index of each pulse and sample. The compatible interface
represents only excitation and refocusing pulses.

## k-space

{meth}`~pypulseqpp.Sequence.calculate_kspace` returns, in order, the k-space
location of each ADC sample `(3, n)` in 1/m, the full trajectory sampled
through ramps and at event times, the centres of the excitation and refocusing
pulses and the ADC sample times, all in seconds from the start of the selected
range. `trajectory_delay` is a per-axis timing correction in seconds, positive
advancing the gradient; `gradient_offset` is a background gradient in Hz/m.
`calculate_kspacePP` is an alias for the same calculation.

The trajectory restarts at the centre of an excitation pulse, or of a pulse
with no use recorded, and is inverted at the centre of a refocusing pulse.
{meth}`~pypulseqpp.Sequence.adc_kspace` returns the first result alone, with
without constructing the trajectory between ADC samples. The integration
algorithm and options are the same. With `readouts=(first, stop)`, two 0-based indices in
the order {meth}`~pypulseqpp.Sequence.adc_echoes` lists them, it returns the
k-space locations of the selected readouts in the trajectory of the complete
sequence. To avoid integrating the entire sequence, integration begins at the
last non-acquiring block before readout `first` that contains an excitation
pulse or an RF pulse with undefined use. A trajectory delay that shifts
gradient area from an earlier block past that pulse centre is therefore not
included. `readouts` is not combined with `block_range`.

{meth}`~pypulseqpp.Sequence.adc_echoes` returns one entry per acquiring block, with fields: the 1-based `block`, `num_samples`, `first_sample` (the column in
`adc_kspace`), `moving` (whether the span along each axis exceeds 1e-6 times the largest
span over all three axes) and `echo` (the first and last 0-based indices of
samples close to k-space centre). To compute `echo`, the method measures
distance from the origin along the moving axes and includes samples within
the minimum distance plus 1 % of the larger k-space step adjacent to the nearest
sample. The indices
are -1 for a stationary readout or a readout with fewer than two samples.
`start`, `path`, `paths`, `rotation` and `rotations` represent each
readout by its first sample and one of the distinct paths relative to that
sample, transformed by the block rotation. These fields are None if an
acquiring block also contains an excitation, a refocusing pulse or an RF
pulse with undefined use, or if more than one readout in 16 has a distinct
path.

Two integrals of the gradients are kept distinct. The unbroken integral is
the cumulative gradient area without RF resets and is the reference of the
RF and ADC shift phases. The excitation- and refocusing-aware k-space is the
one that anchors echoes. {class}`~pypulseqpp.TransformFOV` stores them as
`swept_k` and `block_k_origin`, both in 1/m in the frame of the translation,
and preserves both across consecutive ranges.

## Repetition

{meth}`~pypulseqpp.Sequence.repetition` returns `(size, start)`: blocks per
repetition, and the 1-based first block, always 1. The algorithm chooses the repetition size as follows:

1. the shortest period of the block-definition stream from the first block
   that every later block repeats, the last copy possibly cut short;
2. the shortest period dividing the table over which blocks match in duration
   and in the channels they play, any pure delay matching any other;
3. the whole sequence.

A slice acquired with its own preparation and dummy shots constitutes one
repetition. A block without a matching definition prevents detection of a
shorter definition-based period; the whole sequence is one repetition unless
the duration-and-channel criterion identifies a shorter period. A sequence with no blocks has size zero. A
`TRSize` definition shorter than the sequence, dividing it and over which the
block definitions repeat, is taken instead, so a longer hyper-TR can be
declared; any other value is ignored without warning. Nothing is written into the
sequence, and the answer is recomputed after a native mutation (a block added,
a block retimed, duplicates collapsed).

Repetition detection operates on block definitions rather than event
instances. Shots can therefore match even when their amplitudes, rotations,
shifted gradient waveforms or phase-encode steps differ. Phase encoding can
use one definition at many amplitudes. Assigning distinct RF uses to otherwise
identical pulse definitions (for example, distinguishing excitation from
refocusing) separates those definitions.

## RF power

{func}`~pypulseqpp.calc_rf_power` returns one event's energy (Hz² s), peak
power (Hz²) and RMS amplitude (Hz), as MATLAB Pulseq's `calcRfPower`, resampled
at `dt`; the energy does not depend on `dt`.
{meth}`~pypulseqpp.Sequence.calc_rf_power` returns mean power, peak power, RMS
and energy over all blocks or a 1-based inclusive `block_range`; with
`window_duration`, the result reports the maximum window energy, mean power
and RMS. Each window begins at a block boundary and includes all blocks it
overlaps; the mean power and RMS are normalised using the specified window
duration. A block that begins where a window
ends is outside it, so a window of `k` repetitions holds `k` repetitions'
pulses; block durations are summed in whole picoseconds for that comparison.
MATLAB counts that block too whenever its floating-point sum of the durations
does not exceed the window. For a dynamic pTx pulse, the amplitude is the root-sum-square of the channel
amplitudes. Channel powers therefore add without cancellation. The values are
relative: divide the RMS by gamma for tesla and the powers by gamma squared.
SAR is {func}`~pypulseqpp.safety.check_sar`.

## Field-of-view transform

{class}`~pypulseqpp.TransformFOV` takes at least one of `rotation`,
`translation`, `scale` or a 4-by-4 `transform`, which excludes the other two;
the matrix translation is specified in the output frame and is converted to
the input frame by multiplying by the transpose of its rotation. {meth}`~pypulseqpp.TransformFOV.apply_to_sequence`
applies scaling, then translation, then rotation, to a copy unless
`in_place=True`, over `block_range` (1-based, inclusive) or `time_range`,
not both.

| Operation | Frame and units |
| --- | --- |
| scale | multipliers on the channel axes; field of view scales inversely, zero disables encoding on an axis |
| translation | metres, along the channel axes; along the logical axes with `through_rotation`, where a block with rotation $R$ is moved by the gradients it plays, $R g$ |
| rotation | 3-by-3 matrix or SciPy rotation, composed after the rotation each block holds; stored as a scalar-first quaternion |

Translation modifies RF and ADC phases according to the cumulative gradient
area without RF resets. A constant gradient during a pulse or readout requires
only frequency and phase offsets; a time-varying gradient requires a phase
shape. ADC phase modulation is referenced to the beginning of the acquisition
window. Repeated readouts share a reference and one registered modulation
shape. A rotation supplied separately from the translation does not change
the translation vector. RF phase shapes store cycles; ADC
modulation and phase offsets are in radians.

A matrix of determinant -1 is played as `rotation @ diag(1, 1, -1)` after
negating the gradient on channel axis z, each block's own rotation conjugated
by that reflection (`reflected_axis` is 2). Rotation is always represented by an extension. The option
`use_rotation_extension=False`, which would require new gradient waveforms,
is not supported.

`NOSCL`, `NOROT` and `NOPOS` labels exempt blocks from scaling, rotation and
translation, evaluated from the selected range's start without inheriting
earlier values. For a nonzero translation, the gradient integral includes exempt blocks: the
k-space state depends on all preceding gradient events. A nonzero translation
updates `swept_k` and `block_k_origin`; reuse them only for consecutive
ranges, initialised to the state entering the first selected block. A block
range does not integrate the blocks before it.
{meth}`~pypulseqpp.TransformFOV.trajectories` returns `(block, (3, n))` ADC
trajectories on the channel axes from `block_k_origin`, without updating it and
without applying rotation extensions.

## Plotting

{func}`~pypulseqpp.plot.plot` needs the optional SeqEyes viewer
(`pip install 'pypulseqpp[plot]'`) and is also `Sequence.plot`.
{func}`~pypulseqpp.plot.paper_plot` draws one repetition over the others, up to
`max_underlays`, as `Sequence.paper_plot`.
{func}`~pypulseqpp.plot.plot_kspace` draws the ADC locations in 1/m after each
block's rotation.
