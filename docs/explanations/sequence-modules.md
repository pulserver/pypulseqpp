# Sequence modules and functions

```{admonition} TL;DR
:class: tldr

- A sequence module designs one part of a repetition once and reports its duration and timing centre.
- Modules compose through their centres, so echo and inversion times follow from module timing.
- A sequence function turns a documented protocol into a sequence; scripts, the command line and protocol editors drive the same definition.
```

The gradient echo was written as a loop over hand-designed events, and every number in its file followed from a few prescription parameters. An acquisition repeats a pattern of RF pulses, gradients and sampling windows once per view, and parts of that pattern recur across sequences: the same slab-selective excitation opens a spoiled gradient echo and a stack-of-stars acquisition, and the same inversion precedes an MPRAGE and an inversion-recovery spin echo. pypulseqpp designs each recurring part once, as a *sequence module*, and writes the loop over views and the prescription as a *sequence function*. This page defines both, derives how the timing of independently designed modules composes, and works one inversion-prepared example by hand. The product of either is an ordinary `.seq` file; neither exists in the file format.

## Scan loop

An MR acquisition is a loop. One *repetition* plays a fixed pattern, and the loop plays it once per view, changing only the per-view quantities: the area of a phase-encoding gradient, the angle of a readout, the RF phase. Which views are acquired, and in what order, is the subject of {doc}`sampling-and-ordering`. The pattern itself divides into three roles.

| Role | Contents | Designed from |
| --- | --- | --- |
| Excitation | RF event, selection gradient, rephaser | flip angle, time-bandwidth product, slice or slab geometry |
| Preparation | Inversion, T2 preparation, saturation, diffusion or magnetisation-transfer blocks | the contrast the preparation generates |
| Readout | Prephasing, ADC event, readout gradients, spoiling or rewinding | field of view, matrix, bandwidth, trajectory |

A sequence module designs one such part. It depends on the system limits and on physical parameters, not on the view being acquired, which belongs to the loop. A Pulseq file stores each distinct RF event, gradient event and ADC event once in a library and refers to it by identifier from every block that plays it ({doc}`pulseq-file`), so a readout played for 256 spokes is one gradient definition and 256 block references. A module follows the same economy at design time: the part is designed once and replayed.

## Sequence modules

A module owns a list of *blocks*, each a tuple of events played together, in play order. It publishes the events under names, so the loop can modify them, and it reports two times from its own start:

- `duration`, the length of its layout, the sum of its block durations;
- `center`, the module's timing reference, normally the centre of an RF pulse or an echo.

Construction runs the design once. The module builds a private sequence, adds its blocks, and publishes every event a block played under the name of the variable that held it. An event played by several blocks is published once; several distinct events of one name are published as a list in order of first appearance. The loop adds `module.blocks` to the sequence as often as the repetition requires. The blocks hold the module's event objects, so a change to one, such as a scaled phase-encoding gradient or a new RF phase offset, is seen by blocks added afterwards and leaves blocks already added unchanged.

```python
inversion = sequences.InversionPreparation(system, ...)
readout = sequences.RadialStackReadout(system, ...)
for spoke, angle in enumerate(angles):
    rotation = pp.make_rotation(angle)       # per-spoke event of the loop
    for block in readout.blocks:             # events designed once
        seq.add_block(*block)
```

The pattern is shown with the arguments and the rotation of the readout gradients left out. A readout built with `te=None` takes its shortest realisable echo time and reports the bandwidths and times it achieved after rounding to the rasters.

## Module timing

The echo time and the inversion time are defined between pulse centres, not between block boundaries. Modules therefore compose through `center`. Let a module of duration $d$ start at time $0$ and let its reference lie at $c$. Placing an inversion module, a delay block and an excitation module in sequence, the inversion time is the distance between the two RF centres:

$$
T_I = (t_{\mathrm{inv}} - t_{\mathrm{centre,inv}}) + t_{\mathrm{delay}} + t_{\mathrm{centre,exc}} ,
$$

and the delay that realises a prescribed $T_I$ is

$$
t_{\mathrm{delay}} = T_I
- (t_{\mathrm{inv}} - t_{\mathrm{centre,inv}})
- t_{\mathrm{centre,exc}} .
$$

Where:

- $T_I$ is the inversion time, from the inversion pulse centre to the excitation pulse centre (s);
- $t_{\mathrm{inv}}$ is the `duration` of the inversion module (s), including any crusher after the pulse;
- $t_{\mathrm{centre,inv}}$ is the `center` of the inversion module, measured from its start (s);
- $t_{\mathrm{centre,exc}}$ is the `center` of the excitation module, measured from its start (s);
- $t_{\mathrm{delay}}$ is the duration of the delay block between the two modules (s).

The expression does not contain the pulse durations separately: a module redesigned with a longer pulse, for instance to respect a B1 limit, gives the same $T_I$ once the delay is recomputed from its new `duration` and `center`. The delay is rounded to the block duration raster, so the achieved $T_I$ differs from the prescribed one by at most half a raster interval.

## Worked example: inversion time from module centres

The modules are those of an inversion-prepared radial acquisition on a system with 32 mT/m, 130 T/m/s, an RF dead time of 100 µs and a block duration raster of 20 µs: an `InversionPreparation` for 5 mm voxels (a 10 ms hyperbolic-secant pulse and its crusher) and a slab-selective `SpatialSelectiveExcitation` of 1 ms, flip angle 8°. The prescribed $T_I$ is 900 ms. The numbers below are those the modules report.

| Module | Blocks | $d$ | $c$ |
| --- | --- | --- | --- |
| Inversion | pulse block 10.12 ms, crusher 0.86 ms | 10.98 ms | 5.101 ms |
| Excitation | one block of 1.28 ms | 1.28 ms | 0.600 ms |

The inversion centre lies 0.1 ms (RF dead time) plus 5.001 ms (the centre of the pulse's shape) from the start of the module. The inversion ends $10.98 - 5.101 = 5.879$ ms after its centre, and the excitation centre lies 0.6 ms into its block, so

$$
t_{\mathrm{delay}} = 900 - 5.879 - 0.600 = 893.521\ \mathrm{ms}
\;\rightarrow\; 893.52\ \mathrm{ms}
$$

on the 20 µs raster. Assembling the three parts in a sequence and reading the pulse centres from the RF events gives an inversion centre at 5.101 ms and an excitation centre at $10.98 + 893.52 + 0.6 = 905.100$ ms, so $T_I = 899.999$ ms, which agrees with the prescription to within the 1 µs of the pulse's sample grid.

```{figure} ../generated/figures/inversion_time_from_module_centres.png
The three parts of the inversion time, each on its own time axis since the delay is a hundred times longer than either module. The orange line marks `center` of each module and the grey line the end of the inversion module; the two arrows are the terms of $t_{\mathrm{delay}}$ that come from the modules.
```

## Sequence functions

A *sequence function* is a complete acquisition as a callable, `sequence(system, **protocol)`. `system` is the {class}`~pypulseqpp.Opts` under which the sequence is designed. A function designed for lower gradient or slew limits lowers it with {func}`~pypulseqpp.cap_system`, which never raises a limit. The keyword arguments are the *protocol*: field of view, matrix, echo and repetition times, flip angle, sampling order. Each is documented, with its unit, in the NumPy `Parameters` section of the docstring, and {func}`~pypulseqpp.sequences.protocol_parameters` reads the name, type, default, unit, choices and description of each from the signature and docstring. The protocol is therefore read from the function and not stored separately, so a script, the command line and a protocol editor drive one definition, and a parameter added to the signature appears in each.

The function body has a fixed order. Before the loop it designs the modules and computes the view arrays. The loop adds blocks, one repetition per view, and writes the encoding labels `LIN`, `PAR`, `ECO`, `SEG`, `REP` and `SET`. After the loop it sets the definitions, such as `TE` and `TI`, that reconstruction reads from the file.

A function returns a {class}`~pypulseqpp.Sequence`, or, when the scan has prescans, a list of sequences in play order. {func}`~pypulseqpp.io.write` writes the list as files joined by `NextSequence`, and the chain represents one acquisition. Each file keeps one period for {meth}`~pypulseqpp.Sequence.repetition` and the analyses built on it. The duration of the chain is the sum of the durations of its files.

Prescription constraints are checked while the sequence is designed: an echo time shorter than the readout admits is refused. A value the design chooses, such as the shortest echo time for `te=None`, is written to the definitions, and prescribing the written value designs a sequence that writes the same one.

The gradient echo is a shipped sequence function, {func}`~pypulseqpp.sequences.gre2D_sequence`, whose defaults are the scan of the previous pages:

```pycon
>>> from pypulseqpp import sequences
>>> protocol = sequences.protocol_parameters(sequences.gre2D_sequence)
>>> print(protocol["slice_thickness"].default, protocol["slice_thickness"].unit)
0.005 m
>>> print(protocol["n_y"].default, protocol["flip_angle_deg"].default)
128 12.0
>>> seq = sequences.gre2D_sequence(te=None, tr=20e-3)
>>> print(seq.get_definition("TE"), seq.get_definition("TR"))
[0.00334] [0.02]
```

- The protocol is read from the signature and the docstring: the slice thickness carries its default and its unit without a separate table.
- `te=None` asks for the shortest echo time the readout admits. The function designs it, 3.34 ms, and writes it to the definitions, so prescribing `te=0.00334` designs the same sequence.
- Changing `slice_thickness` or `n_y` redesigns the slice gradient, the rephaser, the phase encoder and the delays in one call, the chain of arithmetic {doc}`pulseq-file` ended on.

## An inversion-prepared train

```{figure} ../generated/figures/modules_in_one_train.png
One inversion and the start of its radial train. The loop adds `inversion.blocks`, a delay placed from the modules' `duration` and `center`, and `readout.blocks` once per spoke, the readout's blocks opening with the excitation. Each module's RF is drawn to its own peak, since the inversion pulse is much stronger than the excitation.
```

## Limits

A module fixes waveform and timing design and leaves the per-view encoding to the loop. Three consequences follow.

- A module is not a scheduler. It states `duration` and `center`; the delay between modules, the number of repetitions and their order are decisions of the sequence function.
- Changes to an event template do not rewrite the module's stored sequence. The analyses forwarded to it (`calculate_kspace`, `check_timing`, `paper_plot`, `test_report`, `waveforms_and_times`) describe the layout as constructed.
- A module designs against the system limits it is given. A pulse that exceeds `max_b1` is lengthened by the excitation and preparation modules with the flip angle held, so `duration`, `center` and every timing computed from them change; the delay is computed after construction for that reason.

## Conventions

- Times of a module, `duration` and `center`, are in seconds from the start of its first block.
- Block durations are multiples of the system's `block_duration_raster`; a delay computed from centres is rounded to it.
- Protocol parameters state their unit in the first sentence of their description, in SI units except where the parameter name carries another (`flip_angle_deg`, `readout_bandwidth_hz`).
- A module publishes events under the names of its constructor's local variables; a published name that collides with a module attribute is reachable as `events.<name>`.

## Wrapping up

A sequence function turns a protocol into a file that plays: every event fits the system limits it was designed under, and every time lies on a raster. That is not the same as a file that may be played. The rephaser of the gradient echo reaches 30.5 mT/m on one axis, and a rotated prescription combines axes; fast gradient switching can stimulate nerves; the RF deposits power in the patient. {doc}`safety-checks` evaluates these limits on the sequence as written.

```{note}
API: {class}`~pypulseqpp.sequences.SequenceModule`, {class}`~pypulseqpp.sequences.RfModule`, {class}`~pypulseqpp.sequences.SpatialSelectiveExcitation`, {class}`~pypulseqpp.sequences.InversionPreparation`, {class}`~pypulseqpp.sequences.T2Preparation`, {class}`~pypulseqpp.sequences.RadialStackReadout`, {func}`~pypulseqpp.sequences.protocol_parameters`, {class}`~pypulseqpp.sequences.ProtocolParameter`, {doc}`../api/modules`. Rules and formulas: {doc}`../developer-guide/internals/sequence-modules`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/08_sequence_functions`, {doc}`../generated/gallery/01-course/09_sequence_modules`.
```
