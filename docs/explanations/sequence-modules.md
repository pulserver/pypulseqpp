# Sequence modules and functions

A gradient-echo, an MPRAGE and a stack-of-stars share their excitations,
inversions and readouts. pypulseqpp designs each part once, as a module, and
leaves the loop over views to the sequence function. Neither is part of the
file format: what they produce is an ordinary `.seq` file. Which views are
acquired, and in what order, is the subject of
{doc}`sampling-and-ordering`.

## Repetition structure of a sequence

An MR acquisition is a loop. One repetition plays a fixed pattern of RF pulses, gradients and sampling windows, and the loop plays it once per view, changing only the per-view quantities: the area of a phase-encoding gradient, the angle of a readout, the RF phase. Parts of the pattern recur across sequences. A slab-selective excitation is the same pulse and selection gradient in a spoiled gradient echo, a stack-of-stars acquisition and an inversion-prepared 3D acquisition. A non-selective inversion precedes the readout of an MPRAGE and of an inversion-recovery spin echo. Three roles cover these parts.

| Role | Contents | Designed from |
| --- | --- | --- |
| Excitation | RF event, selection gradient, rephaser | flip angle, time-bandwidth product, slice or slab geometry |
| Preparation | Inversion, T2 preparation, saturation, diffusion or magnetisation-transfer blocks | the contrast the preparation generates |
| Readout | Prephasing, ADC event, readout gradients, spoiling or rewinding | field of view, matrix, bandwidth, trajectory |

A sequence module is the design of one such part. It depends on the system limits and on physical parameters, not on the view being acquired, which belongs to the loop ({doc}`sampling-and-ordering`). The package ships modules for every role, and the pages under {doc}`../api/modules` list them.

## Designing events once

A Pulseq file defines each distinct RF pulse, gradient and ADC event once, in a library, and refers to it by identifier from every block that plays it. A readout that is played for 256 spokes is therefore one gradient definition and 256 block references. The format and the library are described in {doc}`pulseq-file`.

A module follows the same economy at design time. Its construction runs the design once: the module builds a private sequence, adds its blocks, and publishes every event a block played under the name of the variable that held it. An event played by several blocks is published once; several distinct events of one name become a list in the order they appear. The loop then adds `module.blocks` to the sequence as often as the repetition requires. Since the blocks hold the module's event objects, a change to one, such as a scaled phase-encoding gradient, is seen by the blocks added afterwards; blocks already added are unchanged.

```python
inversion = sequences.InversionPreparation(system, ...)
readout = sequences.RadialStackReadout(system, ...)
for spoke, angle in enumerate(angles):
    rotation = pp.make_rotation(angle)       # per-spoke event of the loop
    for block in readout.blocks:             # events designed once
        seq.add_block(*block)
```

The code shows the pattern, with arguments and the rotation of the readout gradients left out; {doc}`../generated/gallery/01-course/09_sequence_modules` runs a complete one.

## Timing reference of a module

A module reports its `duration`, the sum of its block durations, and `center`, a time in seconds from its start, normally the centre of an RF pulse or an echo. Timing between modules is stated from centres, since the echo time and the inversion time are defined between pulse centres and not between block boundaries. For an inversion of duration $t_{\mathrm{inv}}$ with centre $t_{\mathrm{centre,inv}}$, followed by an excitation with centre $t_{\mathrm{centre,exc}}$, the delay that gives an inversion time $T_I$ is

$$
t_{\mathrm{delay}} = T_I
- (t_{\mathrm{inv}} - t_{\mathrm{centre,inv}})
- t_{\mathrm{centre,exc}} .
$$

For $T_I = 1000$ ms, an inversion that ends 12 ms after its centre and an excitation centred 3 ms into its first block, the delay is $1000 - 12 - 3 = 985$ ms. The expression is independent of the pulse durations, so a module redesigned with a longer pulse, for instance to respect a B1 limit, still gives $T_I$ once the delay is recomputed from the new durations and centres.

## Sequence functions and protocol parameters

A sequence function is a complete acquisition as a callable, `sequence(system, **protocol)`. `system` is the {class}`~pypulseqpp.Opts` under which the sequence is designed; a function designed for lower gradient or slew limits lowers it with {func}`~pypulseqpp.cap_system`, which never raises a limit. The keyword arguments are the protocol: field of view, matrix, echo and repetition times, flip angle and sampling order. Each is documented, with its unit, in the NumPy `Parameters` section of the docstring, and {func}`~pypulseqpp.sequences.protocol_parameters` reads the name, type, default, unit, choices and description of each from the signature and docstring. Because the protocol is read from the function and not stored separately, a script, the command line ({doc}`../api/cli`) and a protocol editor all drive one definition, and a parameter added to the signature appears in each.

The function returns a {class}`~pypulseqpp.Sequence`, or, when the scan has prescans, a list of sequences in play order, which {func}`~pypulseqpp.io.write` writes as files linked by `NextSequence`. Before the loop the body designs the modules and computes the view arrays; the loop adds blocks and writes the encoding labels `LIN`, `PAR`, `ECO`, `SEG`, `REP` and `SET`; after the loop the function sets the definitions, such as `TE`, that reconstruction reads from the file.

Prescription constraints are checked while the sequence is designed. A function refuses an echo time shorter than its readout admits, and the definitions it writes reproduce the same design when it is called with them again.

## Modules in one train

```{figure} ../generated/figures/modules_in_one_train.png
One inversion and the start of its radial train, built from lesson 9's
modules. The loop adds `inversion.blocks`, a delay, and `readout.blocks` once
per spoke, the readout's blocks opening with the excitation; each module's RF
is drawn to its own peak.
```

## Module timing reference

`center` is the module's timing reference in seconds from its start, usually
an RF pulse centre or an echo. For an inversion module followed by an
excitation module, the delay that gives an inversion time $T_I$ is

$$
t_{\mathrm{delay}} = T_I
- (t_{\mathrm{inv}} - t_{\mathrm{centre,inv}})
- t_{\mathrm{centre,exc}},
$$

so the timing composes through pulse centres and does not depend on where the
blocks begin or end.

## Event templates

A published event is a template: the loop sets an RF phase offset or scales
a phase-encode gradient on it, and adds the blocks. Blocks already added to a
sequence are not changed. A readout built with `te=None` takes its shortest
realizable echo time, and the module reports the bandwidths and times it
achieved after rounding them to the rasters.

## Sequence chains

Each file of a chain keeps one period for
{meth}`~pypulseqpp.Sequence.repetition` and the analyses built on it, while
`NextSequence` joins the files into one acquisition. The files are named as
{func}`~pypulseqpp.io.write` describes.

```{note}
API: {class}`~pypulseqpp.sequences.SequenceModule`, {class}`~pypulseqpp.sequences.RfModule`, {class}`~pypulseqpp.sequences.SpatialSelectiveExcitation`, {class}`~pypulseqpp.sequences.InversionPreparation`, {class}`~pypulseqpp.sequences.T2Preparation`, {class}`~pypulseqpp.sequences.RadialStackReadout`, {func}`~pypulseqpp.sequences.protocol_parameters`, {class}`~pypulseqpp.sequences.ProtocolParameter`, {doc}`../api/modules`. Rules and formulas: {doc}`../developer-guide/internals/sequence-modules`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/08_sequence_functions`, {doc}`../generated/gallery/01-course/09_sequence_modules`.
```
