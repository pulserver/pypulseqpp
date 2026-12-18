# Sequence module and function internals

Implementation details and interfaces of sequence modules and sequence
functions. For the conceptual overview, see
{doc}`../../explanations/sequence-modules`.

## Sequence modules

A {class}`~pypulseqpp.sequences.SequenceModule` designs a reusable group of blocks independently of the acquisition loop.
Each module contains block tuples, named mutable event templates and a timing
reference.

```text
SequenceModule
├── blocks: [(event, ...), ...]
├── events: named mutable event templates
└── center: timing reference (s)
```

| Module family | Blocks and events | Responsibility |
| --- | --- | --- |
| Excitation | RF event, selection gradient, rephaser | Excitation or refocusing geometry and pulse timing. |
| Preparation | RF and gradient preparation blocks | Inversion, T2 preparation, saturation, diffusion, or magnetisation transfer. |
| Readout | Prephasing, ADC event, readout gradients, rewinding or spoiling | Echo timing, acquisition bandwidth, and sampling trajectory. |

Every excitation and preparation module is an
{class}`~pypulseqpp.sequences.RfModule`, which adds `sim_rf`, the
off-resonance simulation of the module's pulse, by default the first RF event
in block order.

### Construction

A subclass implements `init_module`, assigns `self.seq` (a
{class}`pypulseqpp.Sequence`; an upstream `Sequence` is refused), adds blocks to
it, and sets `center` when the module is timed against something other than its
start. Assigning `seq` enables recording of the identities of events and the block
tuples added during construction. A module that assigns no `seq`, or adds no blocks, raises
`TypeError`. The constructor forwards its arguments to `init_module`, and
`inspect.signature` and the class docstring report that method's parameters,
including the explicit keyword parameters forwarded to the parent class's
`init_module`. Define common parameters in the base module; subclasses can
restrict that interface.

### Publication

After `init_module` returns, the constructor inspects the local variables of
each `init_module` call in the class hierarchy. A local variable referring to
an event added to a block becomes an attribute of the module and of
`events`. The innermost frame is processed first; a subclass's binding has
precedence when both a subclass and its base class use the same name.

- Repeated references are deduplicated by identity: one distinct object
  becomes a scalar event, several become a list in first-seen order.
- `register(name=event)` publishes events not added to a block and preserves the
  supplied structure, including one-element lists; it takes precedence over
  automatic names.
- `publish()` publishes the caller's locals, for construction helpers whose
  locals are not captured automatically.
- A module with no published events emits a warning. A name collision between
  a published event and a module attribute emits a warning as well. The
  existing module attribute takes precedence, and the event remains accessible
  as `events.<name>`.

### Module interface

`blocks` returns a copy of the block tuples in play order, holding the
original event objects. Modifying the event objects changes the templates used in subsequent
`add_block` calls, not the events already stored in the sequence. Therefore,
methods forwarded to `seq` (`calculate_kspace`, `check_timing`,
`paper_plot`, `test_report`, `waveforms_and_times`) analyse the original
module layout. `duration` is summed from the blocks unless the
module derived its timing analytically and assigned it. An unknown attribute
raises `AttributeError` naming the module.

### Representation boundary

Module construction separates the fixed waveform and timing design from the
per-view encoding. This mirrors the Pulseq distinction between event
definitions and playout instances, described in {doc}`../../explanations/pulseq-file`.
Sampling order and repetition structure belong to the sequence function.

## Sequence functions

A complete sequence is designed from the system limits and a prescription: the
field of view, matrix, timing, flip angle and sampling order of the
acquisition. A sequence function exposes this design through a callable shared by
Python scripts, command-line tools and protocol editors.

The signature is `sequence(system, **protocol)`. `system` is the
{class}`~pypulseqpp.Opts` used for sequence design. If the sequence requires lower gradient or slew-rate limits, it caps
`system` using
{func}`~pypulseqpp.cap_system`, which never raises a limit. The keyword
parameters after `system` are the protocol, and each states its unit in its
description. The function returns a {class}`~pypulseqpp.Sequence`, or, for a
scan with prescans, a list of sequences in play order. A new example module
exposes the sequence function as `main`, which also allows the module
itself to be called.

| Concern | Sequence function |
| --- | --- |
| Prescription | Keyword parameters after `system`, documented in the Parameters section |
| System limits | `system`, capped to the design's limits with `cap_system` |
| Modules, timing and sampling arrays | The body, before the loop |
| Sampling order | The loop |
| One repetition | The body of the loop |
| Pulseq definitions required by reconstruction | `set_definition` after the loop |
| Prescans | The elements of the returned list before the main sequence |

The Python module of a shipped sequence defines its design limits as the
constants `MAX_GRAD` (mT/m) and `MAX_SLEW` (T/m/s). Changing one redesigns the
gradient waveforms and may alter echo spacing, acquisition duration and the
constraint estimates.

A pulse duration constant such as `PULSE_DURATION` specifies the nominal
design duration. The applicable peak B1 limit is `MAX_B1_DERATE` times
`system.max_b1`, or `system.max_b1` itself if the system has already been
derated by `apply_system_derates`. If a pulse exceeds that limit, the
selective and non-selective excitation and refocusing modules lengthen it
while preserving its flip angle and time-bandwidth product. The module
reports the achieved `pulse_duration`, blocks and RF centre, which the
sequence uses to calculate feasible TE and TR. The spectral, two-dimensional
and multiband designs preserve the requested duration, since duration
determines their selectivity.

The sum of `segment_dead_time` and `segment_ringdown_time` defines the
gradient-free interval required at the end of a readout repetition. These
are the pge2 names for the dead time at the beginning of a stored segment
and the ringdown time at its end. RF pulses and ADC samples must also end
`rf_ssp_clearance` and `adc_ssp_clearance`, respectively, before this
interval. A scanner that requires these idle intervals at segment boundaries
needs them when executing consecutive segments. The line, EPI, non-Cartesian
and FSE readout modules extend `wait_tr` as necessary to meet the requirement,
so their minimum TR and `duration` include it. If the sequence function
uses its own terminal delay for each shot, that delay includes the required
interval. Balanced SSFP readouts end the rewinding gradients this interval
before the next excitation and extend the encoding window by the same amount,
maintaining TE = TR/2. When the rewinding gradients determine minimum TR,
that minimum increases by twice the required interval. ZTE readouts use
`wait_close` at the end of each shell.

For adiabatic pulses, duration determines sweep rate. At fixed sweep
bandwidth, the peak B1 required for the specified adiabaticity at the centre
of the sweep scales as
$\sqrt{\mathtt{adiabaticity}/\mathtt{duration}}$, so
`InversionPreparation` and `T2Preparation` lengthen a pulse above the limit
with its adiabaticity and bandwidth held (for a hyperbolic-secant pulse, divide `beta` by the stretch factor and
multiply `mu` by it). This preserves the inversion profile across B1 and
off-resonance. Relaxation during the sweep, which
{func}`~pypulseqpp.sim_rf` does not model, increases with pulse duration, as do the achievable minimum TI and
preparation echo time. The duration is therefore capped at
`ADIABATIC_MAX_STRETCH` times the nominal design duration. If the peak B1
limit still cannot be met, adiabaticity is reduced, but not below
`ADIABATICITY_FLOOR` times the nominal adiabaticity. At 0.7 times nominal B1,
the example below shows better inversion across the passband at the floor
than at half the nominal adiabaticity. If neither adjustment suffices, the
module rejects the requested design.
`InversionPreparation` publishes the achieved `pulse_duration` and
`adiabaticity`. `T2Preparation` publishes both quantities for the half
passages and the refocusing pulse.

```{figure} ../../generated/figures/adiabatic_inversion_under_b1_limit.png
The default hyperbolic-secant inversion with no limit, under 11.2 µT
(lengthened), under 9.5 µT (at the stretch ceiling, adiabaticity lowered), and
at half its adiabaticity. Left, the envelopes; right, the highest $M_z$ each
leaves over ±250 Hz as the transmit field is scaled, the band 0.7 to 1.3
shaded.
```

### Protocol

A parameter's type and default come from its annotation and default value, and
its unit, choices and description from the NumPy-style Parameters section.
Write the unit in parentheses in the first sentence of a parameter
description, as in `Echo time (s).`. List permitted string values in braces in
the documented parameter type. For parameters that accept `None`, the design can determine the value. {func}`~pypulseqpp.sequences.protocol_parameters` returns one
{class}`~pypulseqpp.sequences.ProtocolParameter` per keyword parameter, in
signature order for presentation by a protocol editor. For a built-in sequence
module, pass its `main` function to the metadata extractor.

{func}`pypulseqpp.cli.run` derives one command-line option from each scalar
keyword parameter and takes its help text from the first sentence of the
parameter's description. The limit options `--max-grad-mtm` (mT/m) and
`--max-slew-tm-s` (T/m/s) build the `Opts` passed as `system`, and the result
is written with {func}`~pypulseqpp.io.write`.

(encoding-labels)=

### Encoding labels

A loop records encoding indices with Pulseq label extensions. The principal
labels are `LIN`, `PAR`, `ECO`, `SEG`, `REP` and `SET`. Label values persist across blocks until a label event changes them. The
sequence therefore only needs label events for values that change. {class}`~pypulseqpp.sequences.Labels` holds
that state: calling it with the new value of each label returns the events to
add to the block. An unchanged value produces no event. A change equal to the label's previous
change produces an INC event, and any other change produces a SET event.
{meth}`~pypulseqpp.Sequence.evaluate_labels` recovers the ADC order directly
from the sequence, so sampling figures can use the implemented acquisition
order rather than reconstructing it from the prescription.

### Prescans and chains

A prescan is a sequence played before the main sequence, such as a calibration
acquisition. {func}`~pypulseqpp.io.write` writes the list as separate
files: the first at the given path, and each later one beside it as
`<stem>_<Name>.seq`, where `Name` is the sequence's `Name` definition, or its
position in the list, counted from 0 at the first, when it has none. A later
file with a name already used in the chain is written as
`<stem>_<Name>_<position>.seq`, so every sequence has a file of its own. Each
file but the last names the next with `NextSequence`. The chain represents one
acquisition while each file keeps one period for
{meth}`~pypulseqpp.Sequence.repetition` and the analyses that use it.
{func}`~pypulseqpp.sequences.chain_duration` is the sum of the durations of the
sequences in the chain.

### Prescription checks

Calling a sequence function designs every block, and the number of blocks grows
with the matrix. An infeasible prescription, such as an echo time shorter than the minimum
allowed by the readout timing, raises `ValueError`. The call does not
evaluate the waveforms against gradient, PNS or SAR limits, which take the
designed sequence ({doc}`../../explanations/safety-checks`).

The function stores the achieved prescription in the Pulseq definitions
after the loop. A value the design chooses, such as the shortest echo time for
`te=None`, is recorded as `TE`, and prescribing the recorded value as `te`
designs a sequence that records the same `TE`. The receiver bandwidth as
designed is the reciprocal of the dwell time of the ADC events, which is
rounded to the ADC raster.
