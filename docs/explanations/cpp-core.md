# C++ core

```{admonition} TL;DR
:class: tldr

- The Pulseq block table and event libraries are stored in compact native arrays behind the Python interface.
- Native loops reduce the cost of insertion and analysis of large sequences.
- Copy-on-write snapshots and a revision counter preserve consistent results as the sequence is edited.
```

Long MRI acquisitions can contain hundreds of thousands or millions of
Pulseq blocks. In a Python object-based representation, storage and
interpreted per-block operations become significant computational costs.
pypulseqpp retains the PyPulseq authoring interface while storing and
analysing the sequence in a C++ core.

## Sequence storage

The Pulseq representation separates the sequence into a block table, event
libraries and a shape library. The block table contains one row per block
with event identifiers and a duration. The event and shape libraries
contain the event parameters and waveform samples, respectively.
Identical library entries can be shared by different blocks after
deduplication.

Internally, each block is represented by eight 32-bit integers (RF, three
gradients, ADC, extension chain, rotation and RF shim) and a 64-bit duration.
The rotation and RF-shim identifiers are stored in addition to the event
columns present in the Pulseq file. The block table and durations therefore
occupy

$$
M_{\mathrm{table}} = N(8\cdot4+8)\ \mathrm{bytes} = 40N\ \mathrm{bytes},
$$

where $N$ is the number of blocks and $M_{\mathrm{table}}$ is the size of
their active table entries, excluding library storage and unused capacity.
A million blocks occupy 40 MB in these two arrays. The additional library
storage depends on the number and size of distinct events and shapes,
which need not increase in proportion to the number of blocks.

Blocks and library identifiers start at 1; zero denotes an absent event.
The six-column block table exposed to Python contains RF, $G_x$, $G_y$,
$G_z$, ADC and the extension-chain identifier. Durations are in seconds,
quantized to the block-duration raster.

## Per-block computational cost

For a design loop that adds $N$ blocks, and an analysis that requires one
pass through the blocks, their time costs can be expressed approximately as

$$
T_{\mathrm{design}}=N(t_{\mathrm{design}}+t_{\mathrm{add}}),
\qquad
T_{\mathrm{analysis}}=N\,t_{\mathrm{block}}.
$$

Here $T_{\mathrm{design}}$ and $T_{\mathrm{analysis}}$ are elapsed times (s);
$t_{\mathrm{design}}$ is the mean cost of constructing the events for one
block in the design script, $t_{\mathrm{add}}$ the mean insertion cost, and
$t_{\mathrm{block}}$ the mean analysis cost per block (s). The costs of
individual blocks can differ, particularly with arbitrary gradient waveforms.

The native core reduces $t_{\mathrm{add}}$ by registering a block's events
and appending its row in a single native call. Analysis routines such as
timing, waveform calculation and gradient checks iterate over the native
tables, reducing $t_{\mathrm{block}}$. The sequence design itself remains
the computation of the user's Python script and incurs
$t_{\mathrm{design}}$.

```{figure} ../generated/figures/block_loop_time.png
Time to insert one trapezoid per block in pypulseqpp and PyPulseq, measured
when the documentation is built. Both times increase approximately linearly
with the number of blocks; their slopes represent the insertion cost for
this example on the machine used to generate the figure.
```

## PyPulseq interoperability

The native representation is independent of the Python interface. Standard
authoring operations such as `make_trapezoid`, `make_sinc_pulse` and
`Sequence.add_block` retain the supported PyPulseq event conventions and
signatures. A Python `Sequence` object provides access to the underlying
native sequence. Supported upstream functions that require Python
namespaces receive converted events; event results are converted back to
the compiled representation. Not every upstream function is supported.

## Sequence snapshots and derived results

Analysis may need an array of the block table while sequence design
continues. Copying the table on every read would scale with its size;
instead, a returned array shares storage with the sequence at the time it
is obtained. A mutation that would alter or invalidate an existing array
detaches the sequence's storage before writing. The array thus remains a
snapshot of the original values and remains valid after the sequence
is modified or deleted. Appending within existing capacity does not
alter the values visible in a snapshot.

A separate mechanism applies to results derived from the sequence, such as
the total duration. The native sequence records a monotonically increasing
edit counter $e$. A derived result computed at revision $e_{\mathrm{record}}$
is current when

$$
e_{\mathrm{record}}=e.
$$

Comparing these dimensionless counters is independent of the number of
blocks. The edit counter is not the Pulseq file format revision.

For example, consider two repetitions of three blocks: a slice-selective
excitation, a readout with 64 ADC samples and a delay of 1 ms. The two
repetitions initially have separate library identifiers for equal events.
Deduplicating the libraries renumbers the table so that corresponding
blocks in the two repetitions reference the same events. The repetition
can then be identified from the repeated rows.

The durations array obtained before editing block 1 retains its original
values when the duration of that block is set to 2 ms. The sequence's
current durations array contains the new value and the edit invalidates its
previously recorded total duration.

```{figure} ../generated/figures/block_table_and_snapshot.png
The block table of a six-block sequence before and after deduplication
(left and centre). The event identifiers become identical across the two
repetitions. The held durations array retains the original values after
the duration of block 1 is modified (right).
```

The native implementation, including its storage invariants and cache
invalidation rules, is described in the internals reference.

```{note}
API: {class}`~pypulseqpp.Sequence`, {class}`~pypulseqpp.Opts`,
{meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.remove_duplicates`,
{meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.write`,
{meth}`~pypulseqpp.Sequence.write_binary`, {doc}`../api/sequence`.
Rules and formulas: {doc}`../developer-guide/internals/cpp-core`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`,
{doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
