# C++ core

```{admonition} TL;DR
:class: tldr

- The sequence is stored as compact native tables behind the PyPulseq interface.
- Copy-on-write snapshots let arrays of the block table coexist with a growing sequence.
- An edit counter tells whether a derived result is still current.
```

The gradient echo has 512 blocks, and every check of {doc}`safety-checks` reads all of them. A clinical protocol reaches far more. A PyPulseq script builds a sequence from Python objects, and a sequence of $10^{6}$ blocks, one per gradient raster step of a volumetric or non-Cartesian acquisition, makes the object count and the interpreted loops over it the limit of the workflow. pypulseqpp keeps the PyPulseq vocabulary and stores the sequence as tables in a compiled core. This page derives the size of that representation, the three ways an object model scales with the block count, and the two mechanisms, copy-on-write snapshots and an edit counter, that let arrays and derived results coexist with a design loop that keeps appending.

## Sequence tables

A *block* is the unit of the Pulseq model described in {doc}`pulseq-file`: at most one RF event, one event per gradient axis, one ADC event and a chain of extensions, played together for a duration. A sequence of $N$ blocks reduces to three kinds of data:

- the *block table*, one row of event identifiers and one duration per block;
- the *event libraries* (RF, trapezoid and arbitrary gradients, ADC, extensions), one row per distinct event;
- the *shape library*, one sample array per distinct waveform.

Only the block table grows with the scan. Each row of the table holds eight 32-bit integers: the identifiers of the RF event, the three gradient events, the ADC event and the extension chain, which are the six columns a file carries, followed by the identifier of the block's rotation and of its RF shim. The durations form a separate array of 64-bit floats. The storage of the table is therefore

$$
M_{\mathrm{table}} = N\,(8 \cdot 4 + 8)\ \text{bytes} = 40\,N\ \text{bytes},
$$

Where:

- $M_{\mathrm{table}}$ is the memory held by the block table and the durations, in bytes;
- $N$ is the number of blocks;
- $8$ is the number of integer columns per row, $4$ the bytes of one 32-bit integer, and the final $8$ the bytes of one 64-bit duration.

Thus $N = 10^{6}$ takes 40 MB in two contiguous buffers that analysis reads in order. The libraries do not enter $M_{\mathrm{table}}$: after equal events are merged they hold one row per distinct event, which is the size of one repetition (the period reported by {meth}`~pypulseqpp.Sequence.repetition`), however many times it plays. Identifiers are 1-based and zero denotes the absence of an event on that channel.

## Memory and time cost

PyPulseq holds the same data as Python objects: each event is an object with attributes, blocks are entries of dictionaries keyed by block number, and every inserted block is converted, checked and registered by interpreted code. Three costs follow, each growing with $N$:

$$
T_{\mathrm{design}} = N\,(t_{\mathrm{design}} + t_{\mathrm{add}}), \qquad T_{\mathrm{analysis}} = N\,t_{\mathrm{block}},
$$

Where:

- $T_{\mathrm{design}}$ is the time of the design loop that builds the sequence, in s;
- $t_{\mathrm{design}}$ is the time the user's script spends per block creating events, in s;
- $t_{\mathrm{add}}$ is the time of inserting one block, in s: a few interpreted function calls in an object model, one native call here;
- $T_{\mathrm{analysis}}$ is the time of one pass over a finished sequence (total duration, timing check, waveforms, a safety check), in s;
- $t_{\mathrm{block}}$ is the cost per block of that pass, in s: an interpreted loop over objects in an object model, a loop over the contiguous table in compiled code;
- $N$ is the number of blocks.

The third cost is memory, $M \propto N$ with the footprint of several Python objects per block instead of 40 bytes. Compiled code removes $t_{\mathrm{add}}$ and reduces $t_{\mathrm{block}}$ for every pass over the whole table, where the work is regular. $t_{\mathrm{design}}$ remains: the loop that designs the sequence is the user's script.

```{figure} ../generated/figures/block_loop_time.png
Time of a loop adding one trapezoid block per iteration against the number of blocks, in pypulseqpp and in PyPulseq when it is installed. Both curves grow linearly with the number of blocks; the separation between them is the per-block insertion cost. Measured when the page is built, so the absolute times depend on the machine.
```

## PyPulseq interface

A PyPulseq script calls a fixed vocabulary: `Opts`, `make_trapezoid`, `make_sinc_pulse`, `Sequence.add_block` and so on. pypulseqpp provides these names and signatures over the compiled store, so replacing the import is the only change a script needs. The `Sequence` a script holds is a handle on native data. A call such as `add_block` converts the event objects it receives once, registers them in the libraries and appends one row, in a single native call.

A function that stays PyPulseq's own, such as an event designer without a replacement here, receives the events as plain namespaces, and the events in its result are converted back, so scripts mix the two. A name that is deliberately not provided raises an error that states the reason and the replacement.

## Snapshots of the block table

Analysis wants the block table as an array without a copy of $N$ rows, while a design loop keeps appending. The two conflict when an array points into a buffer that the next insertion may reallocate or overwrite. The store resolves this by *copy-on-write*. A returned array shares the buffer and holds one reference to it. Before a write, the store inspects the reference count $r$ of the buffer:

$$
\text{write} \;\Rightarrow\; \begin{cases} \text{in place}, & r = 1,\\ \text{copy the buffer, then write the copy}, & r > 1. \end{cases}
$$

Where:

- $r$ is the number of owners of the buffer: the store itself, plus one for every array taken from it that is still alive.

An array therefore shows the table as it was when it was taken, remains valid while the table grows and after the sequence is deleted, and costs nothing while no array is out. Appending is the common write, and it can only disturb an array if the buffer is reallocated, so the store compares the buffer's capacity with the size after the append and checks for sharing only when the table has to grow.

## Edit counter

Results derived from the table are expensive and requested repeatedly. The store increments a counter $e$ at every edit, and a record of a derived result stores the counter at which it was made:

$$
\text{current} \iff e_{\mathrm{record}} = e,
$$

Where:

- $e$ is the number of edits of the sequence, non-decreasing and unrelated to the revision of the file format;
- $e_{\mathrm{record}}$ is the value of $e$ when the result was recorded.

Checking costs one comparison, however many blocks changed and without any bookkeeping on the per-block path. The record of the sequence's total duration, which the timing check writes into the `TotalDuration` definition, is held this way: adding or rewriting a block, setting a duration or scaling an axis invalidates it. Other native results, such as the repetition, are cached in the core and dropped by the mutations that affect them.

## Worked example

Two repetitions of a slice-selective excitation, a readout and a delay are added block by block. The excitation block holds a 90 degree sinc pulse and its slice-select gradient, the readout a trapezoid on $x$ and a 64-sample ADC window, and the delay is 1 ms. Each call to `add_block` registers the events it receives and appends one row:

$$
\begin{array}{c|cccccc}
\text{block} & \mathrm{RF} & G_x & G_y & G_z & \mathrm{ADC} & \mathrm{ext}\\ \hline
1 & 1 & 0 & 0 & 1 & 0 & 0\\
2 & 0 & 2 & 0 & 0 & 1 & 0\\
3 & 0 & 0 & 0 & 0 & 0 & 0\\
4 & 2 & 0 & 0 & 3 & 0 & 0\\
5 & 0 & 4 & 0 & 0 & 2 & 0\\
6 & 0 & 0 & 0 & 0 & 0 & 0
\end{array}
$$

Where:

- each row is one block and each entry the 1-based library identifier of the event played on that channel, zero meaning none;
- identifiers $2$, $3$, $4$ in the RF, slice-select, readout gradient and ADC columns of blocks 4 and 5 are the second registration of events equal to those of blocks 1 and 2.

Registration does not search for equal events, so the second repetition creates its own rows. Collapsing the libraries ({meth}`~pypulseqpp.Sequence.remove_duplicates` with `in_place=True`) merges the equal rows and renumbers the table, whose rows 4 to 6 become copies of rows 1 to 3. The libraries then hold one RF event, two gradients (slice select and readout) and one ADC event, and {meth}`~pypulseqpp.Sequence.repetition` reports a repetition of 3 blocks starting at block 1. The table occupies $6 \cdot 40 = 240$ bytes by $M_{\mathrm{table}}$.

The durations are $(1.4, 1, 1, 1.4, 1, 1)$ ms: the excitation block lasts as long as its pulse and slice-select gradient with their dead times. With this array held, rewriting the duration of block 1 to 2 ms writes into a copy of the durations ($r = 2$): the held array keeps $1.4$ ms for block 1, while the table reads $2$ ms. The write increments $e$ by one, so a recorded total duration is no longer current.

```{figure} ../generated/figures/block_table_and_snapshot.png
Block table as added (left) and after the libraries are collapsed (centre), shaded where an event is played. The identifiers of blocks 4 and 5 fall to those of blocks 1 and 2, which makes the repetition of three blocks visible in the table. Right: the durations array held before block 1 is rewritten (grey) is unchanged, while the table (blue) shows the new duration.
```

## Limits

The store speeds up the loops that are regular over blocks: insertion, deduplication, timing, waveforms, file I/O and the checks. The design loop is the user's script and stays interpreted. Substantial native passes release the Python interpreter lock, so other threads proceed meanwhile. Files written are byte identical to those of the reference writer, which the format tests hold with deduplication enabled and disabled. Array snapshots are guaranteed against the writes that go through the edit path, such as adding blocks and setting durations.

## Conventions

- Block and library indices are 1-based; a zero event identifier means no event on that channel.
- Block durations are in seconds and a whole number of block-duration rasters.
- The block table seen from Python has the six columns RF, $G_x$, $G_y$, $G_z$, ADC and extension, in that order; the rotation and RF-shim columns are held natively.
- The edit counter is independent of the Pulseq format revision.

## Wrapping up

The story of these pages runs from one excitation to the file a scanner plays: the pulse selects a slice, gradients encode it in k-space, a sampling pattern and an order decide which lines are played and when, the Pulseq file stores the loop, a sequence function produces it from a protocol, the safety checks decide whether it may be played, and the C++ core keeps every step fast enough to run on each edit. The {doc}`Course <../generated/gallery/01-course/index>` builds the same scan as code, one lesson per step.

```{note}
API: {class}`~pypulseqpp.Sequence`, {class}`~pypulseqpp.Opts`, {func}`~pypulseqpp.make_trapezoid`, {meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.remove_duplicates`, {meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.write`, {meth}`~pypulseqpp.Sequence.write_binary`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/cpp-core`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`, {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
