# C++ core

A PyPulseq script builds a sequence in Python objects, which is slow when the
sequence holds a million blocks. pypulseqpp keeps the PyPulseq vocabulary and
moves block storage and the analysis loops into a C++ core, so a PyPulseq
script runs unchanged. Events cross from Python once per block; deduplication,
file I/O, timing and analysis run in compiled code.

## Sequences as tables

A sequence of $N$ blocks, in the Pulseq model described in
{doc}`pulseq-file`, reduces to three kinds of data: a block table with one row
of event ids and one duration per block, a few event libraries with one row per
distinct event, and a shape library of sample arrays. Only the block table
grows with the scan. A volumetric or non-Cartesian acquisition with one block
per gradient raster step reaches $10^{6}$ blocks, while the libraries stay the
size of one repetition once equal events are merged.

The block table is a rectangular array of small integers: one id for each of
RF, three gradients, ADC, extension and a rotation, and a duration. Held as
32-bit integers, each row occupies a few tens of bytes, so $10^{6}$ blocks need
tens of megabytes in a contiguous buffer that is read and written in order.

## Cost of an object model

PyPulseq represents the same data as Python objects. Each event is an object
with attributes, the blocks are entries of dictionaries keyed by block number,
and every inserted block is converted, checked and registered by interpreted
code. Three costs follow, and each scales with the number of blocks. Memory per
block is the size of several Python objects instead of one table row. Insertion
time is the interpreter overhead of a few function calls per block. Analysis
(the total duration, the timing check, the waveforms, a safety check) is a
Python loop over the blocks, which cannot use the contiguous layout and
dominates for large sequences.

A compiled store removes the per-block interpreter cost where the work is
regular, which is the case for the block loop of every analysis. What remains
in Python is the loop that designs the sequence, since the design is the user's
script.

## The facade

A PyPulseq script calls a fixed vocabulary: `Opts`, `make_trapezoid`,
`make_sinc_pulse`, `Sequence.add_block` and so on. pypulseqpp provides the same
names and signatures over the compiled store, so replacing the import is the
only change to a script. This is a *facade*: the object a script holds is a
handle on native data, and a call such as `add_block` converts the event objects
it receives once, registers them and appends one row. Functions that remain
PyPulseq's own, such as an event designer without a replacement here, receive
the events as plain namespaces and their results are converted back on the way
out, so scripts mix the two without noticing. A name that is deliberately not
provided raises an error that states the reason and the replacement.

## Snapshots of the block table

Analysis code wants the block table as an array without a copy of $10^{6}$
rows, while a design loop wants to keep appending. These two requirements
conflict when an array points into a buffer that the next block insertion may
reallocate or overwrite. The store resolves this with *copy-on-write*: an array
returned to the caller shares the buffer and counts as one reference to it. As
long as such an array is alive, the store copies the buffer before the next
write and writes to the copy. The array therefore keeps showing the table as it
was when it was taken, stays valid when the table grows, and remains valid after
the sequence is deleted. When no array is out, a write goes straight to the
buffer and copies nothing.

## Edits and derived results

Results derived from the table, such as the repetition, are expensive and are
needed repeatedly. The store increments a counter at every edit and a derived
result records the counter at which it was computed. A result is current when
the two counters are equal, so checking costs one comparison however many
blocks changed. After any edit, including retiming a block or merging
duplicates, the next request recomputes.

## What a user observes

The user observes the same script running on much larger sequences, files that are byte identical to those of the reference writer, and arrays that behave as ordinary values, because a later edit never changes one already taken. Operations that run in compiled code over the whole block table also release the Python interpreter lock, so other threads proceed meanwhile.

```{figure} ../generated/figures/block_loop_time.png
Time of a loop adding one trapezoid block per iteration, as the number of
blocks grows, in pypulseqpp and in PyPulseq when it is installed. Measured
when the page is built; the absolute times depend on the machine.
```

## Block insertion

`Sequence.add_block` converts the events once, registers them and appends the
row to the block table in a single native call. The loop over blocks stays in Python;
every loop over the blocks of a finished sequence, such as timing, waveforms or
checks, is native. Substantial native work releases the GIL, so other Python
threads run meanwhile.

## Snapshots and revision counting

The block table is read back without copying: an array shares the table's
buffer, and the core copies the buffer before a later write while an array is
out. The core also counts its edits. Derived analyses, such as the repetition,
record the count they were computed at, so a cached result is checked by one
comparison rather than by a per-block update.

```{note}
API: {class}`~pypulseqpp.Sequence`, {class}`~pypulseqpp.Opts`, {func}`~pypulseqpp.make_trapezoid`, {meth}`~pypulseqpp.Sequence.add_block`, {meth}`~pypulseqpp.Sequence.remove_duplicates`, {meth}`~pypulseqpp.Sequence.repetition`, {meth}`~pypulseqpp.Sequence.write`, {meth}`~pypulseqpp.Sequence.write_binary`, {doc}`../api/sequence`. Rules and formulas: {doc}`../developer-guide/internals/cpp-core`.
```

```{tip}
Gallery: {doc}`../generated/gallery/01-course/01_first_gradient_echo`, {doc}`../generated/gallery/01-course/02_echo_and_repetition_time`.
```
