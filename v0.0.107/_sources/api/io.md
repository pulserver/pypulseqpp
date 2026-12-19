# Reading and writing files

Pulseq text and binary file I/O and access to the block and event libraries
as arrays. The read functions initialise system limits and rasters from file
metadata and gradient waveforms where applicable.
{doc}`../explanations/pulseq-file` describes both file formats and which
system parameters are recorded.

```{eval-rst}
.. currentmodule:: pypulseqpp.io
```

## File input and output

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.io.read` | File path; optional gradient and slew limits | `Sequence` with file-derived system parameters | Read a text or binary Pulseq file. |
| {obj}`~pypulseqpp.io.read_chain` | First file path; `detect_rf_use`, `verify` | `(Path, Sequence)` pairs in execution order | Read a sequence chain via the `NextSequence` definitions, deriving system parameters separately for each file. |
| {obj}`~pypulseqpp.io.write` | Sequence or list of sequences, file path, `binary` | Written paths, in execution order | Write a sequence, or a chain of linked sequences, as Pulseq text or binary files. |

## Library export

{meth}`~pypulseqpp.Sequence.libraries` returns read-only arrays of the block
table and event libraries, with the same rows and IDs as those written by
{meth}`~pypulseqpp.Sequence.write` with `remove_duplicates=False`. Times are
in seconds; other columns use Pulseq file units.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.io.SequenceLibraries` | — | Block table; RF, gradient, ADC, shape and extension tables; `layout` | A sequence's libraries without decoding its blocks. |
| {obj}`~pypulseqpp.io.Shape` | Sample count, stored values | `Shape`; `decompressed` returns the samples | One row of the shape library. |

## Diffusion tables

A diffusion table specifies one b-value and one direction per volume. The
sequence definitions can store either a reference to an external table
(including the arguments required to read it), or the table values themselves.
A reader such as a reconstruction proxy can recover the same table from
these definitions. Directions are defined in the sequence's logical frame
and rotate with the prescription.

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.io.read_diffusion_table` | Path; `b_value` and `directions` for a block direction table | b-values (s/mm²) and unit directions, one per volume | Read an `x y z b` table, an FSL pair or a block direction table. |
| {obj}`~pypulseqpp.io.set_diffusion_table` | `Sequence`, then as `read_diffusion_table` | The table | Read a table and record its path and arguments in `[DEFINITIONS]`. |
| {obj}`~pypulseqpp.io.uniform_directions` | Count | Unit directions | Spread diffusion-encoding directions uniformly over the sphere by electrostatic repulsion. |
| {obj}`~pypulseqpp.io.record_diffusion_table` | `Sequence`, b-values, directions | — | Store the b-values and direction vectors in `[DEFINITIONS]` instead of referencing an external file. |
| {obj}`~pypulseqpp.io.get_diffusion_table` | `Sequence` | The table, or `None` | Retrieve the table stored in or referenced by the sequence definitions. |
