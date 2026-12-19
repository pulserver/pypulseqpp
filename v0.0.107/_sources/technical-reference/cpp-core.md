# C++ core internals

This page describes the C++ sequence store, its invariants and binding
conventions for low-overhead block registration. For the conceptual overview, see {doc}`../explanations/cpp-core`.

## Language, layout and performance

- Native code is C++17 and Python is 3.10 or later. The Python-independent
  core is in `src/cpp/pulseq/`; the CPython and pybind11 bindings for
  `pypulseqpp._ext` are in `src/cpp/bindings/`.
- Keep per-block loops in C++. Benchmark any proposed allocation on the
  million-block hot path.
- Per-block binding calls use `METH_FASTCALL`, not pybind11 argument
  conversion. `add_block` registers all events in one native call and takes
  exactly seven arguments: RF, three gradients, ADC, extension and duration.
  CPython exposes this method as a `method_descriptor` rather than the
  `builtin_function_or_method` used for pybind11 bindings.
- Scalar event fields are `PyMemberDef` offsets. Waveform accessors return samples scaled to the stored event amplitude.
- Substantial native work, including deduplication, compression and writing,
  releases the GIL.
- Run `benchmarks/throughput.py` before and after changing bindings and report
  measured performance changes.

## Block-table snapshots

Block-table arrays are copy-on-write snapshots. Each view shares ownership of
its buffer; if a view still exists, a mutation copies the buffer before
writing to it. Preserve the capacity-based fast-path ownership check.
`block_events` returns a strided view of the six file-format columns, excluding
the rotation column.

## Derived analysis and the revision counter

Every native mutation increments the core edit counter (the `Sequence`
revision), independently of the file-format revision. Python detects a stale
analysis cache by comparing revision counters, rather than updating a Python
attribute for every block. Compatibility flags such as `use_block_cache` do not
control these caches or native shape registrations. Decoded blocks are not
cached.

## Facade and event contracts

`pypulseqpp` re-exports upstream authoring vocabulary alongside its own
implementations. Upstream imports and arithmetic helpers remain accessible even if they are
not listed in `__all__`. Unlike upstream, which exposes a module named
`block_to_events`, pypulseqpp exposes a function.

The interoperability decorator `interoperating` converts compiled events to
namespaces for upstream functions and converts returned events back, recursively
through arguments and results. This applies to event consumers such as
`calc_duration`, `align`, `split_gradient` and `rotate`, not only to factories.
The docstring of each wrapped PyPulseq function documents the conversion to
PyPulseq namespaces on input and to compiled events on output. pypulseqpp
functions that use upstream helpers also use the decorator, but retain their
own docstrings.

Withheld names resolve to an `AttributeError` that states the reason:

| Name | Reason |
| --- | --- |
| `add_ramps` | Joins a trajectory to zero with `calc_ramp`, which raises on any join needing intermediate points; `traj_to_grad` solves the same problem. |
| `add_custom_label` | `make_label` accepts arbitrary names, and the file writer and reader preserve them without prior registration. |
| `compress_shape`, `decompress_shape` | A shape codec, not authoring vocabulary; import from `pypulseq`. |

Not implemented: automatic labelling and sequence tiling. Scanner-host
integration, including an execution stream, belongs to Pulserver.

A dynamic pTx pulse is represented by a single arbitrary RF event. The
channel waveforms are concatenated, and the time shape repeats the same time
base for every transmit channel (Roos et al., Magn Reson Med 2025,
doi:10.1002/mrm.30601). Following the reference interpreter, the reader determines the channel count
from the number of occurrences of the first sample time. `make_ptx_pulse`
constructs this representation and `split_ptx_pulse` decodes it. The native
timing check evaluates a single channel's time base. The flip-angle calculation
sums the integral of each channel using its sample times, corresponding to
unit in-phase transmit sensitivity for all channels. The rule is in `src/cpp/pulseq/channels.hpp`.

Waveforms are stored as normalised samples and separate scalar amplitudes. Amplitude changes preserve
shape registrations; waveform replacement invalidates them. Registration IDs
are sequence-local. Decoded blocks are independent event snapshots.

## Storage invariants

- Libraries and block indices are 1-based; an event ID of zero denotes the absence of an event.
- Trapezoids and arbitrary gradients share file IDs but occupy separate tables.
- Shape roles are a bit mask recorded when events reference a shape;
  deduplication combines the role masks of merged shapes using bitwise OR.
- Event definitions separate fixed timing and shape data from playout
  parameters. RF magnitude, phase and time shapes belong to definitions;
  arbitrary gradient waveforms belong to instances. ADC and extension choices do
  not distinguish block definitions. Pure delays share one definition
  independent of duration; triggers and digital outputs are not pure delays.
- Registration creates definitions. Deduplication rebuilds them after
  renumbering shapes and events, so definition IDs are not stable across it.
  Before deduplication, equal separately registered shapes can yield distinct
  definitions, so the repetition found before and after it can differ.
- A block may contain at most one rotation and one RF shim; `add_block`
  rejects duplicate extensions of either type. `add_block(None)` raises, as upstream does.
