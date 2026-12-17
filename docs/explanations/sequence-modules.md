# Sequence modules and functions

```{admonition} TL;DR
:class: tldr

- Sequence modules define reusable block layouts for excitation, preparation and readout.
- Each module reports its duration and timing centre, which determine delays between modules for a prescribed echo or inversion time.
- A sequence function assembles the modules, defines the acquisition order and exposes the protocol parameters.
```

A pulse sequence may contain hundreds or thousands of repetitions. Many of
its events remain unchanged between repetitions: a pulse may be repeated
with a different RF phase, or a readout gradient with a different
orientation. Sequence modules separate the design of these waveforms and
their timing from the acquisition loop that determines their repeated use.

## Sequence modules

A *sequence module* defines an ordered group of Pulseq blocks. The modules
are grouped according to the part of the acquisition they design:

| Module family | Purpose | Examples |
| --- | --- | --- |
| Excitation | Rotate the magnetisation, optionally with spatial or spectral selectivity. | Non-selective, slice-selective and multiband excitation |
| Preparation | Prepare the magnetisation before acquisition. | Inversion, T2 preparation, diffusion preparation |
| Readout | Encode and sample k-space. | Cartesian, radial and spiral readouts |

The waveform and timing design is performed when the module is constructed,
under the specified system limits and physical parameters. Three attributes
describe the resulting layout:

- `blocks`: an ordered list of block tuples containing the events to add to
  a sequence;
- `duration`: the total duration of the module in seconds;
- `center`: its timing reference in seconds from the start of the module,
  typically the centre of an RF pulse or an echo.

The events are also accessible by name as mutable templates. For example,
changing the amplitude of a phase-encoding gradient before adding a module's
blocks affects subsequent blocks, not those already added to the sequence.
This permits a single module to be reused in an acquisition loop without
redesigning its waveforms for every view. The order of views, the timing
between modules and any per-view changes are determined by the sequence
function. The module's own sequence analyses describe its original layout.

## Module timing

Echo and inversion times are defined relative to RF pulse centres and echo
centres, rather than to block boundaries. Timing between modules can
therefore be calculated directly from their durations and timing centres.

Consider an inversion-prepared acquisition. Let $t_{\mathrm{inv}}$ be the
duration of the inversion module, $t_{\mathrm{centre,inv}}$ and
$t_{\mathrm{centre,exc}}$ the centres of the inversion and excitation modules,
respectively, and $T_I$ the prescribed inversion time, all in seconds. The
intervening delay (s) is

$$
t_{\mathrm{delay}} = T_I
- (t_{\mathrm{inv}} - t_{\mathrm{centre,inv}})
- t_{\mathrm{centre,exc}} .
$$

These quantities are available after module construction. If an RF pulse
must be lengthened to respect the specified peak B1 limit, the module may
report a different duration and centre; the delay is then recalculated
without changing the waveform design algorithm. The delay must be positive
or zero and lie on the block duration raster.

### Worked example: inversion time

On a system with a gradient amplitude limit of 32 mT/m, a slew-rate limit of
130 T/m/s, an RF dead time of 100 µs and a block duration raster of 20 µs,
consider a 10 ms inversion pulse with its crusher gradient designed for
5 mm voxels and a 1 ms excitation of an 80 mm slab (8° flip angle):

| Module | Duration (ms) | Centre (ms) |
| --- | --- | --- |
| Inversion | 10.98 | 5.101 |
| Excitation | 1.28 | 0.600 |

For a prescribed inversion time of 900 ms, the required delay is

$$
t_{\mathrm{delay}} = 900 - (10.98 - 5.101) - 0.600
= 893.521\ \mathrm{ms}.
$$

Rounding to the 20 µs block raster gives a delay of 893.52 ms and an achieved
inversion time of 899.999 ms.

```{figure} ../generated/figures/inversion_time_from_module_centres.png
Inversion time as the sum of the time remaining in the inversion module,
the intervening delay and the time to the centre of the excitation module.
The three parts are shown on separate time axes.
```

## Sequence functions

A *sequence function* implements a complete acquisition as a Python
callable with the signature `sequence(system, **protocol)`. The system
limits and timing rasters are specified by `system`; the other parameters
describe the acquisition protocol (e.g., field of view, matrix size, flip
angle or echo time).

The function constructs the required modules and sampling arrays, adds the
blocks in acquisition order, and records the relevant Pulseq labels and
definitions for reconstruction. The following example illustrates how the
inversion and readout modules of a radial sequence can be combined.

```{figure} ../generated/figures/modules_in_one_train.png
An inversion module followed by a delay and three radial readouts, each
beginning with an excitation. The readout orientation changes between
spokes. The inversion time is shortened to 60 ms for illustration; each
module's RF waveform is normalised to its own peak amplitude.
```

The function's signature and NumPy-style docstring specify the protocol.
The parameter names, types, defaults, units and choices can be obtained
using `protocol_parameters`, so scripts, the command line and scanner
protocol editors can use the same definition. Pass the underlying sequence
function (`main` for a shipped sequence module) to inspect its annotations.
For example:

```pycon
>>> from pypulseqpp import sequences
>>> protocol = sequences.protocol_parameters(sequences.gre2D_sequence.main)
>>> protocol["te"].default, protocol["te"].unit, protocol["te"].optional
(0.008, 's', True)
>>> seq = sequences.gre2D_sequence(te=None, tr=20e-3)
>>> print(seq.get_definition("TE"), seq.get_definition("TR"))
[0.00334] [0.02]
```

In this example, `te=None` selects the shortest achievable echo time for the
specified protocol. The achieved TE and TR are stored in the sequence
definitions (in seconds).

A sequence function returns a `Sequence`, or a list of sequences in
acquisition order if the protocol includes prescans. When written using
`pypulseqpp.io.write`, these sequences form a chain linked by the
`NextSequence` definition. Sequence modules and functions are abstractions
used during design: the resulting file contains only Pulseq events, blocks,
labels and definitions.

```{note}
The {doc}`sequence module API <../api/modules>` and the
{doc}`sequence function API <../api/sequence-functions>` describe the available interfaces.
The module construction, event publication and sequence function contracts
are specified in the {doc}`technical reference <../developer-guide/internals/sequence-modules>`.
```

```{tip}
The Course covers sequence functions, reusable modules and the construction
of a custom module in
{doc}`lesson 8 <../generated/gallery/01-course/08_sequence_functions>`,
{doc}`lesson 9 <../generated/gallery/01-course/09_sequence_modules>` and
{doc}`lesson 10 <../generated/gallery/01-course/10_custom_sequence_module>`.
```
