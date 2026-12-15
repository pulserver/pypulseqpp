# PyPulseq compatibility

A PyPulseq script runs after its import changes:

```python
import pypulseqpp as pp  # in place of: import pypulseq as pp
```

## Compatible interface

The event factories (`make_sinc_pulse`, `make_trapezoid`, `make_adc`,
`make_delay`, `make_label`), `calc_duration`, `Opts` and the `Sequence` methods
(`add_block`, `check_timing`, `test_report`, `calculate_kspace`, `plot`,
`write`, `read`) keep PyPulseq's signatures and units. The
{doc}`API reference <../api/index>` lists what is implemented.

| Difference | Behaviour |
| --- | --- |
| Default rasters | 20 µs for gradients and blocks, 2 µs for RF and ADC; importing pypulseqpp makes them PyPulseq's defaults too. A script that relies on PyPulseq's rasters sets them in `Opts`. |
| Event objects | Compiled events with the PyPulseq field names; PyPulseq functions receive them converted and return converted events. |
| `add_ramps`, `add_custom_label` | Not implemented; use `traj_to_grad` and `make_label`. |
| Storage | Blocks, libraries and shapes are held by the C++ core; see {doc}`../explanations/cpp-core`. |

## Sequence functions

A script becomes a sequence function by moving the system and the parameters to
arguments:

| PyPulseq script | Sequence function |
| --- | --- |
| `system = pp.Opts(...)` | the `system` argument; `pp.cap_system` lowers its limits to those the design is made for |
| parameters at the top | keyword parameters after `system`, each documented with its unit in a NumPy-style `Parameters` section |
| events built before the loop, `seq = pp.Sequence(system)`, the loop | the body of the function |
| `pp.make_label` before each block | `sequences.Labels`, which writes the label events a block changes |
| `seq.set_definition(...)` | unchanged, before the function returns `seq` |
| `seq.write("gre.seq")` | `io.write`, or `cli.run`, which also derives the command-line options |

The function returns the sequence, or a list of sequences with the prescans
first and the main sequence last. As the last lines of the script,

```python
if __name__ == "__main__":
    raise SystemExit(cli.run(gre, sys.argv[1:], default_output="gre.seq"))
```

derives one command-line option from each keyword parameter, with the help text
from the `Parameters` section, and builds `system` from `--max-grad-mtm` and
`--max-slew-tm-s`. A complete worked function is lesson 8 of the Course,
{doc}`../generated/gallery/01-course/08_sequence_functions`.
