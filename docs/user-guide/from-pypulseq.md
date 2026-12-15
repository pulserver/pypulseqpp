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

Turning a script into a sequence function is lesson 8 of the Course,
{doc}`../generated/gallery/01-course/08_sequence_functions`.
