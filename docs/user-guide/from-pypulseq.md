# PyPulseq compatibility

To use pypulseqpp in an existing PyPulseq script, replace the PyPulseq import.
The compatible subset of the PyPulseq API requires no other changes:

```python
import pypulseqpp as pp  # in place of: import pypulseq as pp
```

## Compatible interface

The event factories (`make_sinc_pulse`, `make_trapezoid`, `make_adc`,
`make_delay`, `make_label`), `calc_duration`, `Opts` and the `Sequence` methods
(`add_block`, `check_timing`, `test_report`, `calculate_kspace`, `plot`,
`write`, `read`) preserve PyPulseq's signatures and units. The
{doc}`API reference <../api/index>` lists what is implemented.

| Difference | Behaviour |
| --- | --- |
| Default rasters | 20 µs for gradients and blocks; 2 µs for RF and ADC. Importing pypulseqpp also changes the defaults in PyPulseq. Set the raster periods explicitly in `Opts` if a script requires different values. |
| Event objects | Events are compiled objects with PyPulseq field names. The interoperability wrappers convert them to PyPulseq event namespaces before calling upstream functions and convert the returned events back. |
| `add_ramps`, `add_custom_label` | Not implemented; use `traj_to_grad` and `make_label`. |
| Storage | Blocks, libraries and shapes are held by the C++ core; see {doc}`../explanations/cpp-core`. |

To convert an existing script into a sequence function, follow lesson 8 of the Course,
{doc}`../generated/gallery/01-course/08_sequence_functions`.
