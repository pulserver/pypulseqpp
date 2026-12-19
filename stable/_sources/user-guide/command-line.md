# Command line

Each built-in sequence can run from the command line. Supply protocol
parameters as options to the sequence module:

```bash
python -m pypulseqpp.sequences.sequence.gre2D_sequence --n-x 64 --n-y 64 -o gre_2d.seq
python -m pypulseqpp.sequences.sequence.gre2D_sequence --help
```

To design and save the sequence from Python:

```pycon
>>> from pypulseqpp import sequences
>>> seq = sequences.gre2D_sequence(n_x=64, n_y=64, n_slices=1)
>>> signature = seq.write("gre_2d.seq")
```

## Options

| Option | Meaning |
| --- | --- |
| `-o`, `--output` | Output `.seq` file |
| `--report` | Print the sequence's test report |
| `--binary` | Write the binary form instead of signed text |
| `--max-grad-mtm` | Maximum gradient amplitude (mT/m) |
| `--max-slew-tm-s` | Maximum slew rate (T/m/s) |
| `--<parameter>` | An option for each keyword parameter of the sequence function, with help text from its docstring |

The parameters of each shipped sequence, with units and defaults, are in the
{doc}`sequence catalogue <../sequences>`. To provide the same command-line interface for a custom sequence function, use
`pypulseqpp.cli.run`; see
{doc}`../generated/gallery/01-course/08_sequence_functions`.
