# Command line

Every shipped sequence is a module of `pypulseqpp.sequences` and a command-line
program, with one option per protocol parameter:

```bash
python -m pypulseqpp.sequences.sequence.gre2D_sequence --n-x 64 --n-y 64 -o gre_2d.seq
python -m pypulseqpp.sequences.sequence.gre2D_sequence --help
```

The same call from Python:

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
| `--max-grad-mtm` | Gradient amplitude ceiling, mT/m |
| `--max-slew-tm-s` | Slew rate ceiling, T/m/s |
| `--<parameter>` | One option per keyword parameter of the sequence function, from its signature; the help text is the parameter's description |

The parameters of each shipped sequence, with units and defaults, are in the
{doc}`sequence catalogue <../sequences>`. A sequence function of one's own gets the same
interface with `pypulseqpp.cli.run`, as in
{doc}`../generated/gallery/01-course/08_sequence_functions`.
