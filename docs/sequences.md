# Sequence catalogue

Sequence functions included in pypulseqpp, grouped by acquisition family.
See also: {doc}`examples/built-in-sequences/index` (executed designs),
{doc}`api/sequence-functions` (the function contract).

## Gradient echo

One excitation per repetition, with no refocusing pulse. Residual
transverse magnetisation is spoiled between repetitions.

```{eval-rst}
.. include:: generated/sequences/tables/gradient-echo.rst
```

## Spin echo

One excitation and one refocusing pulse per repetition, with the acquisition at
the refocused echo.

```{eval-rst}
.. include:: generated/sequences/tables/spin-echo.rst
```

## Fast spin echo

One excitation followed by a CPMG train of refocusing pulses, with one view
acquired per echo.

```{eval-rst}
.. include:: generated/sequences/tables/fast-spin-echo.rst
```

## MPRAGE

An inversion pulse followed by a spoiled gradient-echo train. Cartesian
MPRAGE groups selected views in the ky-kz plane into centre-out radial
wedges, so the partition index can vary within a shot. The stack-of-stars
and stack-of-spirals implementations acquire the in-plane spokes or
interleaves of a single partition per inversion.

```{eval-rst}
.. include:: generated/sequences/tables/mprage.rst
```

## Balanced SSFP

The net gradient moment is zero on every axis over each repetition. The
steady-state signal depends on the off-resonance phase accumulated over TR.

```{eval-rst}
.. include:: generated/sequences/tables/balanced-ssfp.rst
```

## Echo-planar imaging

One excitation followed by a train of readout lobes of alternating polarity,
with phase-encode blips between them.

```{eval-rst}
.. include:: generated/sequences/tables/echo-planar-imaging.rst
```
