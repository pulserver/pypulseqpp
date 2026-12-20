# Technical reference

Internal data representations, numerical algorithms and conventions. The
{doc}`../explanations/index` introduce the scientific concepts; the
{doc}`../developer-guide/index` describes development and contribution procedures.

- {doc}`pulseq-file` — File sections, libraries, signatures, revisions, binary form and rasters.
- {doc}`cpp-core` — Native storage, ownership, revision counter and Python facade.
- {doc}`rf-and-gradient-design` — Pulse design, pTx layout and gradient optimization.
- {doc}`sequence-modules` — Event publication, protocol parsing, labels and chains.
- {doc}`sampling-and-ordering` — Sampling patterns, orderings, angles and RF schedules.
- {doc}`sequence-analysis` — Waveforms, k-space integrals, repetitions and FOV transforms.
- {doc}`safety-checks` — Gradient, PNS, mechanical resonance, sound pressure and SAR calculations.

```{toctree}
:hidden:

pulseq-file
cpp-core
rf-and-gradient-design
sequence-modules
sampling-and-ordering
sequence-analysis
safety-checks
```
