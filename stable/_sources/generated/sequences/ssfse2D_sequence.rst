=============================
2D single-shot fast spin echo
=============================

:Family: Fast spin echo
:Dimensionality: 2D, multi-slice
:Sampling: Cartesian, partial Fourier
:Readout: One CPMG train per slice, one line per echo

Multi-slice 2D single-shot fast spin echo: one CPMG train reads one slice.

Prescription
------------

.. currentmodule:: pypulseqpp.sequences

.. autofunction:: ssfse2D_sequence

.. minigallery:: pypulseqpp.sequences.ssfse2D_sequence
   :add-heading: Designed and drawn

See also
--------

Other fast spin echo sequences: :doc:`fse3D_sequence <fse3D_sequence>`.

Every shipped sequence is listed in the :doc:`catalogue </sequences>`.
