===================
2D radial spin echo
===================

:Family: Spin echo
:Dimensionality: 2D, multi-slice
:Sampling: Radial
:Readout: One full spoke per excitation, read at a refocused echo

Multi-slice 2D radial spin echo: one full spoke per excitation.

Prescription
------------

.. currentmodule:: pypulseqpp.sequences

.. autofunction:: se_radial2D_sequence

.. minigallery:: pypulseqpp.sequences.se_radial2D_sequence
   :add-heading: Designed and drawn

See also
--------

Other spin echo sequences: :doc:`se2D_sequence <se2D_sequence>`, :doc:`se3D_sequence <se3D_sequence>`, :doc:`se_spiral2D_sequence <se_spiral2D_sequence>`.

The same sampling in another family: :doc:`gre_radial2D_sequence <gre_radial2D_sequence>`.

Every shipped sequence is listed in the :doc:`catalogue </sequences>`.
