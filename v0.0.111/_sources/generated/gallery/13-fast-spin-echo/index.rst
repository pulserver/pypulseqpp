

.. _sphx_glr_generated_gallery_13-fast-spin-echo:

==============
Fast spin echo
==============

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slab-selective excitation is followed by a CPMG fast-spin-echo train of hard refocusing pulses, with one Cartesian (line, partition) view acquired at each echo. Refocusing angles below 180 degrees add stimulated-echo pathways to the echo signal [HEN88]_, and variable refocusing angles modulate the T2-dependent signal evolution along the train [BUS08a]_. Radial view ordering maps this evolution onto the (k_y, k_z) plane and therefore determines the modulation transfer function and image blurring [BUS08a]_. 3D FSE is used for T2- and proton-density-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/13-fast-spin-echo/images/thumb/sphx_glr_fse3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/13-fast-spin-echo/fse3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Conventional 3D fast spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="One excitation and one CPMG train read a whole slice: every phase-encode line is one echo of the same train. Partial Fourier along the phase encode and parallel imaging shorten the train, reducing the extent of T2 modulation along the phase encode. Linear phase encoding of the partial-Fourier region shortens the echo time at the centre of k-space. Refocusing angles below 180 degrees lower the RF power of the long train; a target-signal train controls the amplitude modulation across the echoes. With an inversion time, a slice-selective adiabatic inversion precedes every excitation and the train becomes a single-shot FLAIR. Single-shot FSE is used for T2-weighted and FLAIR imaging with a short temporal footprint per slice.">

.. only:: html

  .. image:: /generated/gallery/13-fast-spin-echo/images/thumb/sphx_glr_ssfse2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/13-fast-spin-echo/ssfse2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D single-shot fast spin echo</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:

   /generated/gallery/13-fast-spin-echo/fse3D_sequence
   /generated/gallery/13-fast-spin-echo/ssfse2D_sequence

