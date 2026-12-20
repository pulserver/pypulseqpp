

.. _sphx_glr_generated_gallery_01-course:

======
Course
======

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The course progresses from a 2D Cartesian gradient echo to a 3D radial MPRAGE. Each lesson develops part of a complete sequence from /sequences, beginning with gre2D_sequence.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_01_first_gradient_echo_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/01_first_gradient_echo`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">1. Your first gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In lesson 1 the echo time was determined by the order and duration of the blocks. To prescribe a particular TE and TR, calculate the minimum timing of the readout, then insert raster-aligned delays. A partial echo shortens the minimum TE by omitting samples before the readout centre, as in LineReadout2D.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_02_echo_and_repetition_time_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/02_echo_and_repetition_time`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2. Echo and repetition time</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="At TR = 20 ms, residual transverse magnetisation may persist until the next excitation. Coherence pathways involving successive RF pulses modify the steady-state signal, making it depend on T2 as well as T1 and flip angle. Gradient and RF spoiling aim to suppress these contributions and approximate the ideally spoiled steady state.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_03_spoiling_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/03_spoiling`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3. Spoiling</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Reconstruction requires the acquisition indices (line, slice and calibration flag) and image geometry (FOV and matrix). Pulseq stores per-block encoding information as labels and sequence-level metadata as definitions.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_04_labels_and_metadata_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/04_labels_and_metadata`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">4. Labels and metadata</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A radial acquisition replaces parallel Cartesian lines with spokes through the in-plane k-space origin at different angles. Central redundancy can reduce some motion artefacts, while angular undersampling generally produces streaking.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_05_radial_sampling_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/05_radial_sampling`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">5. Radial sampling</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="MPRAGE produces T1-weighted contrast by acquiring a fast gradient-echo train during longitudinal recovery after an inversion pulse, followed by a recovery delay. Tissues with different T1 values have different longitudinal magnetisation at the start and throughout the train.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_06_radial_mprage_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/06_radial_mprage`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">6. Radial MPRAGE</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Timing checks establish whether event timing satisfies the configured rasters and dead times. They do not determine the acceptability of a sequence on a scanner. The full sequence also requires gradient amplitude, slew-rate and continuity checks, peripheral nerve stimulation estimates, mechanical-resonance checks and SAR estimates. The lesson applies these checks to the radial MPRAGE. A passing check does not establish that a sequence is safe to run on a scanner or on a subject. The PNS, mechanical-resonance and SAR models used here are synthetic demonstrations. Scanner-specific checks and hardware monitoring are separate.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_07_hardware_and_safety_checks_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/07_hardware_and_safety_checks`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">7. Hardware and safety checks</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Convert the radial MPRAGE script of lesson 6 into a sequence function with system parameters and an explicit acquisition protocol. This is the interface of the shipped sequence functions. A console or command-line interface obtains the protocol fields from the function signature and docstring, and calls the function with the prescribed parameters.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_08_sequence_functions_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/08_sequence_functions`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">8. Sequence functions</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The inversion preparation, slab-selective excitation, radial readout and partition encoding of lesson 8 are reusable components. A sequence module designs its RF and gradient events from physical parameters and provides the corresponding block layout and timing reference.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_09_sequence_modules_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/09_sequence_modules`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">9. Sequence modules</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Extend the sequence-module interface with a T2 preparation: RF pulses transfer longitudinal magnetisation into the transverse plane, refocus it during a prescribed echo time and restore the T2-weighted magnetisation along z.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_10_custom_sequence_module_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/10_custom_sequence_module`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">10. Custom sequence module</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:

   /generated/gallery/01-course/01_first_gradient_echo
   /generated/gallery/01-course/02_echo_and_repetition_time
   /generated/gallery/01-course/03_spoiling
   /generated/gallery/01-course/04_labels_and_metadata
   /generated/gallery/01-course/05_radial_sampling
   /generated/gallery/01-course/06_radial_mprage
   /generated/gallery/01-course/07_hardware_and_safety_checks
   /generated/gallery/01-course/08_sequence_functions
   /generated/gallery/01-course/09_sequence_modules
   /generated/gallery/01-course/10_custom_sequence_module

