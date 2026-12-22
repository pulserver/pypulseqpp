:orphan:

=====================
Gallery source pages
=====================

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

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

=====
Tours
=====

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This Tour compares a non-selective free induction decay (FID) acquisition with a spin echo. A Bloch simulation relates the excitation flip angle to transverse magnetisation. A refocusing pulse and crusher gradients are then added to form a spin echo. The example determines the echo time from RF pulse centres and ADC sampling times, and examines how crusher area constrains the minimum echo time.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_01_fid_and_spin_echo_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/01_fid_and_spin_echo`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">FID and spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Slice-selective excitation combines a frequency-selective RF pulse with a slice-selection gradient. At a fixed slice thickness, the time-bandwidth product (TBW) and RF duration determine the required gradient amplitude. The Tour compares simulated slice profiles and the corresponding gradient and peak RF amplitudes.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_02_slice_selective_excitation_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/02_slice_selective_excitation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Slice-selective excitation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Single-shot echo-planar imaging (EPI) acquires all phase-encode lines following one excitation. Alternating readout gradient polarity reverses the direction of alternate readouts; phase-encoding blips advance the trajectory to successive lines.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_03_epi_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/03_epi`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Echo planar imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A bipolar multi-echo gradient-echo repetition acquires the same phase-encode line at several echo times. The readout gradients alternate in polarity, so every second ADC event samples the line in reverse order. The echoes provide samples of the T_2^* signal decay.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_04_multi_echo_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/04_multi_echo`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Multi-echo gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Segmented EPI distributes the phase-encode lines across multiple excitations. Each shot acquires an interleaved subset of lines; fewer echoes per shot reduce the off-resonance phase accumulated over the train. This example verifies k-space coverage for four shots and compares the phase-encoding bandwidth per pixel, geometric displacement and acquisition duration for different shot counts.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_05_segmented_epi_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/05_segmented_epi`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Segmented echo planar imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The amplitude and slew-rate limits of a gradient system constrain the duration of a spiral interleaf. Receiver bandwidth imposes an additional amplitude constraint: at dwell time \Delta t (s), the maximum k-space sample spacing for an isotropic FOV (m) is 1/\mathrm{FOV} (1/m). With gyromagnetic ratio \gamma (Hz/T), the corresponding gradient amplitude limit (T/m) is">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_06_spiral_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/06_spiral`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Spiral readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Sampling during the rising and falling ramps of a Cartesian readout reduces the plateau duration needed to cover a given k-space extent. At constant ADC dwell, however, the sampling locations no longer form a uniform grid. This Tour implements ramp sampling in a custom Cartesian readout module, compares gradient lobe durations with flat-top sampling and measures the spacing and extent of the ADC locations.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_07_ramp_sampled_readout_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/07_ramp_sampled_readout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Ramp-sampled readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Radial sampling is dense near the k-space origin and sparse at large radii. For N uniformly rotated centre-out interleaves, the approximate tangential spacing at radius k (1/m) is 2\pi k/N. The transition radius at which this equals the Nyquist spacing for the FOV (m) is">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_08_twisting_radial_readout_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/08_twisting_radial_readout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Twisting radial readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Linear-phase slice-selective SLR pulses have symmetric RF energy deposition in time. A minimum-phase design concentrates RF energy towards the end of the waveform and has a nonlinear phase response. The effective RF centre is therefore chosen near the end of the pulse to shorten the subsequent echo time.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_09_minimum_phase_excitation_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/09_minimum_phase_excitation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Minimum-phase excitation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This Tour compares the simulated magnetisation profiles of single-slice, simultaneous multi-slice and spectral-spatial excitation pulses, fat-selective saturation and inversion preparations, and an off-resonant magnetisation-transfer pulse. The comparison includes integrated RF power and peak amplitude. The illustrative 3 T system uses 50 mT/m and 200 T/m/s limits, 2 µs RF and ADC rasters, and 4 µs gradient and block rasters; RF and ADC dead times and RF ringdown are omitted.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_10_rf_pulses_and_preparations_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/10_rf_pulses_and_preparations`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">RF pulses and preparations</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Three-dimensional Cartesian acquisition selects views in the ky-kz plane and specifies their order, whereas non-Cartesian acquisition selects trajectory interleaves and rotation angles. This Tour compares accelerated Cartesian sampling masks, echo-train traversal orders, radial rotation-angle schemes and the gradient waveforms for different non-Cartesian trajectories. The illustrative system uses 50 mT/m, 200 T/m/s, 2 µs RF and ADC rasters and 4 µs gradient and block rasters, without RF/ADC dead times or RF ringdown.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_11_sampling_and_view_order_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/11_sampling_and_view_order`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Sampling, view order and non-Cartesian paths</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Long fast-spin-echo (FSE) trains with 180° refocusing pulses exhibit T2-dependent signal decay along the train. Variable refocusing angles introduce stimulated-echo pathways that can sustain the transverse signal and reduce RF energy. The resulting contrast need not match that of a conventional spin echo at the same TE. This Tour compares four refocusing schedules, integrated RF power, simulated echo amplitudes for white matter and CSF, and contrast-equivalent echo times.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_12_refocusing_trains_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/12_refocusing_trains`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Refocusing flip-angle trains</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Parallel-transmit (pTx) arrays provide additional degrees of freedom for RF excitation through independent channel weights or waveforms. This Tour compares static RF shimming with circularly polarised transmission using synthetic 7 T coil maps, then designs a dynamic spokes pulse. It also examines a minimum-duration gradient with nonzero endpoint amplitude and a pair of wave-encoding gradients. An illustrative 50 mT/m, 200 T/m/s system uses 2 µs RF and ADC rasters and 4 µs gradient and block rasters; RF and ADC dead times and RF ringdown are omitted.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_13_ptx_and_gradient_tools_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/13_ptx_and_gradient_tools`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Parallel transmit and gradient tools</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="EPI gradient switching can excite mechanical resonances in a gradient coil and generate acoustic noise. This Tour compares gradient spectra at two receiver bandwidths against an illustrative forbidden frequency band, and estimates sound pressure level using a synthetic acoustic transfer function. It also writes and reads the chain of sequences returned by the EPI sequence function. The illustrative system uses 50 mT/m and 200 T/m/s, 2 µs RF and ADC rasters and 4 µs gradient and block rasters, with no RF/ADC dead times or RF ringdown. The example is not a scanner-specific safety assessment.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_14_acoustics_and_chains_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/14_acoustics_and_chains`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Acoustic checks and chains of sequences</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

===============
Gradient echoes
===============

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spoiled gradient-echo (SPGR) acquisition uses a low-flip-angle slice-selective excitation and one Cartesian readout per TR. Gradient spoiling and quadratic RF/receiver phase cycling suppress coherent residual transverse magnetisation. TR and flip angle primarily determine T1 weighting, with T2* decay during TE. SPGR is widely used for T1-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D Cartesian gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A 3D spoiled gradient-echo (SPGR) acquisition uses a low-flip-angle slab excitation and one Cartesian (line, partition) view per TR. Gradient spoiling and quadratic RF/receiver phase cycling suppress coherent residual transverse magnetisation. TR, flip angle, and TE determine the T1 and T2* weighting. This sequence is used for high-resolution T1-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D Cartesian gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spoiled low-flip-angle excitation is followed by several Cartesian gradient echoes of the same phase-encode line. Gradient and RF spoiling suppress residual transverse coherence before the next TR. The echo train samples T2 decay while TR and flip angle determine the T1 weighting. Multi-echo GRE is used for T2/R2* mapping, susceptibility mapping, and structural imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_multiecho2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_multiecho2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D Cartesian multi-echo gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slab-selective spoiled excitation is followed by several gradient echoes of one Cartesian (line, partition) view. Gradient and RF spoiling suppress residual transverse coherence between repetitions. The multiple echo times sample T2 decay; TR and flip angle determine the T1 weighting. Applications include high-resolution structural imaging, R2 mapping, and QSM.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_multiecho3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_multiecho3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D Cartesian multi-echo gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spoiled low-flip-angle excitation is followed by one radial spoke through k-space centre. Gradient and RF spoiling suppress residual transverse coherence before the next TR. TR and flip angle primarily determine T1 weighting, with T2* decay during TE. Radial SPGR is used for motion-robust dynamic and structural imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_radial2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_radial2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D radial gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spoiled low-flip-angle excitation is followed by one spiral interleaf. Gradient and RF spoiling suppress residual transverse coherence between repetitions. TR and flip angle primarily determine T1 weighting; off-resonance and T2* decay affect the spiral readout. Spiral SPGR supports rapid dynamic and structural imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_spiral2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_spiral2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D spiral gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Each TR consists of slab-selective excitation and one spiral interleaf with Cartesian partition encoding. Gradient and RF spoiling suppress residual transverse coherence between repetitions. TR, flip angle, and TE determine contrast. Stack-of-spirals SPGR supports rapid 3D structural and dynamic imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_stack_of_spirals3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_stack_of_spirals3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D stack-of-spirals gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Each TR consists of slab-selective excitation and one radial spoke with Cartesian partition encoding. Gradient and RF spoiling suppress residual transverse coherence between repetitions. TR and flip angle primarily determine T1 weighting. Stack-of-stars SPGR is used for motion-robust 3D structural and dynamic imaging.">

.. only:: html

  .. image:: /generated/gallery/10-gradient-echo/images/thumb/sphx_glr_gre_stack_of_stars3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/10-gradient-echo/gre_stack_of_stars3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D stack-of-stars gradient echo</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

===========
Spin echoes
===========

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slice-selective excitation and 180-degree refocusing pulse form one spin echo, followed by a Cartesian readout. Spoilers suppress unwanted coherence before the next TR. TE controls T2 weighting and TR controls longitudinal recovery. Spin echo is used for conventional T1-, T2-, and proton-density-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/11-spin-echo/images/thumb/sphx_glr_se2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/11-spin-echo/se2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D Cartesian spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slab-selective excitation and 180-degree refocusing pulse form one spin echo, followed by a Cartesian (line, partition) readout. Spoilers suppress unwanted coherence before the next TR. TE and TR determine T2 and longitudinal recovery weighting. 3D spin echo supports high-resolution structural imaging.">

.. only:: html

  .. image:: /generated/gallery/11-spin-echo/images/thumb/sphx_glr_se3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/11-spin-echo/se3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D Cartesian spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slice-selective excitation and 180-degree refocusing pulse form one spin echo, followed by a radial spoke through k-space centre. Spoilers suppress unwanted coherence before the next TR. TE controls T2 weighting and TR controls longitudinal recovery. Radial spin echo supports motion-robust structural imaging.">

.. only:: html

  .. image:: /generated/gallery/11-spin-echo/images/thumb/sphx_glr_se_radial2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/11-spin-echo/se_radial2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D radial spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slice-selective excitation and 180° refocusing pulse produce a spin echo that is sampled with a spiral interleaf. Spoilers suppress unwanted coherence before the next TR. TE controls T2 weighting; off-resonance affects the spiral readout. Spiral spin echo supports rapid T2-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/11-spin-echo/images/thumb/sphx_glr_se_spiral2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/11-spin-echo/se_spiral2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D spiral spin echo</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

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

======
MPRAGE
======

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="An inversion preparation is followed after the prescribed inversion delay by a train of low-flip-angle spoiled Cartesian gradient echoes. The inversion time is measured to the first excitation centre; the corresponding central ADC sample occurs one TE later. The ordering assigns recovery times within each inversion cycle to (line, partition) views. MPRAGE is used for high-resolution 3D T1-weighted structural imaging.">

.. only:: html

  .. image:: /generated/gallery/12-mprage/images/thumb/sphx_glr_mprage3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/12-mprage/mprage3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D Cartesian MPRAGE</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="An inversion preparation is followed by a train of low-flip-angle spoiled spiral gradient echoes with Cartesian partition encoding. Interleaf and partition order determine the recovery time of the acquired data within and between inversion cycles. Stack-of-spirals MPRAGE provides rapid T1-weighted 3D structural imaging.">

.. only:: html

  .. image:: /generated/gallery/12-mprage/images/thumb/sphx_glr_mprage_stack_of_spirals3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/12-mprage/mprage_stack_of_spirals3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D stack-of-spirals MPRAGE</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="An inversion preparation is followed by a train of low-flip-angle spoiled radial gradient echoes with Cartesian partition encoding. Each spoke crosses in-plane k-space centre; spoke and partition order determine the recovery time of the acquired data within and between inversion cycles. Stack-of-stars MPRAGE provides T1-weighted 3D structural imaging with radial sampling.">

.. only:: html

  .. image:: /generated/gallery/12-mprage/images/thumb/sphx_glr_mprage_stack_of_stars3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/12-mprage/mprage_stack_of_stars3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D stack-of-stars MPRAGE</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

=============
Balanced SSFP
=============

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A balanced SSFP acquisition repeats excitation and a balanced Cartesian readout with alternating RF phase. Zero net gradient moment in every TR preserves transverse coherence and establishes a steady state governed by T2/T1 and off-resonance. A flip-angle ramp during the initial dummy repetitions can reduce transient oscillations. 2D bSSFP is widely used for cardiac cine and dynamic cardiac imaging.">

.. only:: html

  .. image:: /generated/gallery/14-bssfp/images/thumb/sphx_glr_bssfp2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/14-bssfp/bssfp2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D balanced SSFP</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

===================
Echo-planar imaging
===================

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slice-selective excitation is followed by alternating readout gradients and phase-encode blips that acquire multiple Cartesian lines in one echo train. Spoilers suppress residual transverse coherence between repetitions. Off-resonance phase accumulates during the train and produces geometric distortion along the phase-encode axis. EPI supports rapid structural imaging and functional MRI.">

.. only:: html

  .. image:: /generated/gallery/15-epi/images/thumb/sphx_glr_epi2D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/15-epi/epi2D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2D echo-planar imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slab-selective excitation is followed by alternating readout gradients with phase-encode and partition blips. The sampled (line, partition) views form a CAIPIRINHA lattice [BRE06]_, and segmented skipped-CAIPI traversal [STI21]_ distributes the lattice among shots. Spoilers suppress residual transverse coherence between repetitions; off-resonance accumulates during each echo train. 3D EPI supports rapid structural and functional imaging.">

.. only:: html

  .. image:: /generated/gallery/15-epi/images/thumb/sphx_glr_epi3D_sequence_thumb.png
    :alt:

  :doc:`/generated/gallery/15-epi/epi3D_sequence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D echo-planar imaging</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /generated/gallery/01-course/index.rst
   /generated/gallery/02-tours/index.rst
   /generated/gallery/10-gradient-echo/index.rst
   /generated/gallery/11-spin-echo/index.rst
   /generated/gallery/13-fast-spin-echo/index.rst
   /generated/gallery/12-mprage/index.rst
   /generated/gallery/14-bssfp/index.rst
   /generated/gallery/15-epi/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: gallery_python.zip </generated/gallery/gallery_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: gallery_jupyter.zip </generated/gallery/gallery_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
