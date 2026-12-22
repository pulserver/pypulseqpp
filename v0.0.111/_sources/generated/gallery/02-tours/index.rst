

.. _sphx_glr_generated_gallery_02-tours:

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


.. toctree::
   :hidden:

   /generated/gallery/02-tours/01_fid_and_spin_echo
   /generated/gallery/02-tours/02_slice_selective_excitation
   /generated/gallery/02-tours/03_epi
   /generated/gallery/02-tours/04_multi_echo
   /generated/gallery/02-tours/05_segmented_epi
   /generated/gallery/02-tours/06_spiral
   /generated/gallery/02-tours/07_ramp_sampled_readout
   /generated/gallery/02-tours/08_twisting_radial_readout
   /generated/gallery/02-tours/09_minimum_phase_excitation
   /generated/gallery/02-tours/10_rf_pulses_and_preparations
   /generated/gallery/02-tours/11_sampling_and_view_order
   /generated/gallery/02-tours/12_refocusing_trains
   /generated/gallery/02-tours/13_ptx_and_gradient_tools
   /generated/gallery/02-tours/14_acoustics_and_chains

