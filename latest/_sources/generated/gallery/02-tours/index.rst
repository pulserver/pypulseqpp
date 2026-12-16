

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

    <div class="sphx-glr-thumbcontainer" tooltip="The simplest acquirable signal is the free induction decay (FID): a pulse tips the magnetisation into the transverse plane and the receiver records what the precessing magnetisation emits. This Tour builds that sequence, checks the flip angle of its pulses with a Bloch simulation, and then adds a refocusing pulse and a pair of crusher gradients so that the acquisition is centred on a spin echo at the prescribed echo time.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_01_fid_and_spin_echo_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/01_fid_and_spin_echo`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">FID and spin echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A slice-selective pulse is played together with a selection gradient, so that only the spins within a slab of the chosen thickness are on resonance. Three numbers specify it: the flip angle, the slice thickness and the time-bandwidth product. This Tour designs excitations with the excitation module, simulates their slice profiles, and measures how the time-bandwidth product and the duration affect the profile, the selection gradient and the peak B_1, and which combinations the gradient system admits.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_02_slice_selective_excitation_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/02_slice_selective_excitation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Slice-selective excitation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A gradient echo acquires one k-space line per excitation. Echo planar imaging (EPI) acquires the whole matrix after a single excitation. This Tour first follows the readout gradient with further readout gradients of alternating polarity, each forming an echo, and then adds a phase-encode blip between the echoes so that each echo acquires a different line.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_03_epi_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/03_epi`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Echo planar imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A multi-echo gradient echo follows the first readout gradient with further readout gradients of alternating polarity, each with its own ADC event. Each gradient traverses the same k-space line, in the opposite direction to the one before it, so the train forms one echo per gradient and needs no rewinder between them. The echoes sample the line at increasing echo times, which is what allows T_2^* to be mapped from a single repetition.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_04_multi_echo_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/04_multi_echo`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Multi-echo gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A single-shot echo planar readout acquires the whole matrix after one excitation, and its long echo train distorts the image along the phase-encode direction. A segmented readout divides the phase-encode lines of the matrix over several excitations (shots). Each shot acquires an interleaved subset of the lines, with a phase-encode blip between its echoes, so a shot has a shorter echo train.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_05_segmented_epi_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/05_segmented_epi`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Segmented echo planar imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spiral readout acquires k-space along a spiral arm instead of along straight lines or spokes. The waveform of an arm is not a trapezoid: it is solved numerically against the system limits by SpiralReadout2D, and this Tour uses the module only for the arms it designs.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_06_spiral_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/06_spiral`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Spiral readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The Cartesian readouts used so far sample on the flat top of the readout lobe, so the area under the ramps is not sampled. Sampling through the ramps as well covers the same extent of k-space in a shorter lobe, at the cost of sample positions that are not evenly spaced. This Tour writes a Cartesian readout module that samples through the ramps, compares its duration with the flat-top design at the same resolution, and measures the sample spacing along the line from the k-space analysis.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_07_ramp_sampled_readout_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/07_ramp_sampled_readout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Ramp-sampled readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A radial spoke samples the centre of k-space far more densely than the periphery: at radius k, adjacent spokes of an N-interleaf set are 2\pi k / N apart, which exceeds the Nyquist spacing 1/\mathrm{FOV} beyond a transition radius">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_08_twisting_radial_readout_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/08_twisting_radial_readout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Twisting radial readout</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The shipped excitation modules design linear-phase SLR pulses, whose energy is symmetric about the middle of the pulse. A minimum-phase design concentrates RF energy near the end of the waveform, so that at a fixed duration and time-bandwidth product the interval from the pulse to the echo is shorter. The peak B_1 is larger, and the phase of the slice profile is not linear.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_09_minimum_phase_excitation_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/09_minimum_phase_excitation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Minimum-phase excitation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The course excites one slice with an SLR pulse and inverts with an adiabatic hyperbolic secant. pypulseqpp ships further excitation and preparation modules, each built once from a prescription and played as a list of blocks like the modules of the course. This Tour designs the excitations that select several slices or a chemical species and the preparations that act on fat or on the bound pool, and simulates the profile each produces.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_10_rf_pulses_and_preparations_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/10_rf_pulses_and_preparations`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">RF pulses and preparations</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A 3D Cartesian scan acquires a set of views of the ky-kz plane and visits them in an order; a non-Cartesian scan acquires interleaves of a trajectory at a sequence of angles. pypulseqpp designs each of these from a few numbers. This Tour builds an accelerated ky-kz pattern, deals it into echo trains in three orders, compares how angle schemes cover the circle as spokes accumulate, and turns radial, spiral and rosette paths into gradients within the system limits.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_11_sampling_and_view_order_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/11_sampling_and_view_order`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Sampling, view order and non-Cartesian paths</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A 3D fast spin echo acquires a hundred or more echoes per excitation. With 180° refocusing pulses the signal decays with T2 over the train and the RF energy grows with its length; with lower, varying angles the stimulated echoes sustain the signal and the energy falls, at the price of a contrast that no longer follows the echo time. pypulseqpp designs four such trains. This Tour compares their angles, their RF energy, the signal of two tissues along the train, and the contrast-equivalent echo time of each echo.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_12_refocusing_trains_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/12_refocusing_trains`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Refocusing flip-angle trains</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="At 7 T the RF wavelength in tissue is comparable to the head, and a single transmit mode leaves a bright centre and dark periphery. A parallel-transmit (pTx) array drives each channel with its own weight (static RF shimming) or its own waveform (dynamic pTx). This Tour shims an illustrative eight-channel array, designs a spokes pulse, and then designs two gradient shapes that the trapezoid of the course cannot: the shortest lobe that starts from a non-zero amplitude, and the wave-CAIPI corkscrew.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_13_ptx_and_gradient_tools_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/13_ptx_and_gradient_tools`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Parallel transmit and gradient tools</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="An EPI readout switches its gradient at a few hundred hertz to a few kilohertz, where the gradient coil has mechanical resonances and where its sound is loudest. A shipped sequence is also often more than one file: a calibration or noise scan played before the main scan. This Tour checks a 2D EPI against a forbidden gradient band and an acoustic response, moves the switching frequency out of the band through the receiver bandwidth, and writes and reads the EPI&#x27;s chain of files.">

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

