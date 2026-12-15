"""Examples of the vocabulary re-exported from PyPulseq, run by ``tests/test_public_docstrings.py``."""

#: The text of the Examples section of each re-exported name, as doctest lines.
EXAMPLES = {
    "add_gradients": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=500.0, duration=1e-3)
    >>> doubled = pp.add_gradients([gx, gx])
    >>> round(float(doubled.area))
    1000
    """,
    "add_supported_label": """
    >>> import pypulseqpp as pp
    >>> "MYLABEL" in pp.add_supported_label("MYLABEL")
    True
    """,
    "calc_adc_segments": """
    >>> import pypulseqpp as pp
    >>> pp.calc_adc_segments(100, 1e-6)[0] >= 1
    True
    """,
    "calc_duration": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> round(pp.calc_duration(gx, pp.make_delay(2e-3)), 6)
    0.002
    """,
    "calc_ramp": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> ramp, _ = pp.calc_ramp(np.zeros((3, 2)), np.zeros((3, 2)))[:2]
    >>> ramp.shape[0]
    3
    """,
    "calc_rf_center": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_block_pulse(1.0, duration=1e-3)
    >>> time, index = pp.calc_rf_center(rf)
    >>> round(time, 6)
    0.0005
    """,
    "calc_rf_power": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_block_pulse(1.5708, duration=1e-3)
    >>> energy, peak, rms = pp.calc_rf_power(rf)
    >>> bool(energy > 0 and peak >= rms > 0)
    True
    """,
    "calc_rf_shim": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> b1 = np.ones((2, 8, 8), dtype=complex)
    >>> weights = pp.calc_rf_shim(b1)
    >>> weights.shape
    (2,)
    """,
    "disable_trace": """
    >>> import pypulseqpp as pp
    >>> pp.enable_trace()
    >>> pp.disable_trace()
    """,
    "enable_trace": """
    >>> import pypulseqpp as pp
    >>> pp.enable_trace(limit=1)
    >>> pp.disable_trace()
    """,
    "get_supported_labels": """
    >>> import pypulseqpp as pp
    >>> "LIN" in pp.get_supported_labels()
    True
    """,
    "make_adc": """
    >>> import pypulseqpp as pp
    >>> adc = pp.make_adc(128, duration=1e-3)
    >>> adc.num_samples
    128
    """,
    "make_arbitrary_grad": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> waveform = 1000.0 * np.sin(np.linspace(0, np.pi, 100))
    >>> grad = pp.make_arbitrary_grad("x", waveform)
    >>> grad.channel
    'x'
    """,
    "make_arbitrary_rf": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> rf = pp.make_arbitrary_rf(np.hanning(50), np.pi / 2, dwell=2e-5)
    >>> round(float(rf.shape_dur), 6)
    0.001
    """,
    "make_b1_gslider_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_b1_gslider_pulse(1.5708, 20e-6, 2, 0)
    >>> rf.type
    'rf'
    """,
    "make_b1_hadamard_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_b1_hadamard_pulse(1.5708, 20e-6, 2, 0)
    >>> rf.type
    'rf'
    """,
    "make_b1_selective_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_b1_selective_pulse(1.5708, 20e-6)
    >>> rf.type
    'rf'
    """,
    "make_bloch_siegert_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_bloch_siegert_pulse(2e-6, 4e-3)
    >>> rf.type
    'rf'
    """,
    "make_block_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_block_pulse(3.14159, duration=0.5e-3)
    >>> rf.type
    'rf'
    """,
    "make_delay": """
    >>> import pypulseqpp as pp
    >>> pp.make_delay(1e-3).delay
    0.001
    """,
    "make_digital_output_pulse": """
    >>> import pypulseqpp as pp
    >>> pulse = pp.make_digital_output_pulse("ext1", duration=1e-3)
    >>> pulse.type
    'output'
    """,
    "make_extended_trapezoid": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> grad = pp.make_extended_trapezoid(
    ...     "x", amplitudes=np.array([0.0, 1e4, 0.0]), times=np.array([0.0, 1e-4, 2e-4])
    ... )
    >>> grad.channel
    'x'
    """,
    "make_extended_trapezoid_area": """
    >>> import pypulseqpp as pp
    >>> grad, _, _ = pp.make_extended_trapezoid_area(500.0, "x", 0.0, 0.0)[:3]
    >>> round(float(grad.area))
    500
    """,
    "make_gauss_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_gauss_pulse(1.5708, duration=2e-3)
    >>> rf.type
    'rf'
    """,
    "make_gslider_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_gslider_pulse(1.5708, 2, 0)
    >>> rf.type
    'rf'
    """,
    "make_hadamard_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_hadamard_pulse(1.5708, 2, 0)
    >>> rf.type
    'rf'
    """,
    "make_pins_pulse": """
    >>> import pypulseqpp as pp
    >>> parts = pp.make_pins_pulse(1.5708, 5e-3, 20e-3)
    >>> len(parts) >= 2
    True
    """,
    "make_recursive_slr_pulses": """
    >>> import pypulseqpp as pp
    >>> pulses = pp.make_recursive_slr_pulses(2)
    >>> len(pulses) >= 2
    True
    """,
    "make_rotation": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> rotation = pp.make_rotation(np.eye(3))
    >>> rotation.type
    'rot3D'
    """,
    "make_sinc_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_sinc_pulse(1.5708, duration=2e-3, time_bw_product=4)
    >>> rf.type
    'rf'
    """,
    "make_spokes_pulse": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> b1 = np.ones((2, 8, 8))
    >>> pulse = pp.make_spokes_pulse(0.1, b1, (0.2, 0.2), 5e-3)
    >>> isinstance(pulse, tuple)
    True
    """,
    "make_trapezoid": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> round(float(gx.area))
    1000
    """,
    "make_trigger": """
    >>> import pypulseqpp as pp
    >>> trigger = pp.make_trigger("physio1", duration=1e-3)
    >>> trigger.type
    'trigger'
    """,
    "module_costs": """
    >>> import pypulseqpp as pp
    >>> from pypulseqpp import sequences
    >>> seq = sequences.gre2D_sequence(n_x=32, n_y=16, n_dummy=0)
    >>> isinstance(pp.module_costs(seq, []), dict)
    True
    """,
    "module_system": """
    >>> import pypulseqpp as pp
    >>> capped = pp.with_module_caps(pp.Opts(), {"readout": {"max_grad": 10.0}})
    >>> isinstance(pp.module_system(capped, "readout"), pp.Opts)
    True
    """,
    "points_to_waveform": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> waveform = pp.points_to_waveform(
    ...     np.array([0.0, 1.0]), 1e-5, np.array([0.0, 1e-4])
    ... )
    >>> waveform.shape[0] >= 10
    True
    """,
    "rotate": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> turned = pp.rotate(gx, angle=np.pi / 2, axis="z")
    >>> turned[0].channel
    'y'
    """,
    "scale_grad": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> round(float(pp.scale_grad(gx, 0.5).area))
    500
    """,
    "split_gradient": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> up, flat, down = pp.split_gradient(gx)
    >>> flat.channel
    'x'
    """,
    "split_gradient_at": """
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> len(pp.split_gradient_at(gx, 0.5e-3))
    2
    """,
    "split_ptx_pulse": """
    >>> import pypulseqpp as pp
    >>> rf = pp.make_block_pulse(1.0, duration=1e-3)
    >>> pp.split_ptx_pulse(rf).shape[0]
    1
    """,
    "make_soft_delay": """
    >>> import pypulseqpp as pp
    >>> seq = pp.Sequence(pp.Opts())
    >>> te_delay = pp.make_soft_delay("TE", default_duration=5e-3)
    >>> _ = seq.add_block(te_delay)
    >>> seq.apply_soft_delay(TE=8e-3)
    >>> round(seq.block_durations[1], 6)
    0.008
    """,
    "rotate_3d": """
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> gx = pp.make_trapezoid("x", area=1000.0, duration=1e-3)
    >>> rotated = pp.rotate_3d(gx, rotation=[np.pi / 2])
    >>> [event.channel for event in rotated]
    ['y']
    """,
}
