"""PyPulseq-compatible sequence design and analysis over a C++ core."""

from __future__ import annotations

import functools as _functools
import importlib as _importlib
import inspect as _inspect
import re as _re
import textwrap as _textwrap
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version

import pypulseq as _pypulseq

from . import _events
from ._adiabatic import make_adiabatic_pulse as _make_adiabatic_pulse
from ._b1_pulses import make_b1_selective_pulse as _make_b1_selective_pulse
from ._b1_pulses import make_bloch_siegert_pulse as _make_bloch_siegert_pulse
from ._block_to_events import block_to_events as _block_to_events
from ._calc_rf_bandwidth import calc_rf_bandwidth as _calc_rf_bandwidth
from ._calc_rf_power import calc_rf_power as _calc_rf_power
from ._check_timing import check_timing as _check_timing
from ._check_timing import print_error_report as _print_error_report
from ._events import as_namespace as _as_namespace
from ._events import convert as _convert
from ._events import interoperating as _interoperating
from ._examples import EXAMPLES as _EXAMPLES
from ._gradients import concatenate_gradients as _concatenate_gradients
from ._gradients import make_crusher as _make_crusher
from ._gradients import make_phase_blip as _make_phase_blip
from ._gradients import make_phase_encoding as _make_phase_encoding
from ._gradients import make_wave_gradients as _make_wave_gradients
from ._make_hexagon_gradient_area import (
    make_hexagon_gradient_area as _make_hexagon_gradient_area,
)
from ._make_label import make_label as _make_label
from ._make_rf_shim import make_rf_shim as _make_rf_shim
from ._make_rotation import make_rotation as _make_rotation
from ._module_costs import ModuleCost, module_costs
from ._offsets import calc_absolute_offsets
from ._opts import (
    MAX_B1_DERATE,
    MAX_GRAD_DERATE,
    MAX_PNS_DERATE,
    MAX_SLEW_DERATE,
    apply_system_derates,
    cap_system,
    module_system,
    with_module_caps,
)
from ._opts import Opts as _Opts
from ._opts import default_system as _default_system
from ._ptx import calc_rf_shim, split_ptx_pulse
from ._ptx import make_ptx_pulse as _make_ptx_pulse
from ._ptx import make_spokes_pulse as _make_spokes_pulse
from ._results import RfDefinition, RfInstances
from ._rf_pulses import make_2d_selective_pulse as _make_2d_selective_pulse
from ._rf_pulses import make_half_passages as _make_half_passages
from ._rf_pulses import make_recursive_slr_pulses as _make_recursive_slr_pulses
from ._rf_pulses import make_slr_pulse as _make_slr_pulse
from ._rf_pulses import make_sms_pulse as _make_sms_pulse
from ._rf_pulses import make_spsp_pulse as _make_spsp_pulse
from ._sequence import Sequence as _Sequence
from ._sim_rf import sim_bloch as _sim_bloch
from ._sim_rf import sim_rf as _sim_rf
from ._slice_encoding import make_gslider_pulse as _make_gslider_pulse
from ._slice_encoding import make_hadamard_pulse as _make_hadamard_pulse
from ._slice_encoding import make_pins_pulse as _make_pins_pulse
from ._sound import gradient_sound
from ._timing import (
    calc_adc_timing,
    ceil_to_raster,
    round_to_raster,
)
from ._traj_to_grad import traj_to_grad as _traj_to_grad
from ._trajectories import (
    calc_radial_trajectory,
    calc_rosette_trajectory,
    calc_spiral_trajectory,
)
from ._transform_fov import TransformFOV as _TransformFOV

try:
    __version__ = _distribution_version(__name__)
except _PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0.dev0"

#: Upstream names that are not re-exported: the shape codec and the unit
#: helper, which upstream exposes as modules rather than as vocabulary.
_EXCLUDED = {"compress_shape", "convert", "decompress_shape"}

#: Upstream callables that must not be wrapped. Wrapping a class would
#: replace its constructor with a plain function.
_UNWRAPPED = {"SigpyPulseOpts"}

#: Upstream names that resolve here but are not advertised. Reachable and
#: advertised are different promises: ``pp.x`` answers for any script written
#: against upstream, while ``__all__`` shows the vocabulary a sequence is
#: written in. ``eps`` is a raster comparison tolerance and ``round_half_up``
#: a rounding fix, neither of which describes a sequence;
#: ``make_sigpy_pulse`` is upstream's spelling of :func:`make_slr_pulse` and
#: ``SigpyPulseOpts`` its argument bundle, which has nothing here to
#: configure; ``calc_SAR`` is upstream's placeholder that raises a
#: deprecation error; ``calc_ramp`` raises on any join that needs an
#: intermediate point, a problem :func:`traj_to_grad` solves.
_UNADVERTISED = {
    "SigpyPulseOpts",
    "calc_SAR",
    "calc_ramp",
    "check_timing",
    "eps",
    "make_sigpy_pulse",
    "print_error_report",
    "round_half_up",
}

for _name in dir(_pypulseq):
    if _name.startswith("_") or _name in _EXCLUDED:
        continue
    _value = getattr(_pypulseq, _name)
    if (
        callable(_value)
        and not _inspect.ismodule(_value)
        and not isinstance(_value, type)
        and _name not in _UNWRAPPED
    ):
        _value = _interoperating(_value)
    globals()[_name] = _value
del _name, _value


def _fast_scale_grad(upstream):
    """Wrap `scale_grad` so compiled gradients skip namespace conversion.

    A compiled trapezoid or arbitrary gradient is scaled in C++, with limits
    checked there when ``system`` is given. Anything the C++ path rejects with
    TypeError, including a namespace, goes to upstream's function.
    """
    scaled = _events.scaled_gradient

    @_functools.wraps(upstream)
    def scale_grad(grad, scale, system=None):
        try:
            if system is None:
                return scaled(grad, scale)
            return scaled(grad, scale, system.max_grad, system.max_slew)
        except TypeError:
            pass
        return upstream(grad, scale, system=system)

    # Not the generic decorator's note, which describes the path this skips.
    scale_grad.__doc__ = _events._noted(
        upstream.__wrapped__.__doc__,
        "    A trapezoid or gradient event built here is scaled in C++: the copy\n"
        "    has its amplitude multiplied, and an arbitrary waveform's\n"
        "    normalised samples are not touched. Given ``system``, the scaled\n"
        "    peak and slew are checked against ``system.max_grad`` and\n"
        "    ``system.max_slew`` in the same call. A PyPulseq namespace goes\n"
        "    through PyPulseq's own function and comes back as an event.\n",
    )
    return scale_grad


scale_grad = _fast_scale_grad(globals()["scale_grad"])

# The factories, which hand back events with their fields in slots.
for _factory in _events.__all__:
    globals()[_factory] = getattr(_events, _factory)
del _factory

# Ours, until upstream has them.
make_label = _make_label
make_rf_shim = _make_rf_shim
TransformFOV = _TransformFOV
make_rotation = _make_rotation

# Upstream leaves this one in a module of the same name, and hands a list
# of events back inside a tuple rather than as the tuple its own docstring
# promises.
block_to_events = _interoperating(_block_to_events)

# Ours, over upstream's: a hard pulse answers its own width rather than zero.
calc_rf_bandwidth = _interoperating(_calc_rf_bandwidth)

# Ours, over upstream's: the channels of a pTx pulse add their powers.
calc_rf_power = _calc_rf_power

# Ours, over upstream's: its two sweeps, with BIR-4 and GOIA-WURST beside them.
make_adiabatic_pulse = _make_adiabatic_pulse

# Ours, over upstream's: the rasters both vendors can play.
Opts = _Opts

# Pulseq's, where upstream has not ported them. Those taking events go
# through the interoperation decorator, because each is written against the
# namespaces upstream's own helpers build; sim_bloch takes only arrays.
make_hexagon_gradient_area = _interoperating(_make_hexagon_gradient_area)
sim_rf = _interoperating(_sim_rf)
sim_bloch = _sim_bloch

# Waveform and pulse design. Each goes through the interoperation decorator
# for the same reason: the bodies build with PyPulseq's own factories and
# helpers, which want namespaces.
concatenate_gradients = _interoperating(_concatenate_gradients)
make_2d_selective_pulse = _interoperating(_make_2d_selective_pulse)
make_crusher = _interoperating(_make_crusher)
make_half_passages = _interoperating(_make_half_passages)
make_phase_blip = _interoperating(_make_phase_blip)
make_phase_encoding = _interoperating(_make_phase_encoding)
make_slr_pulse = _interoperating(_make_slr_pulse)
#: Upstream's spelling of the same design, which pulls in no sigpy: its
#: SigpyPulseOpts argument bundle has nothing here to configure.
make_sigpy_pulse = make_slr_pulse
make_sms_pulse = _interoperating(_make_sms_pulse)
make_recursive_slr_pulses = _interoperating(_make_recursive_slr_pulses)
make_b1_selective_pulse = _interoperating(_make_b1_selective_pulse)
make_bloch_siegert_pulse = _interoperating(_make_bloch_siegert_pulse)
make_gslider_pulse = _interoperating(_make_gslider_pulse)
make_hadamard_pulse = _interoperating(_make_hadamard_pulse)
make_pins_pulse = _interoperating(_make_pins_pulse)
make_ptx_pulse = _interoperating(_make_ptx_pulse)
make_spokes_pulse = _interoperating(_make_spokes_pulse)
make_spsp_pulse = _interoperating(_make_spsp_pulse)
make_wave_gradients = _interoperating(_make_wave_gradients)

# Ours, over upstream's: a path is re-parameterised within the limits rather
# than differentiated at whatever spacing it arrived with.
traj_to_grad = _traj_to_grad

# Ours outright: upstream's Sequence is a different implementation, and
# this is the one with the compiled core under it.
Sequence = _Sequence

# The timing check, which reads the compiled core's own tables. The name
# upstream carries here is its module rather than a callable.
check_timing = _check_timing
print_error_report = _print_error_report

#: Factories whose returned events are compiled, not namespaces.
_SLOTTED = frozenset(_events.__all__) | {
    "make_extended_trapezoid_area",
    "make_label",
    "make_rf_shim",
}

#: The vocabulary a sequence is written in, listed by hand so a name upstream
#: adds is not advertised until it is reviewed. Every upstream name still
#: resolves: ``import pypulseqpp as pp`` answers ``pp.x`` for any script
#: written against ``pypulseq``.
__all__ = [
    "MAX_B1_DERATE",
    "MAX_GRAD_DERATE",
    "MAX_PNS_DERATE",
    "MAX_SLEW_DERATE",
    "PD_CENTRE",
    "PD_MAXIMUM_ANGLE_DEG",
    "PD_PERIPHERY",
    "ModuleCost",
    "Opts",
    "RfDefinition",
    "RfInstances",
    "Sequence",
    "TransformFOV",
    "__version__",
    "add_gradients",
    "add_supported_label",
    "align",
    "apply_system_derates",
    "block_to_events",
    "calc_absolute_offsets",
    "calc_adc_segments",
    "calc_adc_timing",
    "calc_caipi_shift",
    "calc_cartesian_plane_sampling_probability",
    "calc_duration",
    "calc_fse_effective_te",
    "calc_golden_angles",
    "calc_projection_shell",
    "calc_radial_trajectory",
    "calc_raga_angles",
    "calc_raga_size",
    "calc_rf_bandwidth",
    "calc_rf_center",
    "calc_rf_power",
    "calc_rf_shim",
    "calc_rosette_trajectory",
    "calc_spiral_trajectory",
    "calc_tiny_golden_angles",
    "calc_uniform_angles",
    "cap_system",
    "ceil_to_raster",
    "concatenate_gradients",
    "count_cartesian_plane_sampling",
    "disable_trace",
    "enable_trace",
    "fit_busse_schedule",
    "get_supported_labels",
    "gradient_sound",
    "make_2d_selective_pulse",
    "make_adc",
    "make_adiabatic_pulse",
    "make_arbitrary_grad",
    "make_arbitrary_rf",
    "make_b1_selective_pulse",
    "make_bloch_siegert_pulse",
    "make_block_pulse",
    "make_busse_schedule",
    "make_cartesian_axis_sampling",
    "make_cartesian_plane_sampling",
    "make_centric_order",
    "make_complementary_order",
    "make_crusher",
    "make_delay",
    "make_digital_output_pulse",
    "make_epi_shot_offsets",
    "make_extended_trapezoid",
    "make_extended_trapezoid_area",
    "make_gauss_pulse",
    "make_gslider_pulse",
    "make_hadamard_pulse",
    "make_half_passages",
    "make_hexagon_gradient_area",
    "make_label",
    "make_linear_order",
    "make_loop_order",
    "make_pclo_order",
    "make_pd_target_schedule",
    "make_phase_blip",
    "make_phase_cycling_schedule",
    "make_phase_encoding",
    "make_pins_pulse",
    "make_ptx_pulse",
    "make_radial_adaptive_order",
    "make_radial_order",
    "make_recursive_slr_pulses",
    "make_rf_shim",
    "make_rf_spoiling_schedule",
    "make_rotation",
    "make_shuffling_order",
    "make_sinc_pulse",
    "make_slice_packets",
    "make_slr_pulse",
    "make_sms_pulse",
    "make_soft_delay",
    "make_spokes_pulse",
    "make_spsp_pulse",
    "make_trapezoid",
    "make_traps_schedule",
    "make_trigger",
    "make_view_trains",
    "make_wave_gradients",
    "module_costs",
    "module_system",
    "plot",
    "points_to_waveform",
    "rotate",
    "rotate_3d",
    "round_to_raster",
    "scale_grad",
    "select_busse_centre_echo",
    "sim_bloch",
    "sim_rf",
    "split_gradient",
    "split_gradient_at",
    "split_ptx_pulse",
    "traj_to_grad",
    "with_module_caps",
]


#: Why a name that looks as though it should be here is not. Reaching for one
#: gets this rather than a bare AttributeError, which would read as an
#: oversight.
_WITHHELD = {
    "add_ramps": (
        "not exposed: it joins a trajectory to zero with calc_ramp, and "
        "calc_ramp raises on any join needing more than zero intermediate "
        "points. traj_to_grad solves the same problem."
    ),
    "add_custom_label": (
        "there is nothing to register: make_label takes any name, writing "
        "and reading round-trip it, and a label an interpreter does not know "
        "it ignores."
    ),
    "convert": "a unit-conversion module rather than authoring vocabulary; import it from pypulseq.",
    "compress_shape": "a shape codec rather than authoring vocabulary; import it from pypulseq.",
    "decompress_shape": "a shape codec rather than authoring vocabulary; import it from pypulseq.",
}


#: The sampling and scan-loop surface, by private module: Cartesian support
#: (coordinates and boolean masks), temporal ordering of a selected set
#: (loop traversal and echo-train assignment), EPI within-shot offsets,
#: non-Cartesian orientations, and per-repetition RF phase and flip
#: schedules. The shipped sequences are written against these names.
_SAMPLING = {
    "_angles": (
        "calc_golden_angles",
        "calc_projection_shell",
        "calc_raga_angles",
        "calc_raga_size",
        "calc_tiny_golden_angles",
        "calc_uniform_angles",
    ),
    "_busse": ("select_busse_centre_echo",),
    "_busse_opt": ("fit_busse_schedule",),
    "_epi": ("make_epi_shot_offsets",),
    "_fse_contrast": ("calc_fse_effective_te",),
    "_pd_target": (
        "PD_CENTRE",
        "PD_MAXIMUM_ANGLE_DEG",
        "PD_PERIPHERY",
        "make_pd_target_schedule",
    ),
    "_masks": (
        "calc_caipi_shift",
        "calc_cartesian_plane_sampling_probability",
        "count_cartesian_plane_sampling",
        "make_cartesian_axis_sampling",
        "make_cartesian_plane_sampling",
    ),
    "_ordering": (
        "make_centric_order",
        "make_complementary_order",
        "make_linear_order",
        "make_pclo_order",
        "make_radial_adaptive_order",
        "make_radial_order",
        "make_shuffling_order",
        "make_slice_packets",
        "make_view_trains",
        "make_loop_order",
    ),
    "_schedules": (
        "make_busse_schedule",
        "make_phase_cycling_schedule",
        "make_rf_spoiling_schedule",
        "make_traps_schedule",
    ),
}

for _module, _names in _SAMPLING.items():
    _imported = _importlib.import_module(f".{_module}", __name__)
    for _sampling_name in _names:
        globals()[_sampling_name] = getattr(_imported, _sampling_name)
del _module, _names, _imported, _sampling_name


# Examples of the vocabulary taken from PyPulseq, appended to its docstrings.
# Where PyPulseq's own examples are not runnable they are replaced.
_EXAMPLES_REPLACED = {"make_soft_delay"}
for _name, _text in _EXAMPLES.items():
    _target = globals()[_name]
    _doc = _inspect.getdoc(_target) or ""
    if _name in _EXAMPLES_REPLACED:
        _doc = _re.sub(
            r"\n\nExamples\n-{8}\n.*?(?=\n\n[A-Z][A-Za-z ]+\n-{3,}\n|\Z)",
            "",
            _doc,
            flags=_re.S,
        )
    if "Examples\n--------" not in _doc:
        _target.__doc__ = (
            f"{_doc}\n\nExamples\n--------{_textwrap.dedent(_text).rstrip()}\n"
        )
del _name, _text, _target, _doc

#: The public subpackages, imported on first use. Importing them all here
#: would pull the module designers, the checks and the shipped sequences into
#: every ``import pypulseqpp``, which is most of the package for a caller who
#: wants one factory.
_SUBPACKAGES = ("cli", "io", "plot", "safety", "sequences")


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        module = _importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    reason = _WITHHELD.get(name)
    if reason is not None:
        raise AttributeError(f"pypulseqpp does not export {name!r}: {reason}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
