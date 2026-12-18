"""Forward-EPG optimization of fixed-prescription Busse angle controls."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay, cKDTree

from ._busse import _integer, _schedule_slopes
from ._fse_contrast import _effective_te_slopes


@lru_cache(maxsize=4)
def _weights(shape, length, encoded):
    echo_map = np.frombuffer(encoded, dtype=np.int32).reshape(shape)
    points = np.argwhere(echo_map >= 0)
    if min(shape) < 3 or len(points) < 4:
        raise ValueError(
            "Busse PSF optimization needs a two-dimensional encoding plane"
        )
    y, z = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    radius = np.hypot(
        (y - shape[0] // 2) / (shape[0] / 2), (z - shape[1] // 2) / (shape[1] / 2)
    )
    keep = radius < 1
    grid = np.c_[y[keep], z[keep]]
    triangulation = Delaunay(points)
    simplex = triangulation.find_simplex(grid)
    inside = simplex >= 0
    vertices = triangulation.simplices[simplex[inside]]
    transform = triangulation.transform[simplex[inside]]
    barycentric = np.einsum(
        "ijk,ik->ij", transform[:, :2], grid[inside] - transform[:, 2]
    )
    barycentric = np.c_[barycentric, 1 - barycentric.sum(1)]
    echoes = echo_map[points[:, 0], points[:, 1]]
    rows = np.repeat(np.flatnonzero(inside), 3)
    columns = echoes[vertices].ravel()
    values = barycentric.ravel()
    outside = np.flatnonzero(~inside)
    nearest = cKDTree(points).query(grid[outside])[1]
    rows = np.r_[rows, outside]
    columns = np.r_[columns, echoes[nearest]]
    values = np.r_[values, np.ones(len(outside))]
    projection = csr_matrix((values, (rows, columns)), shape=(len(grid), length))
    aperture = 0.5 * (1 + np.cos(np.pi * np.clip((radius[keep] - 0.95) / 0.05, 0, 1)))
    projection = projection.multiply(aperture[:, None]).tocsr()
    basis = np.zeros((*shape, length))
    basis[keep] = projection.toarray()
    psf = np.fft.ifft2(np.fft.ifftshift(basis, axes=(0, 1)), axes=(0, 1), norm="ortho")
    dy = np.fft.fftfreq(shape[0]) * shape[0]
    dz = np.fft.fftfreq(shape[1]) * shape[1]
    displacement = dy[:, None] ** 2 + dz[None, :] ** 2
    flat = psf.reshape(-1, length)
    energy = (projection.T @ projection).toarray()
    moment = (flat.conj().T @ (displacement.ravel()[:, None] * flat)).real
    energy.flags.writeable = moment.flags.writeable = False
    return energy, moment


def psf_weights(echo_map, length):
    """Return ideal-interpolation PSF energy and squared-radius forms.

    ``echo_map`` is a phase/partition plane of acquired echo indices; -1
    marks unsampled points. Distances are in native phase/partition voxels.
    A common 5% cosine aperture taper is included. This is an idealized
    interpolation model, not a model of a nonlinear reconstruction.
    """
    plane = np.ascontiguousarray(echo_map, dtype=np.int32)
    return _weights(plane.shape, length, plane.tobytes())


class _ForwardSignal:
    """Echo magnitudes of a train over a tissue/B1 ensemble, and their derivatives.

    The train is blochsim's FSE with the first echo at ``first_echo_time``,
    played ``repetitions`` times at ``tr`` so that the last playing starts from
    the steady state. Derivatives with respect to the flip angles are taken in
    forward mode, one pass per direction, through blochsim's native kernels.
    """

    def __init__(self, length, *, esp, first_echo_time, tr, t1_ms, t2_ms, b1_scales):
        from blochsim.simulators import FSESimulator

        class TimedFSE(FSESimulator):
            def layout(
                self, *, flip, ESP, phases=0.0, exc_flip=90.0, exc_phase=90.0, TR=1e6
            ):
                parts = super().layout(
                    flip=flip,
                    ESP=ESP,
                    phases=phases,
                    exc_flip=exc_flip,
                    exc_phase=exc_phase,
                    TR=TR,
                )
                # FSESimulator takes ESP/TR in ms but returns event times in s.
                extra = first_echo_time - esp
                return [
                    (time + (extra / 2 if i == 1 else extra if i > 1 else 0), op)
                    for i, (time, op) in enumerate(parts)
                ]

        self.model = TimedFSE(
            ESP=esp * 1e3,
            states=2 * length + 1,
            T1=list(t1_ms) * len(b1_scales),
            T2=list(t2_ms) * len(b1_scales),
            B1=np.repeat(b1_scales, len(t1_ms)).tolist(),
        )
        self.tr_ms = tr * 1e3

    def _simulate(self, flip):
        return self.model.simulate(flip=flip, TR=self.tr_ms, repetitions=8)

    def __call__(self, flips):
        """Magnitudes ``(tissues, echoes)`` of ``flips`` (rad)."""
        import torch

        signal = self._simulate(torch.as_tensor(np.rad2deg(flips), dtype=torch.float64))
        return signal.abs().numpy().astype(np.float64, copy=False)

    def slopes(self, flips, directions):
        """Return magnitudes and their derivatives along ``directions``.

        ``flips`` and ``directions`` ``(k, echoes)`` are in radians; returns
        ``(tissues, echoes)`` and ``(k, tissues, echoes)``. Exact, by reverse mode
        through blochsim's native kernel, as blochsim differentiates a sequence
        argument: one backward pass gives ``J^T u`` as a function of ``u``, and its
        derivative along each direction is ``J d``.
        """
        import torch

        flip = torch.as_tensor(np.rad2deg(flips), dtype=torch.float64).requires_grad_(
            True
        )
        tangents = torch.as_tensor(np.rad2deg(directions), dtype=torch.float64)
        with torch.enable_grad():
            signal = self._simulate(flip)
            parts = torch.view_as_real(signal) if signal.is_complex() else signal
            cotangent = torch.zeros_like(parts, requires_grad=True)
            (pulled,) = torch.autograd.grad(parts, flip, cotangent, create_graph=True)
            changes = []
            for tangent in tangents:
                (pushed,) = torch.autograd.grad(
                    pulled, cotangent, tangent, retain_graph=True
                )
                changes.append(
                    torch.view_as_complex(pushed.contiguous())
                    if signal.is_complex()
                    else pushed
                )
        signal = signal.detach()
        changes = torch.stack(changes).detach()
        magnitude = signal.abs()
        slopes_ = (signal.conj() * changes).real / magnitude.clamp_min(1e-30)
        return (
            magnitude.numpy().astype(np.float64, copy=False),
            slopes_.numpy().astype(np.float64, copy=False),
        )


def _psf_radius(signal, slopes, energy_form, moment_form):
    """Ideal-interpolation PSF RMS radius per tissue, and its derivatives.

    ``signal`` is ``(tissues, echoes)`` and ``slopes`` ``(k, tissues,
    echoes)``; returns ``(tissues,)`` and ``(k, tissues)``.
    """
    energy = np.einsum("ti,ij,tj->t", signal, energy_form, signal, optimize=True)
    moment = np.einsum("ti,ij,tj->t", signal, moment_form, signal, optimize=True)
    d_energy = 2 * np.einsum("ti,ij,ktj->kt", signal, energy_form, slopes)
    d_moment = 2 * np.einsum("ti,ij,ktj->kt", signal, moment_form, slopes)
    energy = np.maximum(energy, 1e-20)
    moment = np.maximum(moment, 0)
    radius = np.sqrt(moment / energy)
    with np.errstate(invalid="ignore", divide="ignore"):
        d_radius = (d_moment / energy - moment * d_energy / energy**2) / (2 * radius)
    return radius, np.where(radius > 0, d_radius, 0.0)


#: How far, in degrees, the fit may move each angle control from its
#: prescription; the maximum moves only down.
_REACH_DEG = 20.0
#: The smallest gap, in degrees, between consecutive angle controls.
_GAP_DEG = 5.0
#: The signed contrast each B1 case may lose, relative to the prescription.
_CONTRAST_LOSS = 0.045


def _optimize_controls(
    length,
    *,
    minimum_flip_angle,
    centre_flip_angle,
    maximum_flip_angle,
    centre_echo,
    startup_echoes,
    initial_decay,
    esp,
    first_echo_time,
    tr,
    echo_map,
    t1_ms,
    t2_ms,
    b1_scales,
    contrast_pair,
    effective_te=None,
):
    """Fit the minimum, centre and maximum angle of a Busse train for low RF energy and a narrow point-spread function.

    The objective is the sum of the train's RF energy, the sum of its squared
    angles, and the mean ideal-interpolation PSF RMS radius over the
    tissue/B1 ensemble, each relative to the prescribed train's. Each control
    moves at most 20 degrees from its prescription, the maximum only down, so
    no fitted train plays above the prescribed maximum; consecutive controls
    stay 5 degrees apart. The fit holds:

    - the contrast-equivalent TE at the centre echo within min(0.1 ms, 5 %
      ESP) of ``effective_te`` (seconds), or of the prescribed train's where
      ``effective_te`` is ``None``, using relaxation-free CPMG EPG at T1/T2 =
      1.0/0.1 s;
    - the RF energy within the prescribed train's;
    - the magnitude of each B1 case's signed (bright-minus-dark) contrast at
      the centre echo within 4.5 % of the prescribed train's.

    The startup count, centre echo and initial decay are fixed. Returns the
    angles (rad); an unconverged or infeasible fit raises ``ValueError``.
    """
    try:
        from blochsim.simulators import FSESimulator  # noqa: F401
    except ImportError as error:
        raise ImportError("Busse optimization requires pypulseqpp[design]") from error
    from blochsim.sequence import execution_device

    prescribed = np.rad2deg([minimum_flip_angle, centre_flip_angle, maximum_flip_angle])
    baseline, _ = _schedule_slopes(
        length, *prescribed, centre_echo, float(initial_decay)
    )
    acquired = length - startup_echoes
    energy_form, moment_form = psf_weights(echo_map, acquired)
    low = np.maximum(prescribed - _REACH_DEG, 1.0)
    high = prescribed + _REACH_DEG
    high[2] = prescribed[2]
    with execution_device("cpu"):
        forward = _ForwardSignal(
            length,
            esp=esp,
            first_echo_time=first_echo_time,
            tr=tr,
            t1_ms=t1_ms,
            t2_ms=t2_ms,
            b1_scales=b1_scales,
        )
        signal = forward(baseline)
        reference_radius = _psf_radius(
            signal[:, startup_echoes:],
            np.zeros((1, *signal[:, startup_echoes:].shape)),
            energy_form,
            moment_form,
        )[0].mean()
        reference = signal.reshape(len(b1_scales), len(t1_ms), length)
        bright, dark = contrast_pair
        reference_contrast = (
            reference[:, bright, centre_echo] - reference[:, dark, centre_echo]
        )
        if not np.all(np.isfinite(reference_contrast)) or reference_radius <= 0:
            raise ValueError("The prescribed model contrast must be finite")
        contrast_scale = np.maximum(abs(reference_contrast), 1e-8)
        budget = np.sum(baseline**2)
        if effective_te is None:
            times, _ = _effective_te_slopes(
                baseline[: centre_echo + 1],
                np.zeros((1, centre_echo + 1)),
                esp,
                first_echo_time,
            )
            effective_te = float(times[-1])
        tolerance = min(1e-4, 0.05 * esp) / esp
        cached = {}

        def evaluate(x):
            if np.array_equal(cached.get("x"), x):
                return cached["value"]
            flips, jacobian = _schedule_slopes(
                length, *x, centre_echo, float(initial_decay)
            )
            # d flips / d control, one row per control, per degree.
            directions = np.deg2rad(1.0) * jacobian.T
            signal, slopes = forward.slopes(flips, directions)
            radius, d_radius = _psf_radius(
                signal[:, startup_echoes:],
                slopes[:, :, startup_echoes:],
                energy_form,
                moment_form,
            )
            energy = np.sum(flips**2)
            d_energy = 2 * directions @ flips
            loss = energy / budget + radius.mean() / reference_radius
            gradient = d_energy / budget + d_radius.mean(1) / reference_radius
            tissue = signal.reshape(len(b1_scales), len(t1_ms), length)
            d_tissue = slopes.reshape(3, len(b1_scales), len(t1_ms), length)
            contrast = tissue[:, bright, centre_echo] - tissue[:, dark, centre_echo]
            d_contrast = (
                d_tissue[:, :, bright, centre_echo] - d_tissue[:, :, dark, centre_echo]
            )
            times, d_times = _effective_te_slopes(
                flips[: centre_echo + 1],
                directions[:, : centre_echo + 1],
                esp,
                first_echo_time,
            )
            deviation = (times[-1] - effective_te) / esp
            d_deviation = d_times[:, -1] / esp
            constraints = np.concatenate(
                [
                    (contrast - reference_contrast) / contrast_scale + _CONTRAST_LOSS,
                    [1.0 - energy / budget],
                    [tolerance - deviation, tolerance + deviation],
                    [x[1] - x[0] - _GAP_DEG, x[2] - x[1] - _GAP_DEG],
                ]
            )
            d_constraints = np.concatenate(
                [
                    d_contrast.T / contrast_scale[:, None],
                    -d_energy[None, :] / budget,
                    np.stack([-d_deviation, d_deviation]),
                    [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]],
                ]
            )
            value = (loss, gradient, constraints, d_constraints, flips)
            cached.update(x=x.copy(), value=value)
            return value

        result = minimize(
            lambda x: evaluate(x)[:2],
            prescribed,
            method="SLSQP",
            jac=True,
            bounds=tuple(zip(low, high, strict=True)),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda x: evaluate(x)[2],
                    "jac": lambda x: evaluate(x)[3],
                }
            ],
            options={"maxiter": 30, "ftol": 1e-5},
        )
        final = evaluate(result.x)
        if not result.success or min(final[2]) < -1e-4:
            raise ValueError(
                f"Busse control optimization did not converge: {result.message}"
            )
        return final[4].copy()


def fit_busse_schedule(
    length: int,
    *,
    echo_map: np.ndarray,
    echo_spacing: float,
    first_echo_time: float,
    repetition_time: float,
    t1: tuple[float, ...],
    t2: tuple[float, ...],
    b1_scales: tuple[float, ...],
    contrast_pair: tuple[int, int],
    minimum_flip_angle: float = np.deg2rad(25.0),
    centre_flip_angle: float = np.deg2rad(70.0),
    maximum_flip_angle: float = np.deg2rad(120.0),
    centre_echo: int | None = None,
    startup_echoes: int = 6,
    initial_decay: float = 1.3,
    effective_te: float | None = None,
) -> np.ndarray:
    """Optimise Busse refocusing angle controls for RF energy and point-spread-function width.

    The objective is the sum of two normalized quantities: RF energy
    (approximated by the sum of squared flip angles) and the mean RMS radius
    of the point-spread function for ``echo_map``, evaluated over the tissue
    and B1 ensemble. Both are normalized to the prescribed train. Forward
    EPG and its derivatives are computed with blochsim. Each angle control
    can deviate by at most 20 degrees from its prescribed value, and the
    maximum angle may only decrease. Startup count, centre echo and initial
    decay are fixed.

    Parameters
    ----------
    length : int
        Total number of refocusing pulses, including startup pulses.
    echo_map : numpy.ndarray
        Echo index of each sampled view, shape ``(n_y, n_z)``; ``-1`` where
        a view is not sampled.
    echo_spacing : float
        Echo spacing (s).
    first_echo_time : float
        Time of the first echo (s).
    repetition_time : float
        Repetition time of one train (s).
    t1, t2 : tuple of float
        Longitudinal and transverse relaxation times (s) of each tissue.
    b1_scales : tuple of float
        Transmit scale factors of the B1 cases.
    contrast_pair : tuple of int
        Indices into ``t1`` and ``t2`` of the brighter and the darker tissue
        whose signed contrast the fit preserves.
    minimum_flip_angle : float, default=np.deg2rad(25.0)
        Prescribed minimum refocusing angle (rad).
    centre_flip_angle : float, default=np.deg2rad(70.0)
        Prescribed angle at ``centre_echo`` (rad).
    maximum_flip_angle : float, default=np.deg2rad(120.0)
        Prescribed first and final angle (rad).
    centre_echo : int | None, default=None
        Zero-based pulse index of the centre echo, counting startup pulses.
        ``None`` is the middle of the acquired echoes.
    startup_echoes : int, default=6
        Leading unacquired pulses.
    initial_decay : float, default=1.3
        Initial exponential time constant (echoes).
    effective_te : float | None, default=None
        Target contrast-equivalent TE (s) at the centre echo; None uses the
        value of the prescribed train.

    Returns
    -------
    numpy.ndarray
        Refocusing angles (rad), shape ``(length,)``, including startup.

    Raises
    ------
    ValueError
        If the fit does not converge or the prescribed contrast is not finite.
    ImportError
        If blochsim is not installed.

    Notes
    -----
    The optimized centre-echo contrast-equivalent TE must differ from the
    target by at most the smaller of 0.1 ms and 5% of the echo spacing. The
    RF energy cannot exceed the prescribed train's energy. For each B1 scale,
    the signed contrast (bright minus dark) at the centre echo cannot decrease
    by more than 4.5% of the magnitude of the prescribed contrast.

    See Also
    --------
    make_busse_schedule : the prescribed train used as the optimization reference.

    Examples
    --------
    >>> import numpy as np
    >>> import pypulseqpp as pp
    >>> echo_map = np.arange(10)[:, None] * np.ones((1, 8), dtype=np.int32)
    >>> angles = pp.fit_busse_schedule(
    ...     16,
    ...     echo_map=echo_map,
    ...     echo_spacing=5e-3,
    ...     first_echo_time=5e-3,
    ...     repetition_time=0.5,
    ...     t1=(1.2, 1.4, 3.6),
    ...     t2=(0.035, 0.03, 0.25),
    ...     b1_scales=(1.0,),
    ...     contrast_pair=(2, 0),
    ...     startup_echoes=6,
    ... )
    >>> angles.shape
    (16,)
    """
    startup = _integer(startup_echoes, "startup_echoes")
    centre = (
        startup + (length - startup - 1) // 2
        if centre_echo is None
        else _integer(centre_echo, "centre_echo")
    )
    return _optimize_controls(
        length,
        minimum_flip_angle=minimum_flip_angle,
        centre_flip_angle=centre_flip_angle,
        maximum_flip_angle=maximum_flip_angle,
        centre_echo=centre,
        startup_echoes=startup,
        initial_decay=initial_decay,
        esp=echo_spacing,
        first_echo_time=first_echo_time,
        tr=repetition_time,
        echo_map=echo_map,
        t1_ms=tuple(1e3 * value for value in t1),
        t2_ms=tuple(1e3 * value for value in t2),
        b1_scales=b1_scales,
        contrast_pair=contrast_pair,
        effective_te=effective_te,
    )
