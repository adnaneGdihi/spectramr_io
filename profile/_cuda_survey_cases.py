"""The cases of ``cuda_survey.py``: ``name -> (build, passes)``.

``build(ctx)`` returns ``(fn, bytes)``: the timed call and the bytes it must read or write once
(its inputs and outputs), the traffic of the bandwidth bound. A builder that raises is reported as
a failed row and the survey goes on.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

SEED = 7
ESPIRIT_ACS = 24
#: The arms' most common declaration (``acceleration_type: density_nested``, ``mask_direction: phase``).
SCHED = {"num_timesteps": 10, "max_acceleration": 8.0, "acceleration_range": [1.0, 8.0]}
FAMILIES = {
    "density_nested/lines": ("density_nested", {"line_axis": "y", "core_fraction": 0.03, "density_power": 1.6}),
    "density_nested/plane": ("density_nested", {"core_fraction": 0.03, "density_power": 1.6}),
    "uniform_cartesian": ("uniform_cartesian", {"line_axis": "y", "center_fraction": 0.08}),
    "variable_density_1d": ("variable_density_1d", {"line_axis": "y", "center_fraction": 0.08, "density_power": 2.0}),
    "variable_density": ("variable_density", {"core_fraction": 0.04, "density_power": 2.0}),
    "random_cartesian": ("random_cartesian", {"core_fraction": 0.04}),
    "gaussian_2d": ("variable_density_2d_gaussian", {"core_fraction": 0.04, "sigma_scaling": 0.3}),
    "nested": ("nested", {"core_fraction": 0.04}),
}  # fmt: skip
DEGRADE = (
    "rigid_motion", "gibbs", "t2star_blur", "zero_fill_interp", "recon_apodization", "resolution_snr",
    "cs_recon_artifacts", "spike", "coil_dropout", "nyquist_ghost", "random_motion", "cartesian_undersamp",
    "radial_undersamp", "complex_gaussian", "rician", "gfactor_noise", "pi_residual_aliasing", "b0", "eddy",
    "bias", "geometric_warp", "b0_geometric_distortion", "chemical_shift", "correlated_coil_noise",
)  # fmt: skip
OPTIONS = {"correlated_coil_noise": "n_coils"}
INPUTS = {k: {"voxel_mm": [1.0, 1.0, 1.0]} for k in ("gfactor_noise", "pi_residual_aliasing")}
CHAIN = [("recon_apodization", 0.8), ("slice_pve", 0.9), ("complex_gaussian", 0.4)]


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """The centred orthonormal FFT of the last two axes."""
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=dims), norm="ortho"), dim=dims
    )


class Ctx:
    """One shape on one device: ``b`` items of ``c`` coils of ``n x n``."""

    def __init__(self, b: int, c: int, n: int, device: torch.device) -> None:
        self.b, self.c, self.n, self.device = b, c, n, device
        g = torch.Generator().manual_seed(SEED)
        torch.manual_seed(SEED)  # the cases draw their other inputs on the device
        self.x = torch.complex(torch.randn((b, c, n, n), generator=g), torch.randn((b, c, n, n), generator=g)).to(device)  # fmt: skip
        # Coil k-space of an object under smooth coil maps: the rank ESPIRiT keeps, and so its cost,
        # follows the maps' smoothness (a white ACS would keep every vector).
        r = torch.linspace(-1, 1, n)
        y, x = r[:, None], r[None]
        turn = 2 * torch.pi * torch.arange(c)[:, None, None] / c
        maps = torch.exp(-((y - turn.sin()) ** 2) - (x - turn.cos()) ** 2 + 1j * turn)
        body = ((y / 0.8) ** 2 + (x / 0.6) ** 2 < 1) * (
            1 + 0.5 * torch.sin(17 * x) * torch.cos(11 * y)
        )
        noise = 0.005 * self.x.cpu()
        self.k = fft2c(maps * body + noise).to(torch.complex64).to(device)
        self.real = self.x.real.contiguous()
        self.nbytes = self.x.numel() * 8


def _op(name: str, src: str, passes: float = 2.0, **kw: Any) -> Callable:
    def build(s: Ctx) -> tuple[Callable, float]:
        from spectramr_io import dispatch

        t = getattr(s, src)
        return (lambda: dispatch.op(name, t, **kw)), passes * t.numel() * t.element_size()

    return build


def _degrade(axis: str) -> Callable:
    def build(s: Ctx) -> tuple[Callable, float]:
        from spectramr_io import gpu

        out = torch.empty_like(s.x)
        opts = {OPTIONS[axis]: s.c} if axis in OPTIONS else {}
        inp = INPUTS.get(axis, {})
        return (lambda: gpu.degrade("physics_registry", axis, s.x, 0.6, SEED, options=opts, inputs=inp, out=out)), 2 * s.nbytes  # fmt: skip

    return build


def _chain(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io.gpu_chain import degrade_chain

    return (lambda: degrade_chain(CHAIN, s.x, SEED)), 2 * s.nbytes


def _twin(s: Ctx) -> tuple[Callable, float]:
    from spectramr.data.plane.project.digital_twin_plan import twin_plan
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
    from spectramr_io.gpu_twin import degrade_twin

    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[k]: True for k in ("b0", "eddy_current", "chemical_shift", "gibbs", "motion") if k in _NATIVE_STAGE_FLAGS})  # fmt: skip
    sim = DigitalTwinSimulator(im_size=(s.n, s.n), marker_type="none", mask_axis="phase", phase_encode_axis=-2, **flags)  # fmt: skip
    stages, levels = twin_plan(sim, cf=1.0)
    print(f"  twin stages: {[k for k, _ in stages]}")
    return (lambda: degrade_twin(s.x, stages, levels, SEED)), 2 * s.nbytes


def _volume(axis: str) -> Callable:
    def build(s: Ctx) -> tuple[Callable, float]:
        from spectramr_io.gpu_volume import degrade_volume

        v = s.x[:, :1].expand(-1, 16, -1, -1).reshape(s.b, 1, 16, s.n, s.n).contiguous()
        geom = {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.0], "line_order": "centric"}
        return (lambda: degrade_volume(axis, v, 0.6, SEED, geom)), 2 * v.numel() * 8

    return build


def _power(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io import csm

    return (lambda: csm.power_iter_maps(s.k, s.c, 6)), 2 * s.nbytes


def _espirit(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io.csm_espirit import espirit_maps

    k = s.k[:2, :8]  # 24 x 24 patches determine 6 x 6 x 8 unknowns, not 6 x 6 x 16
    return (lambda: espirit_maps(k, kernel_size=6, acs_size=ESPIRIT_ACS)), 2 * k.numel() * 8


def _mask(key: str) -> Callable:
    def build(s: Ctx) -> tuple[Callable, float]:
        from spectramr_io import masks

        fam, params = FAMILIES[key]
        steps = torch.arange(s.b, device=s.device) % SCHED["num_timesteps"]
        idx = torch.arange(1, s.b + 1, device=s.device)
        return (
            lambda: masks.timestep_masks(fam, params, SCHED, steps, seed=0, indices=idx, shape=(s.n, s.n), device=s.device, dtype=torch.bool)
        ), 2 * s.b * s.n * s.n  # fmt: skip

    return build


def _cascade(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io import masks

    fam, params = FAMILIES["density_nested/lines"]
    sched = SCHED | {"num_timesteps": 100}
    return (
        lambda: masks.cascade(fam, params, sched, seed=0, shape=(s.n, s.n), device=s.device)
    ), 4.0 * 100 * s.n * s.n


def _budget(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io import masks

    n, t = s.n, 100
    lines = (
        torch.arange(n, device=s.device)[None]
        < torch.linspace(n, n // 8, t, device=s.device)[:, None]
    )
    ranking = masks.rank_lines(lines, strict=False)
    steps = torch.arange(s.b, device=s.device)
    acq = torch.ones((s.b, n), dtype=torch.bool, device=s.device)
    return (lambda: masks.budget_lines(ranking, steps, acq, strict=False)), 2.0 * s.b * n


def _nufft(adjoint: bool, plan_each: bool) -> Callable:
    def build(s: Ctx) -> tuple[Callable, float]:
        from spectramr_io import _native, dispatch, gpu

        gpu.init()
        _native.nufft2d_cuda_init(gpu._torch_library("nvidia.cufft", "libcufft"), gpu._torch_library("nvidia.cuda_nvrtc", "libnvrtc"))  # fmt: skip
        n, spokes = s.n, 64
        r = torch.linspace(-torch.pi, torch.pi, 2 * n + 1)[:-1]
        a = torch.arange(spokes)[:, None] * 1.9416
        traj = (
            torch.stack([(r * a.cos()).reshape(-1), (r * a.sin()).reshape(-1)])
            .to(s.device)
            .contiguous()
        )
        m, items = traj.shape[-1], s.b * s.c
        d, st = dispatch.frame(s.device)
        pbytes = _native.nufft2d_cuda_plan_layout(m, n, n)["bytes"]
        y = torch.randn((items, m), dtype=torch.complex64, device=s.device)
        src, dst = (y, torch.empty_like(s.x)) if adjoint else (s.x, torch.empty_like(y))

        def plan() -> torch.Tensor:
            p = torch.empty(pbytes, dtype=torch.uint8, device=s.device)
            _native.nufft2d_cuda_plan(d, st, traj.data_ptr(), m, n, n, p.data_ptr())
            return p

        kept = plan()

        def run() -> (
            torch.Tensor
        ):  # gan_mri's `_cuda_backend._apply`, with or without its per-call plan
            p = plan() if plan_each else kept
            grid = torch.empty((items, 2 * n, 2 * n), dtype=torch.complex64, device=s.device)
            work = torch.empty(_native.nufft2d_cuda_work_bytes(d, n, n, items), dtype=torch.uint8, device=s.device)  # fmt: skip
            _native.nufft2d_cuda_apply(adjoint, d, st, p.data_ptr(), m, n, n, src.data_ptr(), dst.data_ptr(), grid.data_ptr(), items, weights=0, sorted=True, work=work.data_ptr(), work_bytes=work.numel())  # fmt: skip
            return dst

        return run, 2.0 * s.nbytes

    return build


def _toeplitz(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io.toeplitz_entries import toeplitz_apply, toeplitz_kernel

    traj = (torch.rand((2, 4 * s.n * 32), device=s.device) - 0.5) * 6.28
    khat = toeplitz_kernel(traj, (s.n, s.n), torch.ones(traj.shape[-1], device=s.device))
    return (lambda: toeplitz_apply(khat, s.x)), 2.0 * s.nbytes


def _fourier_shift(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io import dispatch

    shifts = [[1.3, -0.7]] * (s.b * s.c)
    return (lambda: dispatch.op("transform:fourier_shift", s.x, shifts=shifts)), 2.0 * s.nbytes


def _mix(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io.coil_ops import coil_mix

    m = torch.randn((4, s.c), dtype=torch.complex64, device=s.device)
    return (lambda: coil_mix(m, s.x)), s.nbytes * (1 + 4 / s.c)


def _eigh(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io.hermitian import eigh

    a = torch.randn((64, s.c, s.c), dtype=torch.complex64, device=s.device)
    h = a @ a.mH
    return (lambda: eigh(h)), 16.0 * h.numel()


def _window(s: Ctx) -> tuple[Callable, float]:
    from spectramr_io import window

    roi = (96, 96)
    return (
        lambda: window.sliding_window_inference_2d(s.real, roi, lambda t: t, 0.25)
    ), 8.0 * s.real.numel()


CASES: dict[str, Callable] = {
    **{f"mask/{k}": _mask(k) for k in FAMILIES},
    "mask/cascade T=100": _cascade,
    "mask/budget_lines": _budget,
    "csm/power_iter": _power,
    "csm/espirit B=2": _espirit,
    "nufft/forward plan_each": _nufft(False, True),
    "nufft/forward": _nufft(False, False),
    "nufft/adjoint plan_each": _nufft(True, True),
    "nufft/adjoint": _nufft(True, False),
    "nufft/toeplitz_apply": _toeplitz,
    "shift/fourier": _fourier_shift,
    "shift/kspace": _op("transform:shift_kspace", "x", dy=1.3, dx=-0.7),
    "coils/unit_rss": _op("coils:unit_rss", "x", coil_axis=1, eps=1e-8),
    "coils/rss": _op("coils:rss", "x", 1.25, axis=1, keepdim=True),
    "coils/magnitude": _op("coils:magnitude", "x", 1.5),
    "coils/mix": _mix,
    "eigh 64": _eigh,
    "norm/zscore": _op("norm:zscore", "real"),
    "norm/minmax": _op("norm:minmax", "real"),
    "norm/percentile": _op("norm:percentile", "real"),
    "norm/kspace_normalize": _op("norm:kspace_normalize", "x"),
    "norm/kspace_normalize log": _op("norm:kspace_normalize", "x", log_scaling=True),
    "filter/gaussian": _op("transform:gaussian_filter", "real", sigmas=[0.0, 0.0, 1.5, 1.5]),
    "resample/area": _op("resample:area", "real", 1.25, size=(128, 128)),
    "window/2d": _window,
    "chain/3": _chain,
    "twin/5": _twin,
    "volume/spin_history": _volume("spin_history"),
    "volume/through_plane_pve": _volume("through_plane_pve"),
    **{f"degrade/{a}": _degrade(a) for a in DEGRADE},
}

#: The same operation written with torch, where that is one expression.
TORCH: dict[str, Callable] = {
    "coils/unit_rss": lambda s: lambda: s.x / (s.x.abs().square().sum(1, keepdim=True) + 1e-8).sqrt(),
    "coils/rss": lambda s: lambda: s.x.abs().square().sum(1, keepdim=True).sqrt(),
    "coils/magnitude": lambda s: lambda: s.x.abs(),
    "shift/fourier": lambda s: lambda: torch.fft.ifft2(torch.fft.fft2(s.x) * s.x[0, 0]),
    "norm/zscore": lambda s: lambda: (s.real - s.real.mean()) / s.real.std(),
    "degrade/gibbs": lambda s: lambda: torch.fft.ifft2(torch.fft.fft2(s.x) * s.real[0, 0]),
    "mask/variable_density": lambda s: lambda: torch.rand((s.b, s.n * s.n), device=s.device).argsort(-1),
}  # fmt: skip
