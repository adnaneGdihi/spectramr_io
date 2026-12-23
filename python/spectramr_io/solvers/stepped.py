"""Solves that call a denoiser of the caller's between two iterations (plug-and-play, RED), one
class per backend; ``api.steps`` checks the call and picks the class through ``dispatch.op``."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from spectramr_io import _native
from spectramr_io.solvers.call import Call
from spectramr_io.solvers.result import SolveResult

#: The op's row in ``coverage.TENSOR_OPS``.
STEPS = "solvers:steps"


class Steps:
    """A solve that waits for its denoiser::

        it = solvers.steps("pnp_fista", kspace, mask=mask, maps=maps)
        while it.running:
            it.step(denoise(it.point))
        image = it.result().image

    ``point`` is complex64 in the image's shape and valid until the next ``step``; it may be
    changed in place. On CUDA it is a view of the solve's own memory: nothing is copied to the
    host, and every call must be made on the stream the solve began on.

    Leave ``kspace``, ``mask``, ``maps`` and the other inputs unchanged until ``result``: the host
    copies them at the start, but CUDA reads the given tensors in every step, so a change in place
    acts there only.
    """

    _core: Any

    def __init__(self, method: str, call: Call):
        self.method = method
        self._call = call
        self._info: Callable[[Any], dict[str, Any]] | None = None

    def bind(self, info: Callable[[Any], dict[str, Any]]) -> Steps:
        """``info`` turns the record into the ``info`` of a result."""
        self._info = info
        return self

    @property
    def point(self) -> Any:
        """The image to denoise."""
        raise NotImplementedError

    @property
    def running(self) -> bool:
        """Whether another ``step`` is due. On CUDA it is false after ``max_iter`` only, unless
        ``early_exit=True`` asks for a wait at every test."""
        return self._core.running

    def step(self, denoised: Any) -> bool:
        """End the iteration with ``denoised``, the denoiser's output for ``point``; returns
        ``running``."""
        import torch

        from spectramr_io import dispatch

        dispatch.require_no_grad(denoised, op=STEPS)
        point, op = self.point, f"{self.method}: the denoised image"
        if not isinstance(denoised, torch.Tensor) or denoised.dtype != torch.complex64:
            got = getattr(denoised, "dtype", type(denoised).__name__)
            raise TypeError(f"{op} must be a complex64 tensor, got {got}")
        if denoised.shape != point.shape:
            raise ValueError(f"{op} must be {tuple(point.shape)}, got {tuple(denoised.shape)}")
        dispatch.device_of(denoised, point, op=op)
        return self._step(dispatch.resolved(denoised), point)

    def stat(self, name: str) -> Any:
        """One number per item of the record, as in ``info`` of a result: ``step``, ``rho``,
        ``lipschitz``, ``lambda_absolute`` and ``data_scale`` are known from the start, the others
        after ``result``. A denoiser that is a prox needs the step."""
        names = _native.solver_stats()
        if name not in names:
            raise ValueError(f"unknown number {name!r}; the record holds {names}")
        return self._record()[names.index(name)].reshape(self._call.lead)

    def result(self) -> SolveResult:
        """The iterate so far; the solve may go on afterwards."""
        if self._info is None:
            raise RuntimeError(f"{self.method}: made without spectramr_io.solvers.steps")
        image = self._finish()
        return SolveResult({"image": image}, self._info(self._record()))


class HostSteps(Steps):
    """On the host; ``point`` is a copy."""

    def __init__(self, method: str, call: Call, params: dict[str, Any], threads: int | None):
        super().__init__(method, call)
        self._core = _native.SolverSteps(
            method,
            call.shapes,
            call.data.numpy(),
            call.root().numpy(),
            **{k: t.numpy() for k, t in call.others.items()},
            params=params,
            threads=threads,
        )
        self._point: Any = None

    def _new(self) -> Any:
        import torch

        return torch.empty(self._call.image, dtype=torch.complex64)

    @property
    def point(self) -> Any:
        if self._point is None:
            self._point = self._new()
            self._core.point_into(self._point.numpy())
        return self._point

    def _step(self, denoised: Any, _: Any) -> bool:
        more = self._core.step(denoised.contiguous().numpy())
        self._point = None
        return more

    def _record(self) -> Any:
        import torch

        items = self._call.shapes["dims"][0]
        stats = torch.empty((len(_native.solver_stats()), items), dtype=torch.float64)
        self._core.stats_into(stats.numpy())
        return stats

    def _finish(self) -> Any:
        out = self._new()
        self._core.finish_into(out.numpy())
        return out


class DeviceSteps(Steps):
    """On CUDA, over one workspace from torch's allocator that lives as long as the object."""

    def __init__(self, method: str, call: Call, params: dict[str, Any], frame: tuple[int, int]):
        import torch

        from spectramr_io import gpu

        gpu.init()
        super().__init__(method, call)
        dev, items = call.data.device, call.shapes["dims"][0]
        self._stats = torch.empty(
            (len(_native.solver_stats()), items), dtype=torch.float64, device=dev
        )
        # The core holds addresses: the tensors stay referenced here.
        self._held = {
            "adjoint" if call.adjoint else "kspace": call.data,
            "mask": call.root(),
            "stats": self._stats,
            **call.others,
        }
        ptrs = {k: t.data_ptr() for k, t in self._held.items()}
        need = _native.gpu_solver_steps_workspace(frame[0], method, call.shapes, ptrs, params)
        self._work = torch.empty(need + 255, dtype=torch.uint8, device=dev)
        base = -(-self._work.data_ptr() // 256) * 256
        self._core = _native.GpuSolverSteps(frame, method, call.shapes, ptrs, (base, need), params)

    def _frame(self) -> tuple[int, int]:
        from spectramr_io import dispatch

        return dispatch.frame(self._work.device)

    @property
    def point(self) -> Any:
        import torch

        at, n = self._core.point - self._work.data_ptr(), 8 * math.prod(self._call.image)
        return self._work[at : at + n].view(torch.complex64).view(self._call.image)

    def _step(self, denoised: Any, point: Any) -> bool:
        same = denoised.data_ptr() == point.data_ptr() and denoised.is_contiguous()
        if not same:
            ours = denoised.untyped_storage().data_ptr() == self._work.untyped_storage().data_ptr()
            # A view of the point itself, such as its transpose, overlaps what it is copied to.
            point.copy_(denoised.clone() if ours else denoised)
        return self._core.step(self._frame())

    def _record(self) -> Any:
        return self._stats.clone()

    def _finish(self) -> Any:
        import torch

        out = torch.empty(self._call.image, dtype=torch.complex64, device=self._work.device)
        self._core.finish(self._frame(), out.data_ptr())
        return out


def steps_cpu(
    _: Any, *, method: str, call: Call, params: dict[str, Any], threads: int | None = None
) -> Steps:
    """``solvers:steps`` on the host."""
    return HostSteps(method, call, params, threads)


def steps_cuda(
    _: Any,
    *,
    method: str,
    call: Call,
    params: dict[str, Any],
    frame: tuple[int, int],
    threads: int | None = None,
) -> Steps:
    """``solvers:steps`` on the device."""
    return DeviceSteps(method, call, params, frame)
