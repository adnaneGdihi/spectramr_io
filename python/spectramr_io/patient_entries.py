"""The entries of the ``patient_twin:*`` ops of ``coverage.TENSOR_OPS``: sampling a drawn patient
onto a grid (``patient/render.rs`` and ``patient.cu``) and the growth steps (``growth.cu``)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import Any

from spectramr_io import _native
from spectramr_io.growth_step import Step, advance_torch

__all__ = ["grow_cpu", "grow_cuda", "render_cpu", "render_cuda"]


def render_cpu(maps: Any, labels: Any, *, built: Sequence[dict]) -> None:
    """Writes ``maps`` ``(P, 6, h, w)`` and ``labels`` ``(P, h, w)`` of the ``P`` scenes ``built``,
    as large as each other; each has a grid and a material table of its own."""
    for one, m, marks in zip(built, maps, labels, strict=True):
        _native.patient_render_cpu(
            one["rows"], one["warp"].tolist(), one["table"], one["cells"], one["step"],
            one["origin"], one["z"], m.reshape(-1).numpy(), marks.reshape(-1).numpy(),
        )  # fmt: skip


def render_cuda(maps: Any, labels: Any, *, built: Sequence[dict], frame: tuple[int, int]) -> None:
    """``render_cpu`` with one launch for each run of scenes of as many rows on one grid and one material table."""
    import numpy as np
    import torch

    from spectramr_io import gpu

    gpu.init()
    at = 0
    alike = ("cells", "step", "origin")
    for _, run in groupby(
        built, key=lambda b: (len(b["rows"]), *(b[k] for k in alike), b["table"].tobytes())
    ):
        some = list(run)
        grid = [some[0][k] for k in alike]
        table = torch.from_numpy(some[0]["table"]).to(maps.device)
        rows = np.concatenate([b["rows"] for b in some])
        heads = np.concatenate([[*b["warp"], b["z"]] for b in some])
        rows, heads = (torch.from_numpy(a).to(maps.device) for a in (rows, heads))
        to = slice(at, at + len(some))
        _native.gpu_patient_render(*frame, rows, heads, table, *grid, maps[to], labels[to])
        at += len(some)


def grow_cpu(u: Any, *, faces: tuple[Any, Any, Any], step: Step) -> Any:
    return advance_torch(u, faces, step)


def grow_cuda(u: Any, *, faces: tuple[Any, Any, Any], step: Step, frame: tuple[int, int]) -> Any:
    import torch

    from spectramr_io import gpu

    s = step
    law = s.law is not None
    per_cell = law or isinstance(s.rho, torch.Tensor) or s.rho_u is not None
    given = (u, *faces, s.rho, s.rho_u, *(s.law or ()))
    if per_cell and any(isinstance(t, torch.Tensor) and t.requires_grad for t in given):
        return advance_torch(u, faces, s)  # the kernels carry no gradient
    gpu.init()
    dy, dx, dz = (None if f is None else f.contiguous() for f in faces)
    out = u.clone(memory_format=torch.contiguous_format)
    dims = (1, *u.shape) if u.ndim == 2 else tuple(u.shape)
    rho, gain, crowding, fields, tables = s.rho, s.gain, s.crowding, None, None
    if law:
        rate = rho if isinstance(rho, torch.Tensor) else torch.full_like(out, rho)
        cells = [rate, s.rho_u]
        rate, rate_u = (
            None if f is None else f.to(out.dtype).expand_as(out).contiguous() for f in cells
        )
        f, g = (t.to(out.dtype).contiguous() for t in s.law)
        tables, rho, crowding = (rate, rate_u, f, g), 0.0, 0.0
    elif per_cell:
        rate = rho if isinstance(rho, torch.Tensor) else torch.full_like(out, rho)
        cells = [rate, s.rho_u, gain if s.kill else None, crowding if s.kill else None]
        fields = tuple(
            None if f is None else f.to(out.dtype).expand_as(out).contiguous() for f in cells
        )
        rho = gain = crowding = 0.0
    _native.gpu_patient_growth(
        *frame, out, torch.empty_like(out), dy, dx, dz, dims,
        s.n, s.dt, rho, s.kill, gain, crowding, s.zsteps, fields, tables,
    )  # fmt: skip
    return out
