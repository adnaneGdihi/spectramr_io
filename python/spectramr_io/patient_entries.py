"""The entries of the ``patient_twin:*`` ops of ``coverage.TENSOR_OPS``: sampling a drawn patient
onto a grid (``patient/render.rs`` and ``patient.cu``) and the growth steps (``growth.cu``)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import Any

from spectramr_io import _native
from spectramr_io.growth_step import Step, advance_torch

__all__ = ["grow_cpu", "grow_cuda", "render_cpu", "render_cuda"]

#: Numbers of a row of a scene, ``shape::ROW``.
_ROW = 60
#: ``render::Grid::slope`` of a scene that names none.
_LEVEL = (0.0, 0.0)


def render_cpu(maps: Any, labels: Any, *, built: Sequence[dict]) -> None:
    """Writes ``maps`` ``(P, 6, h, w)`` and ``labels`` ``(P, h, w)`` of the ``P`` scenes ``built``,
    as large as each other; each has a grid and a material table of its own."""
    for one, m, marks in zip(built, maps, labels, strict=True):
        _native.patient_render_cpu(
            one["rows"], one["warp"].tolist(), one["table"], one["cells"], one["step"],
            one["origin"], one["z"], m.reshape(-1).numpy(), marks.reshape(-1).numpy(), one.get("slope", _LEVEL),
        )  # fmt: skip


def render_cuda(maps: Any, labels: Any, *, built: Sequence[dict], frame: tuple[int, int]) -> None:
    """``render_cpu`` with one launch for each run of scenes of one material table. Scenes that share their rows upload them once."""
    import numpy as np
    import torch

    from spectramr_io import gpu

    gpu.init()
    at = 0
    for _, run in groupby(built, key=lambda b: b["table"].tobytes()):
        some = list(run)
        kept = {id(b["rows"]): b["rows"] for b in some}
        ends = np.cumsum([0, *(len(r) // _ROW for r in kept.values())])
        first = dict(zip(kept, ends[:-1].tolist(), strict=True))
        heads = np.array(
            [
                [
                    *b["warp"],
                    b["z"],
                    *b["step"],
                    *b["origin"],
                    first[id(b["rows"])],
                    len(b["rows"]) // _ROW,
                    *b.get("slope", _LEVEL),
                ]
                for b in some
            ]
        )
        rows, heads, table = (
            torch.from_numpy(a).to(maps.device)
            for a in (np.concatenate(list(kept.values())), heads, some[0]["table"])
        )
        to = slice(at, at + len(some))
        cells = some[0]["cells"]
        _native.gpu_patient_render(*frame, rows, heads, table, cells, maps[to], labels[to])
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
