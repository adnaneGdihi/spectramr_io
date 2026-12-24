"""``solve`` and the metadata calls; the arrays are shaped in ``call.py``."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from functools import cache
from typing import Any

from spectramr_io import _native
from spectramr_io.solvers.call import Call
from spectramr_io.solvers.quality import measured_by_the_solve, quality, resolved_windows
from spectramr_io.solvers.result import SolveResult
from spectramr_io.solvers.stepped import STEPS, Steps

#: The op's row in ``coverage.TENSOR_OPS``.
SOLVE = "solvers:solve"


@cache
def _table() -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in _native.solver_table()}


def list_solvers(*, denoiser: bool = False) -> list[str]:
    """The names ``solve`` takes, or with ``denoiser=True`` those ``steps`` takes."""
    return [name for name, row in _table().items() if row["denoiser"] == denoiser]


def solver_meta(name: str) -> dict[str, Any]:
    """The description of ``name``: domains, layout, requirements, parameters and defaults."""
    if name not in _table():
        raise ValueError(f"unknown solver {name!r}; the solvers are {list(_table())}")
    return deepcopy(_table()[name])


def check(
    name: str,
    kspace: Any = None,
    *,
    adjoint: Any = None,
    mask: Any = None,
    maps: Any = None,
    weights: Any = None,
    x_init: Any = None,
    x_ref: Any = None,
    arrays: Mapping[str, Any] | None = None,
    map_sets: bool = False,
    image_shape: tuple[int, int] | None = None,
    strict: bool = False,
    **params: Any,
) -> dict[str, Any]:
    """What ``solve`` would do with this call: ``{"parameters", "quality"}``.

    Raises as ``solve`` does on a missing requirement, a bad shape or an unknown option, but does
    not look for NaN in the data. The mask is read on the host.
    """
    meta = solver_meta(name)
    call = Call.of(
        meta,
        kspace,
        mask,
        maps,
        weights,
        x_init,
        x_ref,
        arrays,
        adjoint,
        map_sets=map_sets,
        image_shape=image_shape,
    )
    resolved = _native.solver_check(name, call.shapes, params)
    measured = quality(name, call, params, strict, meta["quality_reads_maps"])
    return {"parameters": resolved_windows(resolved, call), "quality": measured}


def solve(
    name: str,
    kspace: Any = None,
    *,
    adjoint: Any = None,
    mask: Any = None,
    maps: Any = None,
    weights: Any = None,
    x_init: Any = None,
    x_ref: Any = None,
    arrays: Mapping[str, Any] | None = None,
    map_sets: bool = False,
    image_shape: tuple[int, int] | None = None,
    strict: bool = False,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
    **params: Any,
) -> SolveResult:
    """Reconstruct ``kspace (..., C, H, W)`` with method ``name`` into an image ``(..., H, W)``.

    Samples off the grid are ``(..., C, M)`` with ``arrays={"trajectory": (..., 2, M)}`` in radians
    per voxel; ``weights`` are then ``(..., M)`` and the image size is the maps' or ``image_shape``.

    ``weights`` (non-negative, shaped as ``mask``) weigh the squared error of each sample. ``x_init``
    and ``x_ref`` are images. ``adjoint=`` gives ``A^H y`` in place of k-space, an image with the mask
    and the weights applied: ``data_residual`` is then NaN and ``objective`` lacks the constant
    ``||y||^2 / 2`` (``info["objective_constant"]``). A method that needs k-space refuses it. With ``map_sets`` the maps are ``(..., S, C, H, W)`` and the image
    ``(..., S, H, W)``. ``params`` are the method's own (``solver_meta(name)["parameters"]``).

    On CUDA the mask is copied to the host once for the checks, the inputs are scanned for NaN,
    and the solve is then enqueued on the current stream; ``threads`` is a host knob.
    """
    from spectramr_io import dispatch

    own = (arrays or {}).values()
    every = (kspace, adjoint, mask, maps, weights, x_init, x_ref, *own)
    given = [t for t in every if t is not None]
    dispatch.require_no_grad(*given, op=SOLVE)
    dispatch.device_of(*given, op=SOLVE)
    meta = _asking(name, denoiser=False)
    call = Call.of(
        meta,
        kspace,
        mask,
        maps,
        weights,
        x_init,
        x_ref,
        arrays,
        adjoint,
        map_sets=map_sets,
        image_shape=image_shape,
    )
    resolved = _native.solver_check(name, call.shapes, params)
    measured = quality(name, call, params, strict, meta["quality_reads_maps"])
    outputs, stats = dispatch.op(
        SOLVE,
        call.data,
        method=name,
        call=call,
        params=resolved,
        threads=threads,
        provenance=provenance,
    )
    info = _info(name, call, resolved, measured, stats)
    measured_by_the_solve(name, measured, info, strict)
    return SolveResult(outputs, info)


def _asking(name: str, *, denoiser: bool) -> dict[str, Any]:
    """The row of ``name``; raises when it is the other entry's."""
    meta = solver_meta(name)
    if meta["denoiser"] != denoiser:
        entry = "steps, which asks for a denoiser" if meta["denoiser"] else "solve"
        raise ValueError(f"{name} runs through spectramr_io.solvers.{entry}")
    return meta


def _info(
    name: str, call: Call, resolved: dict[str, Any], measured: dict[str, Any], stats: Any
) -> dict[str, Any]:
    from spectramr_io import dispatch

    info: dict[str, Any] = {
        "method": name,
        "backend": dispatch.device_type({"data": call.data}, SOLVE),
        "parameters": resolved_windows(resolved, call),
        "quality": measured,
        "objective_constant": "omitted" if call.adjoint else "included",
    }
    return info | {k: stats[i].reshape(call.lead) for i, k in enumerate(_native.solver_stats())}


def steps(
    name: str,
    kspace: Any = None,
    *,
    adjoint: Any = None,
    mask: Any = None,
    maps: Any = None,
    weights: Any = None,
    x_init: Any = None,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
    **params: Any,
) -> Steps:
    """Begin method ``name`` (``list_solvers(denoiser=True)``), which asks for a denoiser between two
    iterations: see :class:`Steps`. The arrays are those of :func:`solve`, on the device the
    denoiser runs on; the library ships no denoiser."""
    from spectramr_io import dispatch

    given = [t for t in (kspace, adjoint, mask, maps, weights, x_init) if t is not None]
    dispatch.require_no_grad(*given, op=STEPS)
    dispatch.device_of(*given, op=STEPS)
    meta = _asking(name, denoiser=True)
    call = Call.of(meta, kspace, mask, maps, weights, x_init, None, None, adjoint, map_sets=False)
    resolved = _native.solver_check(name, call.shapes, params)
    measured = quality(name, call, params, False, meta["quality_reads_maps"])
    begun: Steps = dispatch.op(
        STEPS,
        call.data,
        method=name,
        call=call,
        params=resolved,
        threads=threads,
        provenance=provenance,
    )
    return begun.bind(lambda stats: _info(name, call, resolved, measured, stats))
