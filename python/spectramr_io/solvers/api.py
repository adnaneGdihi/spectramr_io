"""``solve`` and the metadata calls; the arrays are shaped in ``call.py``."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from functools import cache
from typing import Any

from spectramr_io import _native
from spectramr_io.solvers.call import Call, quality
from spectramr_io.solvers.result import SolveResult

#: The op's row in ``coverage.TENSOR_OPS``.
SOLVE = "solvers:solve"


@cache
def _table() -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in _native.solver_table()}


def list_solvers() -> list[str]:
    """The names ``solve`` takes."""
    return list(_table())


def solver_meta(name: str) -> dict[str, Any]:
    """The description of ``name``: domains, layout, requirements, parameters and defaults."""
    if name not in _table():
        raise ValueError(f"unknown solver {name!r}; the solvers are {list_solvers()}")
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
    return {
        "parameters": resolved,
        "quality": quality(name, call, params, strict, meta["quality_reads_maps"]),
    }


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
    ``(..., S, H, W)``. ``nlinv`` sets ``info["rounding_sensitive"]`` for an item whose CG ran more
    than 10 iterations in a step: backends and float64 may then differ by a few 1e-3 of the peak.
    ``params`` are the method's own (``solver_meta(name)["parameters"]``).

    On CUDA the mask is copied to the host once for the checks, the inputs are scanned for NaN,
    and the solve is then enqueued on the current stream; ``threads`` is a host knob.
    """
    from spectramr_io import dispatch

    own = (arrays or {}).values()
    every = (kspace, adjoint, mask, maps, weights, x_init, x_ref, *own)
    given = [t for t in every if t is not None]
    dispatch.require_no_grad(*given, op=SOLVE)
    dispatch.device_of(*given, op=SOLVE)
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
    outputs, stats = dispatch.op(
        SOLVE,
        call.data,
        method=name,
        call=call,
        params=resolved,
        threads=threads,
        provenance=provenance,
    )
    info: dict[str, Any] = {
        "method": name,
        "backend": call.data.device.type,
        "parameters": resolved,
        "quality": measured,
        "objective_constant": "omitted" if call.adjoint else "included",
    }
    info |= {k: stats[i].reshape(call.lead) for i, k in enumerate(_native.solver_stats())}
    if meta["algorithm"] == "irgnm":
        # Per item and on the data's device, so it costs no wait.
        info["rounding_sensitive"] = info["inner_iterations"] > 10
    return SolveResult(outputs, info)
