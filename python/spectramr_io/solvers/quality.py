"""The measured quality requirements of one call, and the parameters resolved from its mask."""

from __future__ import annotations

import logging
import math
from typing import Any

from spectramr_io import _native
from spectramr_io.solvers import off_grid
from spectramr_io.solvers.call import Call

_log = logging.getLogger(__name__)

#: Points kept along each line of a line mask for the checks that read the maps.
READOUT = 64


def _some(maps: Any, lines: int | None) -> Any:
    """``maps`` at about ``READOUT`` points along the lines counted on dim ``lines``, so a check
    costs little on a large batch and moves little off a CUDA device."""
    if lines is None:
        return maps[..., :1, :1].contiguous()  # no line mask: nothing reads the values
    along = -3 - lines
    step = -(-maps.shape[along] // READOUT)
    return (maps[..., ::step, :] if along == -2 else maps[..., ::step]).contiguous()


def quality(
    name: str, call: Call, params: dict[str, Any], strict: bool, reads_maps: bool
) -> dict[str, dict[str, Any]]:
    """The measured quality requirements of ``name``, each logged when it is not met; ``value`` and
    ``ok`` are None where one says nothing about the call (a g-factor without lines). The core
    refuses a mask that is not 0 and 1 here, so this runs for every method that has one."""
    out: dict[str, dict[str, Any]] = {}
    if call.trajectory is not None:
        _report(name, off_grid.measured(call), strict, out)
    mask, plane = call.mask, None if call.mask is None else call.mask.shape[-2:]
    if mask is None:
        if call.weights is None:
            # A method whose mask is optional still takes a plane of ones on the device.
            root = call.root()
            call.host_mask = root.reshape(-1, *root.shape[-2:]).cpu().numpy()
            return out
        # The core holds weights against the row as planes (1, M) of a mask of ones.
        plane = (1, call.weights.shape[-1])
        mask = call.weights.new_ones(call.weights.shape)
    mask, weights = (
        None if t is None else t.reshape(-1, *plane).cpu().numpy() for t in (mask, call.weights)
    )
    call.host_mask = mask
    maps = call.others.get("maps") if reads_maps else None
    if maps is not None:
        maps = _some(maps, _native.solver_mask_lines(mask)).cpu().numpy()
    found = _native.solver_quality(name, call.shapes, mask, weights, maps, params, strict)
    _report(name, found, strict, out)
    return out


def _report(name: str, found: Any, strict: bool, out: dict[str, dict[str, Any]]) -> None:
    """Each measured ``(what, value, side, limit, ok)`` into ``out``; one not met raises on a
    strict call and is logged otherwise."""
    for what, value, side, limit, ok in found:
        if math.isnan(value):
            out[what] = {"value": None, "limit": (side, limit), "ok": None}
            continue
        out[what] = {"value": value, "limit": (side, limit), "ok": ok}
        if ok:
            continue
        if strict:
            raise ValueError(f"{name}: {what} measures {value:.3f} and should be {side} {limit}")
        _warn(name, what, value, side, limit)


def _warn(name: str, what: str, value: float, side: str, limit: float) -> None:
    text = "%s: %s measures %.3f and should be %s %.3f: expect a poor image"
    _log.warning(text, name, what, value, side, limit)


def resolved_windows(resolved: dict[str, Any], call: Call) -> dict[str, Any]:
    """``resolved`` with a kernel window left at None filled from the mask; a list where the planes
    of the mask take different windows."""
    names = ("window_h", "window_w")
    if all(resolved.get(k, 0) is not None for k in names):
        return resolved
    found = _native.kspace_window(call.host_mask, *(resolved[k] for k in names))
    each = [sorted({w[a] for w in found}) for a in (0, 1)]
    return resolved | {k: v[0] if len(v) == 1 else v for k, v in zip(names, each, strict=True)}


def measured_by_the_solve(
    name: str, measured: dict[str, dict[str, Any]], info: dict[str, Any], strict: bool
) -> None:
    """Fill the requirements that only the solve can measure, which report themselves under their
    own name among its per-item values; warns or raises as ``quality`` does."""
    for what, entry in measured.items():
        if entry["value"] is not None or what not in info:
            continue
        side, limit = entry["limit"]
        found = [v for v in info[what].reshape(-1).tolist() if not math.isnan(v)]
        if not found:
            continue
        value = max(found) if side == "<=" else min(found)
        ok = value <= limit if side == "<=" else value >= limit
        entry.update(value=value, ok=ok)
        if ok:
            continue
        if strict:
            need = f"{what} {side} {limit}"
            raise ValueError(f"{name} needs {need}, the inputs measure {value:.4f}")
        _warn(name, what, value, side, limit)
