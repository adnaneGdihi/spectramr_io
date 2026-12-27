"""The parts of a slice whose signal follows a course of its own, and what a voxel of the image truly
does: the tissue of each region and its draining veins. SIMULATED data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.functional_networks import draw_veins
from spectramr_io.functional_paradigm import Rest, hrf_shape, region_courses, region_responses

__all__ = ["Components", "activity", "response_record", "steady_signal", "voxel_truth"]


@dataclass(frozen=True)
class Components:
    """``cells`` bool ``(part, slice, h, w)``, disjoint: the tissue of the regions, then their veins.
    ``falls`` ``(volume, slice, time, part)``, the fall of R2* in 1/s, ``sizes`` ``(part,)`` that of
    sustained activity, and ``more[p]``, the terms of the series beyond those of tissue."""

    cells: Any
    falls: np.ndarray
    sizes: np.ndarray
    more: list[int]
    regions: int
    veins: dict | None = None


def activity(
    maps: Any, spec: Any, masks: Any, amplitude: np.ndarray, times: np.ndarray
) -> Components:
    """The parts of the regions ``masks`` ``(region, slice, h, w)`` at ``times`` ``(volume, slice,
    time)``, s."""
    import torch

    count = len(masks)
    conditions = spec.conditions(count)

    def courses(delay_s: float) -> np.ndarray:
        return region_courses(spec.paradigm, spec.hrf, conditions, times, spec.seed, delay_s)

    falls = amplitude * courses(0.0)
    if spec.veins is None or not count:
        return Components(masks, falls, amplitude, [0] * count, count)
    record = spec.veins.at(float(maps[0].field_t))
    at = draw_veins(maps, masks, spec.veins, spec.seed)
    large = amplitude * record["ratio"]
    return Components(
        torch.cat([masks & ~at, at]),
        np.concatenate([falls, large * courses(spec.veins.delay_s)], -1),
        np.concatenate([amplitude, large]),
        [0] * count + [2] * count,
        count,
        record,
    )


def response_record(spec: Any, count: int) -> list[dict] | None:
    """The haemodynamic response that each region really has, None at rest."""
    if isinstance(spec.paradigm, Rest):
        return None
    return [
        {**asdict(own), **hrf_shape(own)} for own in region_responses(spec.hrf, count, spec.seed)
    ]


def steady_signal(maps: Any, protocol: Any, t2_prime_ms: Any) -> Any:
    """The signal of each cell ``(slice, h, w)`` at the echo without activation, in the steady state
    of the excitation and without the field across it."""
    import torch

    tr = protocol.tr_s * 1e3 if protocol.family == "echo_planar" else protocol.line_tr_ms
    contrast = Contrast("gradient_echo", tr, protocol.te_ms, protocol.flip_deg)
    out = []
    for m, prime in zip(maps, t2_prime_ms, strict=True):
        # Outside the body the times are 0.
        full = m.pd > 0
        t1, t2 = (torch.where(full, v, 1.0) for v in (m.t1_ms, m.t2_ms))
        s = m.pd * signal(contrast, t1, t2)
        if prime is not None:
            s = s * torch.exp(-protocol.te_ms / prime.double())
        out.append(torch.where(full, s, 0.0))
    return torch.stack(out)


def voxel_truth(parts: Components, cell_signal: Any, te_ms: float, over: int, spec: Any) -> dict:
    """On the image grid ``(slice, ny, nx)``: ``percent_change``, the change of the voxel's signal at
    sustained activity (rest: at one standard deviation) in percent, and ``vein_fraction``, None
    without veins. ``correlation`` ``(region, region)``, None for a task."""
    import torch

    def pooled(x: Any) -> Any:
        return torch.nn.functional.avg_pool2d(x[:, None], over)[:, 0]

    gain = torch.as_tensor(np.expm1(parts.sizes * te_ms * 1e-3), device=cell_signal.device)
    risen = torch.einsum("p,pshw->shw", gain, parts.cells.double())
    still = pooled(cell_signal)
    change = pooled(cell_signal * risen) / still.clamp_min(torch.finfo(still.dtype).tiny)
    veins = parts.cells[parts.regions :]
    rest = isinstance(spec.paradigm, Rest)
    matrix = spec.paradigm.correlations(spec.conditions(parts.regions)) if rest else None
    return {
        "percent_change": (100.0 * change).float(),
        "vein_fraction": pooled(veins.any(0).float()) if len(veins) else None,
        "correlation": None if matrix is None else torch.as_tensor(matrix).to(still),
    }
