"""The parts of a slice whose signal follows a course of its own, and what a voxel of the image truly
does: the tissue of each region and its draining veins. SIMULATED data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.functional_balloon import Balloon, BalloonState, flow_gain
from spectramr_io.functional_drains import drained
from spectramr_io.functional_networks import draw_veins
from spectramr_io.functional_paradigm import Rest, hrf_shape, region_courses, region_responses
from spectramr_io.image_grid import voxel_mean

__all__ = ["Components", "activity", "response_record", "steady_contrast", "steady_signal", "voxel_truth"]


@dataclass(frozen=True)
class Components:
    """``cells`` bool ``(part, slice, h, w)``, disjoint: the tissue of the regions, then their veins.
    ``falls`` ``(volume, slice, time, part)``, the fall of R2* in 1/s, ``sizes`` ``(part,)`` that of
    sustained activity, and ``more[p]``, the terms of the series beyond those of tissue.
    With a ``Balloon``: ``state``, that of the regions, ``gains`` as ``falls``, what the flow makes of the signal by T1, and
    ``steady_gains`` ``(part,)`` that of sustained activity."""

    cells: Any
    falls: np.ndarray
    sizes: np.ndarray
    more: list[int]
    regions: int
    veins: dict | None = None
    state: BalloonState | None = None
    gains: np.ndarray | None = None
    steady_gains: np.ndarray | None = None


def activity(
    maps: Any, spec: Any, masks: Any, amplitude: np.ndarray, times: np.ndarray,
    balloon: Balloon | None = None, contrast: Contrast | None = None, refocused: bool = False,
) -> Components:  # fmt: skip
    """The parts of the regions ``masks`` ``(region, slice, h, w)`` at ``times`` ``(volume, slice,
    time)``, s. With a ``balloon`` their responses are those of the blood flow; ``contrast`` is then that of a cell at rest.
    ``refocused``: the veins are those of a spin echo."""
    import torch

    count = len(masks)
    conditions = spec.conditions(count)

    def courses(at: np.ndarray, delay_s: float = 0.0) -> np.ndarray:
        return region_courses(spec.paradigm, spec.hrf, conditions, at, spec.seed, delay_s)

    more: dict[str, Any] = {}
    if balloon is None:
        falls = amplitude * courses(times)
    else:
        state = balloon.respond(courses, amplitude, times)
        falls, more["state"] = state.falls, state
        if balloon.flow_t1 and count:
            t1 = [float(torch.stack([m.t1_ms for m in maps])[q].double().mean()) for q in masks]
            more["gains"] = flow_gain(contrast, t1, state.flow)
            more["steady_gains"] = flow_gain(contrast, t1, balloon.sustained(amplitude))
    if spec.veins is None or not count:
        return Components(masks, falls, amplitude, [0] * count, count, **more)
    record = spec.veins.at(float(maps[0].field_t), refocused)
    if spec.veins.vessels:
        at = drained(maps, masks, spec.veins.vessels, spec.veins.reach_mm)
        record |= {"vessels": list(spec.veins.vessels), "reach_mm": float(spec.veins.reach_mm)}
        record["cells"] = at.flatten(1).sum(1).tolist()
    else:
        at = draw_veins(maps, masks, spec.veins, spec.seed)
    large = amplitude * record["ratio"]
    delay_s = spec.veins.delay_s
    if balloon is None:
        late = large * courses(times, delay_s)
    else:
        late = record["ratio"] * balloon.respond(courses, amplitude, times - delay_s).falls
    # Blood in a vein has passed the tissue: flow leaves its T1 as it is.
    for name in {"gains", "steady_gains"} & set(more):
        more[name] = np.concatenate([more[name], np.ones_like(more[name])], -1)
    return Components(
        torch.cat([masks & ~at, at]),
        np.concatenate([falls, late], -1),
        np.concatenate([amplitude, large]),
        [0] * count + [2] * count,
        count,
        record,
        **more,
    )


def response_record(spec: Any, count: int) -> list[dict] | None:
    """The haemodynamic response that each region really has, None at rest."""
    if isinstance(spec.paradigm, Rest):
        return None
    return [
        {**asdict(own), **hrf_shape(own)} for own in region_responses(spec.hrf, count, spec.seed)
    ]


def steady_contrast(protocol: Any) -> Contrast:
    """The contrast of a cell at the echo, in the steady state of the excitations."""
    tr = protocol.line_tr_ms if protocol.tr_s is None else protocol.tr_s * 1e3
    family = "spin_echo" if protocol.refocused else "gradient_echo"
    return Contrast(family, tr, protocol.te_ms, protocol.flip_deg)


def steady_signal(maps: Any, protocol: Any, t2_prime_ms: Any) -> Any:
    """The signal of each cell ``(slice, h, w)`` at the echo without activation, in the steady state
    of the excitation and without the field across it."""
    import torch

    contrast = steady_contrast(protocol)
    out = []
    for m, prime in zip(maps, t2_prime_ms, strict=True):
        # Outside the body the times are 0.
        full = m.pd > 0
        t1, t2 = (torch.where(full, v, 1.0) for v in (m.t1_ms, m.t2_ms))
        s = m.pd * signal(contrast, t1, t2)
        if prime is not None and not protocol.refocused:
            s = s * torch.exp(-protocol.te_ms / prime.double())
        out.append(torch.where(full, s, 0.0))
    return torch.stack(out)


def voxel_truth(parts: Components, cell_signal: Any, te_ms: float, over: int, spec: Any) -> dict:
    """On the image grid ``(slice, ny, nx)``: ``percent_change``, the change of the voxel's signal at
    sustained activity (rest: at one standard deviation) in percent, for a fall of R2* that acts for ``te_ms``, and ``vein_fraction``, None
    without veins. ``correlation`` ``(region, region)``, None for a task."""
    import torch

    def pooled(x: Any) -> Any:
        return voxel_mean(x, over)

    risen = np.expm1(parts.sizes * te_ms * 1e-3)
    if parts.steady_gains is not None:
        risen = parts.steady_gains * (1.0 + risen) - 1.0
    gain = torch.as_tensor(risen, device=cell_signal.device)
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
