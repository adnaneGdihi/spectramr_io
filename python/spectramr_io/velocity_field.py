r"""A velocity per cell in a scan of one slice: velocity phase and inflow. SIMULATED.

``VelocityField`` in ``TissueMaps.flow`` gives every cell its own velocity (``vessel_flow`` draws one
for the vessels of a patient). ``scanner_twin.play`` then adds, to the object at rest, the change of
the moving cells: a cell at ``r`` in readout ``j`` carries ``exp(-2 pi i v(r) . M1_j)``, with ``M1_j``
the first moment of the played gradients (``blood_flow.echo_moments``). ``M1_j`` differs between
readouts (the phase-encode blip), so the moving cells are played with their coil maps weighted at a
few values of ``M1`` and the readouts are combined by polynomial interpolation in ``M1``, to 1e-6.

Not modelled: the motion of the vessel walls, the velocity within a readout, acceleration,
turbulence, and what earlier repetitions leave on moving transverse magnetisation. A cell keeps its
position: blood is not carried from one cell to the next.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io.blood_flow import echo_moments, inflow_ratio
from spectramr_io.patient_motion import Heartbeat, _shares

__all__ = ["VelocityField", "flowing_field", "moment_nodes"]

#: Most plays of the moving cells that one velocity state may take.
_MOST = 256
#: Bound of the interpolation error of the phase factor.
_TOL = 1e-6


@dataclass(frozen=True, eq=False)
class VelocityField:
    """``velocity_cm_s`` float32 ``(3, h, w)`` or ``(T, 3, h, w)``, cm/s along x, y and z on the
    object grid; ``T`` frames spread evenly over a beat. With ``heartbeat`` each readout takes the
    frame its excitation falls in; else ``frame``, or with ``frame=None`` the mean over the beat.
    ``inflow`` adds the time-of-flight enhancement of the through-plane speed to a gradient echo."""

    velocity_cm_s: Any
    heartbeat: Heartbeat | None = None
    frame: int | None = None
    velocity_phase: bool = True
    inflow: bool = True
    record: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        import torch

        v = self.velocity_cm_s
        if not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or v.ndim not in (3, 4):
            raise TypeError("velocity_cm_s must be float32 (3, h, w) or (T, 3, h, w)")
        if v.ndim == 3:
            object.__setattr__(self, "velocity_cm_s", v[None])
        v = self.velocity_cm_s
        if v.shape[1] != 3 or not bool(torch.isfinite(v).all()):
            raise ValueError(f"velocity_cm_s needs three finite components, got {tuple(v.shape)}")
        if self.frame is not None and not 0 <= self.frame < v.shape[0]:
            raise ValueError(f"frame must be in [0, {v.shape[0]}), got {self.frame}")
        if self.frame is not None and self.heartbeat is not None:
            raise ValueError("give frame or heartbeat, not both")

    @property
    def frames(self) -> int:
        return int(self.velocity_cm_s.shape[0])

    def at(self, frame: int | None) -> Any:
        """``(3, h, w)`` cm/s of ``frame``; None: the mean over the beat."""
        return self.velocity_cm_s.mean(0) if frame is None else self.velocity_cm_s[frame]


def _lagrange(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """``(len(x), len(nodes))`` Lagrange basis values."""
    out = np.ones((len(x), len(nodes)))
    for p, q in itertools.permutations(range(len(nodes)), 2):
        out[:, p] *= (x - nodes[q]) / (nodes[p] - nodes[q])
    return out


def moment_nodes(moments: np.ndarray, vmax_m_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(nodes (P, 3), weights (readout, P))`` with ``exp(-2 pi i v . M_j)`` equal to
    ``sum_p weights[j, p] exp(-2 pi i v . nodes[p])`` for ``|v| <= vmax_m_s`` per axis."""
    nodes, weights = [], []
    for axis in range(3):
        m = moments[:, axis]
        centre, half = (m.max() + m.min()) / 2, (m.max() - m.min()) / 2
        a = 2 * math.pi * float(vmax_m_s[axis]) * half
        if a < _TOL:
            nodes.append(np.array([centre]))
            weights.append(np.ones((len(m), 1)))
            continue
        count, bound = 1, a
        while bound > _TOL and count < _MOST:
            count += 1
            bound *= a / 2 / count
        distinct = np.unique(np.round(m, 12))
        cheb = centre + half * np.cos(math.pi * (np.arange(count) + 0.5) / count)
        chosen = distinct if len(distinct) <= count else cheb
        nodes.append(chosen)
        weights.append(_lagrange(m, chosen))
    total = math.prod(len(n) for n in nodes)
    if total > _MOST:
        raise ValueError(
            f"velocity field: the first moments spread too far for {total} > {_MOST} plays; "
            "lower the velocity, the matrix or the echo time"
        )
    grid = np.array(list(itertools.product(*nodes)))
    w = weights[0][:, :, None, None] * weights[1][:, None, :, None] * weights[2][:, None, None, :]
    return grid, w.reshape(len(moments), -1)


def _inflow(seq: Any, maps: Any, v_z: Any, moving: Any, b1: Any, pulses: list, events: list) -> Any:
    """Signal of the moving cells over that at rest, ``(h, w)`` float64; 1 where nothing moves."""
    import torch

    out = torch.ones_like(maps.pd, dtype=torch.float64)
    many = sum(p["excitation"] for p in pulses) > 1
    if not many or any(p["refocusing"] for p in pulses) or not all(p["excitation"] for p in pulses):
        return out
    from spectramr_io.blood_flow import _balanced

    weight = moving.double()
    scale = b1 if isinstance(b1, torch.Tensor) else torch.full_like(maps.pd, float(b1))
    sums = [(t.double() * weight).sum() for t in (maps.t1_ms, maps.t2_ms, scale)]
    t1, t2, flip, cells = torch.stack([*sums, weight.sum()]).tolist()
    ratio = inflow_ratio(
        v_z[moving].double().cpu().numpy() * 1e-2,
        thickness_m=float(maps.slice_mm) * 1e-3, tr_s=events[0].tr_s,
        flip_rad=math.radians(events[0].flip_excitation_deg * flip / cells),
        t1_s=t1 / cells * 1e-3, t2_s=t2 / cells * 1e-3,
        balanced=_balanced(seq, maps.field_t, float(maps.slice_mm)),
    )  # fmt: skip
    out[moving] = torch.as_tensor(ratio, device=out.device)
    return out


def flowing_field(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, noise_seed: int | None, name: str
) -> Any:
    """``play`` of ``maps`` whose ``flow`` is a :class:`VelocityField` (see the module)."""
    import torch

    from spectramr_io.scanner_twin import _convert, object_coils

    flow, keywords = maps.flow, getattr(run, "keywords", {})
    if name != "signal" or "matrix" not in keywords:
        raise ValueError("scan: a VelocityField is served by play()")
    errors = scanner.errors
    if errors is not None:
        bend = errors.gradient_nonlinearity
        if errors.motion is not None or (bend is not None and not bend.linear()):
            raise ValueError(
                "play: a VelocityField with motion or gradient nonlinearity is not modelled"
            )
    v = flow.velocity_cm_s
    if v.shape[-2:] != maps.pd.shape or v.device != maps.pd.device:
        raise ValueError(
            f"velocity_cm_s must be (T, 3, {tuple(maps.pd.shape)}) on {maps.pd.device}"
        )
    exact = replace(scanner, digitiser=None)
    total = run(seq, replace(maps, flow=None), exact, noise_seed=noise_seed)
    moving = (v != 0).any(dim=0).any(dim=0)
    if not bool(moving.any()) or not (flow.velocity_phase or flow.inflow):
        return _convert(total, scanner)
    matrix = keywords["matrix"]
    coils = object_coils(scanner, maps, (int(matrix[0]), int(matrix[1])), keywords.get("threads"))
    given = replace(exact, coil_maps=coils, coil_seed=None)
    blood = replace(maps, pd=torch.where(moving, maps.pd, torch.zeros_like(maps.pd)), flow=None)
    base = run(seq, blood, given, noise_seed=None).signal
    events = seq.timeline()
    moments, pulses = echo_moments(seq, maps.field_t)
    if not flow.velocity_phase:
        moments = np.zeros_like(moments)
    if flow.heartbeat is None:
        frames = [(flow.frame, np.arange(len(events)))]
    else:
        times = np.asarray([e.t_excitation_s for e in events])
        share = _shares(times, flow.heartbeat, events[0].tr_s)
        index = np.floor(np.asarray(share) * flow.frames).astype(int) % flow.frames
        frames = [(int(f), np.flatnonzero(index == f)) for f in np.unique(index)]
    samples = torch.as_tensor(total.samples, device=base.device)
    change = torch.zeros_like(base)
    for frame, chosen in frames:
        now = flow.at(frame)
        ratio = torch.ones_like(maps.pd, dtype=torch.float64)
        if flow.inflow:
            ratio = _inflow(seq, maps, now[2].abs(), moving, scanner.b1_scale, pulses, events)
        speed = now.double() * 1e-2
        vmax = speed.abs().amax(dim=(1, 2)).cpu().numpy()
        nodes, weights = moment_nodes(moments[chosen], vmax)
        for node, column in zip(nodes, weights.T, strict=True):
            turns = torch.tensordot(torch.as_tensor(node, device=speed.device), speed, dims=1)
            cell = torch.polar(ratio, -2 * math.pi * turns).to(coils.dtype)
            part = run(seq, blood, replace(given, coil_maps=coils * cell), noise_seed=None).signal
            factor = np.zeros(len(events))
            factor[chosen] = column
            each = torch.repeat_interleave(torch.as_tensor(factor, device=base.device), samples)
            change += each.to(base.real.dtype)[None] * part
        inside = np.zeros(len(events))
        inside[chosen] = 1.0
        each = torch.repeat_interleave(torch.as_tensor(inside, device=base.device), samples)
        change -= each.to(base.real.dtype)[None] * base
    return _convert(replace(total, signal=total.signal + change), scanner)
