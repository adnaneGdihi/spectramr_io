r"""A velocity field of the user's own, from a flow simulation or a 4-D flow scan, in the layers of a patient.
SIMULATED: the patient is; the field is what the user gives.

:class:`FlowField` holds the velocity on a regular grid at even steps over one beat, and where that grid
lies in the patient. :func:`place_flow` paints its lumen as blood and gives an :class:`ImportedFlow`:

* ``at(frame)`` is a ``volume_flow.VolumeFlow`` for the volume scans, one for each phase of an ideally gated
  scan; :func:`acquire_imported` runs them all as one 4-D flow scan;
* ``slice(maps, index)`` is a ``velocity_field.VelocityField`` for ``play`` on one of the layers.
**Resampling.** Trilinear in space and linear in time, periodic over the beat. Only voxels of the lumen count, over the
sum of their weights, so the wall does not slow the blood beside it. A cell is blood where that sum is at least a half.

**Divergence.** Blood is incompressible; a measured or coarsely resampled field is not quite. Nothing is
corrected: ``record["divergence"]`` holds, for the given and the resampled field, the root mean square of
``div v`` (1/s) and that times the voxel over the root mean square speed. A field in the wrong units or with an axis
turned round shows up there.

**Inflow.** The blood of every cell is followed back through the changing field (midpoint rule, half a voxel at most to a
step) until it entered the slab, at most ``HISTORY_BEATS`` beats. It was excited in every repetition since. Blood that
did not enter through a face of the slab in that time is in the steady state.

Not modelled: turbulence within a voxel, walls that move, irregular beats.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.velocity_field import VelocityField
from spectramr_io.volume_flow import VolumeFlow, stack_identity

__all__ = [
    "FASTEST_CM_S", "HISTORY_BEATS", "FlowField", "ImportedFlow", "acquire_imported", "divergence", "place_flow",
]  # fmt: skip

#: Beats over which blood is followed back.
HISTORY_BEATS = 4
#: The fastest blood that is followed, cm/s. The jet of a severe stenosis has some 500; more is a wrong unit. Assumption.
FASTEST_CM_S = 1000.0


@dataclass(frozen=True, eq=False)
class FlowField:
    """``velocity_cm_s`` ``(T, 3, nz, ny, nx)``, along x, y and z of its own grid, at ``T`` even steps over a beat (the
    middles of ``T`` equal parts, from the R wave on). ``spacing_mm`` and ``first_mm`` are the voxel and the centre of the first
    one, ``(x, y, z)``. ``lumen`` bool ``(nz, ny, nx)``; None: where anything ever moves. A point ``p`` of the grid lies at
    ``rotation @ p + shift_mm`` in the patient."""

    velocity_cm_s: Any
    spacing_mm: Sequence[float]
    first_mm: Sequence[float]
    lumen: Any = None
    rotation: Any = None
    shift_mm: Sequence[float] = (0.0, 0.0, 0.0)
    _flat: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        import torch

        v = torch.as_tensor(self.velocity_cm_s).to(torch.float64)
        v = v[None] if v.ndim == 4 else v
        if v.ndim != 5 or v.shape[1] != 3 or min(v.shape[2:]) < 2:
            raise ValueError(
                f"FlowField: velocity_cm_s must be (T, 3, nz, ny, nx), got {tuple(v.shape)}"
            )
        if not bool(v.isfinite().all()):
            raise ValueError("FlowField: a velocity is not finite; set it to 0 outside the lumen")
        if not all(math.isfinite(d) and d > 0 for d in self.spacing_mm):
            raise ValueError(f"FlowField: spacing_mm must be positive, got {self.spacing_mm}")
        inside = (v != 0).any(1).any(0) if self.lumen is None else torch.as_tensor(self.lumen)
        if inside.dtype != torch.bool or inside.shape != v.shape[2:] or not bool(inside.any()):
            raise ValueError(f"FlowField: lumen must be bool {tuple(v.shape[2:])} and not empty")
        turn = np.eye(3) if self.rotation is None else np.asarray(self.rotation, dtype=np.float64)
        if turn.shape != (3, 3) or not np.allclose(turn @ turn.T, np.eye(3), atol=1e-6):
            raise ValueError("FlowField: rotation must be an orthogonal (3, 3)")
        if np.linalg.det(turn) < 0:
            raise ValueError("FlowField: rotation mirrors the vessel; flip the array instead")
        for name, value in (("velocity_cm_s", v), ("lumen", inside.to(v.device)), ("rotation", turn),
                            ("_flat", v.transpose(0, 1).flatten(1))):  # fmt: skip
            object.__setattr__(self, name, value)

    def to(self, device: Any) -> FlowField:
        return replace(
            self, velocity_cm_s=self.velocity_cm_s.to(device), lumen=self.lumen.to(device)
        )

    def at(self, points_mm: Any, phase: Any) -> tuple[Any, Any]:
        """The velocity ``(3, n)`` in the patient's axes at ``points_mm`` ``(3, n)`` of the patient and the shares ``phase``
        ``(n,)`` of the beat, and the weight ``(n,)`` of the lumen there."""
        import torch

        v, on = (
            self.velocity_cm_s,
            lambda a: torch.as_tensor(a, dtype=torch.float64, device=points_mm.device),
        )
        turn, count = on(self.rotation), v.shape[:1] + v.shape[2:]
        with exact_products(points_mm):
            place = turn.T @ (points_mm - on(self.shift_mm)[:, None])
        place = ((place - on(self.first_mm)[:, None]) / on(self.spacing_mm)[:, None]).flip(0)
        low = place.floor()
        part, low = place - low, low.long()
        size = torch.tensor(count[1:], device=v.device)[:, None]
        when = phase % 1.0 * count[0] - 0.5
        early = when.floor()
        late, early = when - early, early.long()
        total, weight = torch.zeros_like(points_mm), torch.zeros_like(phase)
        for corner in range(8):
            step = torch.tensor([corner >> 2, corner >> 1 & 1, corner & 1], device=v.device)[
                :, None
            ]
            at = low + step
            w = torch.where(step > 0, part, 1.0 - part).prod(0)
            w = w * ((at >= 0) & (at < size)).all(0)
            at = torch.minimum(at.clamp_min(0), size - 1)
            index = (at[0] * count[2] + at[1]) * count[3] + at[2]
            w = w * self.lumen.flatten()[index]
            weight = weight + w
            for t, share in ((early, 1.0 - late), (early + 1, late)):
                total = (
                    total + w * share * self._flat[:, t % count[0] * math.prod(count[1:]) + index]
                )
        with exact_products(total):
            return turn @ (total / weight.clamp_min(1e-12)), weight


def divergence(velocity_cm_s: Any, spacing_mm: Sequence[float], lumen: Any) -> dict[str, float]:
    """``rms_per_s`` of the divergence of ``velocity_cm_s`` ``(T, 3, nz, ny, nx)`` by central differences, over the voxels
    whose six neighbours are ``lumen`` too, and ``relative``: that times the mean voxel side over the root mean square speed there."""
    import torch

    v, inner = velocity_cm_s.double(), lumen.clone()
    div = torch.zeros_like(v[:, 0])
    for c, axis in ((0, 2), (1, 1), (2, 0)):
        ahead, behind = v[:, c].roll(-1, axis + 1), v[:, c].roll(1, axis + 1)
        div += (ahead - behind) * 10.0 / (2.0 * spacing_mm[c])
        inner &= lumen.roll(-1, axis) & lumen.roll(1, axis)
        edge = inner.movedim(axis, 0)
        edge[0] = edge[-1] = False
    if not bool(inner.any()):
        return {"rms_per_s": math.nan, "relative": math.nan}
    rms = div[:, inner].square().mean().sqrt()
    speed = 10.0 * v.square().sum(1)[:, inner].mean().sqrt()
    side = float(np.prod(spacing_mm)) ** (1 / 3)
    return {"rms_per_s": float(rms), "relative": float(rms * side / speed.clamp_min(1e-300))}


@dataclass(frozen=True, eq=False)
class ImportedFlow:
    """The blood of a :class:`FlowField` in ``cells`` ``(n,)`` of a stack of ``shape``: ``velocity_cm_s`` ``(frame, 3, n)``
    and ``since_s`` ``(frame, 2, n)``, the time since the blood at the near and at the far end of a cell came into the slab."""

    shape: tuple[int, int, int]
    cells: Any
    velocity_cm_s: Any
    since_s: Any
    heartbeat: Heartbeat
    record: dict = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return len(self.velocity_cm_s)

    def at(self, frame: int, *, inflow: bool = True, velocity_phase: bool = True) -> VolumeFlow:
        """The blood at ``frame``, for ``scan_volume``, ``play_volume`` and ``acquire_volume_phase_contrast``."""
        import torch

        # The clock is an axis that moves at 1 cm/s, so its way in mm is ten times the time in s.
        return VolumeFlow(
            self.shape, self.cells, self.velocity_cm_s[frame].float(), torch.zeros_like(self.cells),
            [[1.0]], 10.0 * self.since_s[frame], frame=0, inflow=inflow, velocity_phase=velocity_phase,
            record={**self.record, "frame": frame},
        )  # fmt: skip

    def slice(self, maps: Any, index: int, *, inflow: bool = True) -> VelocityField:
        """The velocity of layer ``index`` over the beat, for ``dataclasses.replace(maps, flow=...)``. Its inflow is
        that of the speed through the slice at the moment, as in every ``VelocityField``."""
        out = self.velocity_cm_s.new_zeros((self.frames, 3, math.prod(self.shape)))
        out[..., self.cells] = self.velocity_cm_s
        if not 0 <= index < self.shape[0] or tuple(maps.pd.shape) != self.shape[1:]:
            raise ValueError(f"slice: maps are not layer {index} of a stack {self.shape}")
        out = out.unflatten(2, self.shape)[:, :, index].float()
        return VelocityField(out, heartbeat=self.heartbeat, inflow=inflow, record=self.record)


def _since(given: FlowField, points: Any, phase: Any, faces: tuple, beat_s: float) -> Any:
    """``(n,)`` seconds since the blood at ``points`` ``(3, n)`` and ``phase`` came through a face of the slab; infinite
    where it did not within ``HISTORY_BEATS``."""
    import torch

    fastest = 10.0 * float(given.velocity_cm_s.square().sum(1).max().sqrt())
    step = min(0.5 * min(given.spacing_mm) / max(fastest, 1e-9), beat_s / 40)
    count = math.ceil(HISTORY_BEATS * beat_s / step)
    since = torch.full_like(phase, math.inf)
    live, p, phi = torch.arange(len(phase), device=phase.device), points, phase
    for i in range(count):
        half = p - 5.0 * step * given.at(p, phi)[0]
        new = p - 10.0 * step * given.at(half, phi - step / beat_s / 2)[0]
        out = (new[2] < faces[0]) | (new[2] > faces[1])
        face = torch.where(new[2] < faces[0], faces[0], faces[1])
        share = (face - p[2]) / torch.where(out, new[2] - p[2], 1.0)
        fresh = out & since[live].isinf()
        since[live[fresh]] = (i + share[fresh].clamp(0.0, 1.0)) * step
        p, phi = new, phi - step / beat_s
        if i % 16 == 15:
            kept = since[live].isinf().nonzero()[:, 0]
            if not len(kept):
                break
            live, p, phi = live[kept], p[:, kept], phi[kept]
    return since


def place_flow(
    layers: Any, given: FlowField, *, frames: int = 16, heartbeat: Heartbeat | None = None
) -> tuple[tuple[Any, ...], ImportedFlow]:
    """``layers`` (inferior first, as ``render_volume`` gives them) with the lumen of ``given`` as blood, and its flow in
    ``frames`` phases of a beat of ``heartbeat`` (default 900 ms)."""
    import torch

    from spectramr_io.vessel_flow import _positions
    from spectramr_io.vessel_volume import _cell, _checked, _heights, as_blood

    layers, heartbeat = _checked(layers), heartbeat or Heartbeat(900.0)
    if not heartbeat.regular:
        raise ValueError("place_flow: a field over one beat needs a regular beat, without beats_ms")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError(f"place_flow: frames must be a positive int, got {frames!r}")
    if (top := float(given.velocity_cm_s.square().sum(1).max().sqrt())) > FASTEST_CM_S:
        raise ValueError(
            f"place_flow: the fastest blood has {top:.4g} cm/s, above the {FASTEST_CM_S:g} cm/s that blood can reach; "
            "velocity_cm_s is in cm/s: divide a field in mm/s by 10, and set voxels that hold noise to 0"
        )
    first, z, size = layers[0], _heights(layers), _cell(layers[0])
    device, given = first.pd.device, given.to(first.pd.device)
    y, x = (v.flatten() for v in _positions(first))
    height = torch.as_tensor(z, device=device).repeat_interleave(len(x))
    every = torch.stack([x.repeat(len(z)), y.repeat(len(z)), height])
    cells = (given.at(every, torch.zeros_like(height))[1] >= 0.5).nonzero()[:, 0]
    if not len(cells):
        raise ValueError(
            "place_flow: the lumen meets no cell of the layers; set first_mm, shift_mm and rotation, "
            f"in mm of the patient (the layers reach from {z[0]:g} to {z[-1]:g} mm in z)"
        )
    at, shares = every[:, cells], (np.arange(frames) + 0.5) / frames
    rows = [given.at(at, torch.full_like(at[0], s))[0] for s in shares]
    velocity = torch.stack(rows)
    phase = torch.as_tensor(shares, device=device).repeat_interleave(len(cells))
    faces = (float(z[0]) - size[2] / 2, float(z[-1]) + size[2] / 2)
    beat = heartbeat.rr_ms * 1e-3
    since = _since(given, at.repeat(1, frames), phase, faces, beat).view(frames, -1)
    # The blood of a cell came in over the time that it takes to cross it.
    rate = (10.0 * velocity.abs() / velocity.new_tensor(size)[:, None]).sum(1)
    cross = 1.0 / rate.clamp_min(1e-9)
    near = (since - cross / 2).clamp_min(0.0)
    ends = torch.where(since.isfinite()[:, None], torch.stack([near, near + cross], 1), math.inf)

    shape = (len(layers), *first.pd.shape)
    lumen = torch.zeros(math.prod(shape), dtype=torch.bool, device=device)
    lumen[cells] = True
    lumen = lumen.view(shape)
    whole = velocity.new_zeros((frames, 3, math.prod(shape)))
    whole[..., cells] = velocity
    record = {
        "status": "given by the user", "beat_ms": heartbeat.rr_ms, "frames": frames,
        "grid": [list(given.velocity_cm_s.shape), list(given.spacing_mm)],
        "divergence": {
            "given": divergence(given.velocity_cm_s, given.spacing_mm, given.lumen),
            "resampled": divergence(whole.unflatten(2, shape), size, lumen),
        },
        "steady_share": float(since.isinf().double().mean()),
    }  # fmt: skip
    painted = as_blood(layers, lumen, {"imported_flow": record})
    record = {**record, "stack": stack_identity(painted)}
    return painted, ImportedFlow(shape, cells, velocity, ends, heartbeat, record)


def acquire_imported(
    layers: Any, scanner: Any, flow: ImportedFlow, *, noise_seed: int | None, inflow: bool = True,
    **scan: Any,
) -> Any:  # fmt: skip
    """``phase_contrast_volume.acquire_volume_phase_contrast`` of every phase of ``flow``, ideally gated, as one
    ``PhaseContrast``; ``scan`` holds its other arguments. Each phase is a scan of its own, noise included."""
    import torch

    from spectramr_io import _native
    from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast

    if "views" in scan:
        raise ValueError("acquire_imported: one beat is gated ideally; views is not served")
    parts = []
    for f in range(flow.frames):
        seed = None if noise_seed is None else _native.derive_seed(noise_seed, "flow_import", [f])
        now: dict[str, Any] = {"flow": flow.at(f, inflow=inflow), "noise_seed": seed}
        parts.append(acquire_volume_phase_contrast(layers, scanner, **now, **scan))
    joined = {
        n: torch.cat([getattr(p, n) for p in parts])
        for n in ("kspace", "velocity_cm_s", "volume_flow_ml_s", "spread_cm_s")
        if getattr(parts[0], n) is not None
    }  # fmt: skip
    levels = np.concatenate([p.noise_std for p in parts])
    record = {**parts[0].record, "noise_seed": noise_seed, "phases": "ideal_gating",
              "rr_ms": flow.heartbeat.rr_ms, "velocity_field": flow.record}  # fmt: skip
    return replace(parts[0], **joined, noise_std=levels, record=record)
