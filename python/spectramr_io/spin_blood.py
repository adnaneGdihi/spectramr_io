"""The blood of ``maps.flow`` as spins that go through the slice. SIMULATED.

A vessel goes on beyond the slice, straight along z. Its blood lies over a window that holds the slice and the
way of the blood while it is read; what leaves it comes in at the other side as blood that has only seen
the pulses without a slice, such as an inversion. In the plane every cell holds blood of one velocity whose
neighbours have the same history, so the blood of a cell stays in the vessel and its phase tells the way.

Not in it: turns of the vessel, turbulence, blood that leaves the field of view, and a change of the
velocity between two pulses. Blood is not read after it has left the window (``FlowHistory.reach_ms``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.spin_engine import Part
from spectramr_io.spin_scene import (
    Layer,
    Scene,
    _frequency,
    _read,
    _room,
    pulses_of,
    resting_parts,
    tissue,
)
from spectramr_io.spin_travel import Conveyor

__all__ = ["blood_parts"]


def _clock(scene: Scene, heartbeat: Any) -> tuple[np.ndarray, Any]:
    """The time of every pulse on the clock of the heart, and the beat without its gate. The gate counts the excitations
    that are read; the other pulses keep their distance to the last of these, or to the first."""
    from spectramr_io.heart_rhythm import heart_state, real_times

    starts, h = np.asarray(scene.starts), heartbeat
    if h.gate_ms is None:
        return starts, h
    events = scene.seq.timeline()
    shots, tr = np.unique([e.t_excitation_s for e in events]), events[0].tr_s
    if h.regular and h.triggers_s is None:
        state = heart_state(shots, h, tr)
        real = (state.cycle + state.beat - h.start) * h.rr_ms * 1e-3
    else:
        real = real_times(shots, h, tr)
    at = np.maximum(np.searchsorted(shots, starts + 1e-6, side="right") - 1, 0)
    return real[at] + starts - shots[at], replace(h, gate_ms=None, triggers_s=None)


def _velocities(scene: Scene, maps: Any, at: Any) -> tuple[Any, Any, list[int]]:
    """``(cell indices into at, (cell, frame, 3) m/s, the frame of every period)``: a cell of a laminar vessel
    comes once for each velocity."""
    import torch

    from spectramr_io.blood_flow import BloodFlow
    from spectramr_io.patient_motion import in_systole
    from spectramr_io.velocity_field import VelocityField
    from spectramr_io.volume_flow import instants

    flow, pulses = maps.flow, len(scene.starts)
    if not isinstance(flow, (BloodFlow, VelocityField)):
        raise TypeError(f"maps.flow must be a BloodFlow or a VelocityField, got {flow!r}")
    if not (flow.inflow and flow.velocity_phase):
        raise ValueError(
            "play: a FlowHistory plays inflow and velocity phase together; leave both on"
        )
    tr = scene.seq.timeline()[0].tr_s
    if isinstance(flow, VelocityField):
        if flow.along is not None:
            raise ValueError(
                "play: a FlowHistory does not serve a VelocityField with along=; draw the vessels as discs"
            )
        moving = (flow.velocity_cm_s != 0).any(0).any(0).flatten()[at]
        cells = torch.nonzero(moving).flatten()
        if flow.heartbeat is None:
            frames, index = [flow.frame], np.zeros(pulses, int)
        else:
            frames, index = instants(*_clock(scene, flow.heartbeat), flow.frames, tr)
        each = [flow.at(f).double().flatten(1)[:, at[cells]].mT * 1e-2 for f in frames]
        return cells, torch.stack(each, 1), [int(v) for v in index]
    blood = maps.labels.flatten()[at] == maps.label_names.index("blood")
    cells = torch.nonzero(blood).flatten()
    if flow.heartbeat is None:
        means, index = [flow.velocity(flow.systole)], np.zeros(pulses, int)
    else:
        means = [flow.velocity(False), flow.velocity(True)]
        index = np.asarray(in_systole(*_clock(scene, flow.heartbeat), tr), dtype=int)
    count = scene.physics.flow.velocities if flow.profile == "laminar" else 1
    share = np.ones(1) if count == 1 else 2.0 * (np.arange(count) + 0.5) / count
    way = np.asarray(flow.direction) / math.hypot(*flow.direction)
    v = np.einsum("s,f,a->sfa", share, np.asarray(means) * 1e-2, way)
    v = torch.as_tensor(v, device=at.device).repeat(len(cells), 1, 1)
    return cells.repeat_interleave(count), v, [int(k) for k in index]


def _wide(x: Any, inside: int, families: int) -> Any:
    """A row for every column as one for each spin in the window, then for each one upstream."""
    import torch

    return torch.cat((x.repeat_interleave(inside, 0), x.repeat_interleave(families, 0)))


def _reach(scene: Scene) -> float:
    """The time in s over which blood is followed out of the slice."""
    given = scene.physics.flow.reach_ms
    if given is not None:
        return given * 1e-3
    longest, begun = 0.0, None
    last = [0.0] * len(scene.periods)
    for r in scene.readouts:
        last[r["period"]] = max(last[r["period"]], float(r["t_s"][-1]))
    before = -1
    for start, p, end in zip(scene.starts, scene.periods, last, strict=True):
        if p["excitation"] != before or begun is None:
            before, begun = p["excitation"], start
        if end:
            longest = max(longest, start + end - begun)
    return longest


def blood_parts(scene: Scene, layer: Layer, at: Any) -> Iterator[Part]:
    """The cells ``at`` of ``layer``: those at rest, then those with blood that flows."""
    import torch

    cells, v, frame = _velocities(scene, layer.maps, at)
    still = torch.ones(len(at), dtype=torch.bool, device=at.device)
    still[cells] = False
    if bool(still.any()):
        yield from resting_parts(scene, layer, at[still])
    if not len(cells):
        return
    copies = torch.bincount(cells)[cells]
    speed = v[..., 2].abs().amax(1)
    order = torch.argsort(speed, stable=True)
    cells, v, copies, speed = cells[order], v[order], copies[order], speed[order]
    where = at[cells]
    made, first, families, line = tissue(layer, where, scene)
    hz = _frequency(layer.maps, where, scene.field_t) + layer.b0.double().flatten()[where]
    b1 = layer.b1.double().flatten()[where]
    rows = torch.stack((speed, first.double(), b1, 0 * hz if line is None else hz), 1)
    rows = torch.cat((rows, families, v.flatten(1)), 1)
    kinds, column = torch.unique(rows, dim=0, return_inverse=True)  # by speed first
    count, frames = families.shape[1], v.shape[1]
    dz, extent, reach = scene.bin_mm * 1e-3, scene.bin_mm * len(scene.z_mm) * 1e-3, _reach(scene)
    lengths = extent + 2.0 * reach * kinds[:, 0]
    need = torch.ceil(lengths / dz - 1e-9).long().tolist()
    room = _room(count, made.m0.shape[1], scene.held)
    begin = 0
    while begin < len(kinds):
        # Alike windows go together: a bin of the slowest is at most half as thick as asked.
        end = begin + 1
        while (
            end < len(kinds)
            and need[end] <= 2 * need[begin]
            and (end + 1 - begin) * (need[end] + 1) <= room
        ):
            end += 1
        bins, mine = need[end - 1], kinds[begin:end]
        n, spins = len(mine), len(mine) * count * bins
        window = lengths[end - 1]
        z = ((torch.arange(bins, device=at.device) + 0.5) / bins - 0.5) * window
        families_ = torch.arange(count, device=at.device)
        of = (mine[:, 1:2].long() + families_)[..., None].expand(-1, -1, bins).flatten()
        # Upstream spins, one for each column and family, come after all that are read.
        behind = (mine[:, 1:2].long() + families_).flatten()
        thick = window / bins / (float(layer.maps.slice_mm) * 1e-3)
        weight = (mine[:, 4 : 4 + count, None] * thick).expand(-1, -1, bins).flatten().float()
        velocity = _wide(mine[:, 4 + count :].unflatten(1, (frames, 3)), count * bins, count)
        upstream = spins + torch.arange(n * count, device=at.device)
        upstream = torch.cat((upstream.repeat_interleave(bins), upstream))
        length = torch.full(
            (spins + n * count,), float(window), dtype=torch.float64, device=at.device
        )
        length[spins:] = 0.0
        chosen = torch.nonzero((column >= begin) & (column < end)).flatten()
        read = _read(
            layer, where[chosen], column=column[chosen] - begin, hz=hz[chosen],
            xyz=layer.where.double().flatten(1)[:, where[chosen]].mT * 1e-3,
        )  # fmt: skip
        read = replace(read, pd=read.pd / copies[chosen])
        b1_, hz_ = (_wide(mine[:, c], count * bins, count) for c in (2, 3))
        of = torch.cat((of, behind))
        z = torch.cat((z.expand(n, count, bins).flatten(), z.new_zeros(n * count)))
        travel = Conveyor(
            read, z, b1_, [velocity[:, f] for f in frame], middle_m=0.0, length_m=length,
            periods=scene.rest[0], readouts=scene.rest[1], upstream=upstream,
            speed=lambda i, own=v[chosen]: own[:, frame[i]],
        )  # fmt: skip
        pulses = pulses_of(scene, layer, made, of, line, hz_, b1_, z)
        yield Part(made, of, weight, count * bins, pulses, travel, scene.physics.label)
        begin = end
