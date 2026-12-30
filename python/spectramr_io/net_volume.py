"""Nets of vessels in the layers of a patient: their cells painted as blood, and their flow through the
slab. SIMULATED. ``vessel_net`` owns the lumen and the flow, ``flow_trace`` the way of the blood."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.flow_trace import comes_back, way
from spectramr_io.turbulence import Wake
from spectramr_io.vessel_flow import (
    _BLOOD_MAPS,
    Vessel,
    _name,
    _positions,
    _regions,
    top_speed,
)
from spectramr_io.vessel_net import Grid, NetFlow, VesselNet, check, lumen, solve
from spectramr_io.vessel_path import Tube
from spectramr_io.vessel_volume import _cell, _checked, _heights, as_blood

__all__ = ["erase", "net_cells", "net_tube", "paint_nets", "stack_grid"]

#: Share of the blood entering a slab that may have been in it before, unseen by its history.
_BACK = 0.01


def stack_grid(layers: Sequence[Any]) -> Grid:
    """The cells of ``layers``."""
    y, x = _positions(layers[0])
    first = (float(x[0, 0]), float(y[0, 0]), float(_heights(layers)[0]))
    return Grid((len(layers), *layers[0].pd.shape), first, _cell(layers[0]))


def net_cells(net: VesselNet, layers: Sequence[Any]) -> Any:
    """The flat indices of the cells of ``layers`` in the lumen of ``net``."""
    grid = stack_grid(layers)
    index = grid.flat(lumen(net, grid, layers[0].pd.device).at)
    return index[index >= 0]


def erase(layers: Any, cells: Any) -> tuple[Any, ...]:
    """``layers`` whose ``cells`` (bool ``(layer, h, w)``) have the maps of the nearest cell of the layer that is
    neither one of them nor blood."""
    import torch

    layers, out = _checked(layers), []
    y, x = (v.flatten() for v in _positions(layers[0]))
    code = layers[0].label_names.index("blood")
    for m, gone in zip(layers, cells, strict=True):
        index = gone.flatten().nonzero()[:, 0]
        if not len(index):
            out.append(m)
            continue
        reach = max(_cell(m)) + float(
            (y[index].amax() - y[index].amin()) + (x[index].amax() - x[index].amin())
        )
        near = (y >= y[index].amin() - reach) & (y <= y[index].amax() + reach)
        near &= (x >= x[index].amin() - reach) & (x <= x[index].amax() + reach)
        free = ~gone.flatten() & (m.labels.flatten() != code)
        other = (near & free).nonzero()[:, 0]
        if not len(other):  # a few cells in the middle of a wide vessel
            other = free.nonzero()[:, 0]
        at = lambda i: torch.stack([y[i], x[i]], 1)  # noqa: E731
        source = other[torch.cdist(at(index), at(other)).argmin(1)]
        new = {}
        for name in (*_BLOOD_MAPS, "labels", "lesion"):
            flat = getattr(m, name).flatten().clone()
            flat[index] = flat[source]
            new[name] = flat.view_as(m.pd)
        out.append(replace(m, **new))
    return tuple(out)


def paint_nets(
    layers: Any, nets: Mapping[str, VesselNet], *, replaces: Sequence[str] = ()
) -> tuple[Any, ...]:
    """``layers`` with the lumen of each of ``nets`` as blood. ``replaces`` names vessels that the anatomy
    draws and a net stands for: their other cells become the tissue beside them."""
    import torch

    layers = _checked(layers)
    first, code = layers[0], layers[0].label_names.index("blood")
    record = first.record
    drawn = {**record.get("vessel_paths", {}), **record.get("vessel_nets", {})}
    if again := sorted(set(drawn) & set(nets)):
        raise ValueError(f"paint_nets: {again} are in the layers already")
    y, x = _positions(first)
    old = torch.zeros((len(layers), *first.pd.shape), dtype=torch.bool, device=first.pd.device)
    for i, m in enumerate(layers):
        for region in _regions(m.labels == code) if replaces else ():
            if _name(m, region, y, x) in replaces:
                old[i] |= region
    layers = list(erase(layers, old))
    taken = torch.stack([m.labels == code for m in layers])
    mask = torch.zeros_like(taken)
    for name, net in nets.items():
        check(net, stack_grid(layers), name)
        cells = net_cells(net, layers)
        if not len(cells):
            raise ValueError(f"paint_nets: {name!r} does not meet the layers")
        if bool(taken.view(-1)[cells].any()):
            others = {**record.get("vessel_nets", {}), **nets}
            met = [n for n, o in others.items() if n != name and bool(torch.isin(net_cells(o, layers), cells).any())]
            raise ValueError(f"paint_nets: {name!r} runs into {' and '.join(map(repr, met)) or 'another vessel'}")
        taken.view(-1)[cells] = mask.view(-1)[cells] = True
    more = {
        "vessel_nets": {**record.get("vessel_nets", {}), **nets},
        "vessel_nets_status": "assumption",
    }
    return as_blood(layers, mask, more)


def _at_entry(flow: NetFlow, slab: Any) -> Any:
    """The mean of ``flow.stored`` over the blood that enters the cells ``slab``; 0 where none does. The waveform
    then holds where the blood enters the slab, and not at the start of the net, far before it."""
    total = held = 0.0
    for side, sign in ((0, 1.0), (1, -1.0)):
        on = flow.next[2, side]
        border = slab & (on >= 0) & ~slab[on]
        enters = (sign * flow.speed[2, side] * border).clamp_min(0.0)
        total, held = total + enters.sum(), held + (enters * flow.stored).sum()
    return held / total.clamp_min(1e-300)


def behind_throat(
    net: VesselNet, jet: Any, carries: Mapping[str, float], cells: Any, here: Any
) -> tuple[Any, Any]:
    """``(cells, mm)``: those of the cells ``here`` that the blood reaches from the throat of ``jet``, and of its own
    vessel all, with the way along the axes from the throat; negative before it. ``carries`` tells which way the
    blood of each part runs."""
    import torch

    joins, names = net.joins(), list(net.parts)
    first = net.parts[jet.vessel]
    centre = first.dense(0.1)[0][-1] / 2 if jet.centre_mm is None else jet.centre_mm
    # Where on each part the blood of the throat arrives, and the least way to it.
    met: dict[str, tuple[float, float]] = {jet.vessel: (centre, 0.0)}
    todo = [jet.vessel]
    while todo:
        name = todo.pop()
        place, gone = met[name]
        for a, at_a, b, at_b in joins:
            if a != name or (at_a - place) * carries[a] < 0 or b == jet.vessel:
                continue
            way = gone + abs(at_a - place)
            if b not in met or way < met[b][1]:
                met[b] = at_b, way
                todo.append(b)
    rows = []
    for name, (place, gone) in met.items():
        own = here[cells.part[here] == names.index(name)]
        way = math.copysign(1.0, carries[name]) * (cells.along_mm[own] - place)
        if name != jet.vessel:  # not against the blood of a part it only joins
            own, way = own[way >= 0], way[way >= 0] + gone
        rows.append((own, way))
    return tuple(torch.cat(v) for v in zip(*rows, strict=True))


def part_speeds(net: VesselNet, carries: Mapping[str, float], top_cm_s: float) -> dict[str, float]:
    """The systolic speed in cm/s on the axis of every part, away from forks and stenoses, when that of the reference
    part is ``top_cm_s``: what a part ``carries`` over its share of the area."""
    first = net.parts[net.reference].radius_mm
    return {
        n: abs(carries[n]) * top_cm_s * (first / p.radius_mm) ** 2 for n, p in net.parts.items()
    }


def net_tube(
    net: VesselNet,
    layers: Sequence[Any],
    name: str,
    *,
    profile: str,
    onward: bool,
    walls: bool = False,
    vessel: Vessel | None = None,
    frames: int = 1,
) -> tuple[Tube, dict]:
    """The moving cells of ``net`` in ``layers``, per unit of speed on the axis of its reference part, and what
    each part carries. ``walls`` adds what the blood does that a widening lumen takes up; ``vessel`` and ``frames``
    give the waveform of the net, from which its branches take theirs (``VesselNet.waves``)."""
    import torch

    from spectramr_io.pulse_wave import delayed, ways_mm
    from spectramr_io.vessel_waves import one_wave, part_peaks, rows, wave_of_groups
    from spectramr_io.wall_reservoir import held

    if walls and (net.pulse or net.flaps or net.reservoir):
        raise ValueError(
            f"vessel_flow: {name!r} has a pulse wave, a flap or a reservoir, which walls that move as one do not know; leave out walls"
        )
    grid = stack_grid(layers)
    flow = solve(net, grid, layers[0].pd.device, profile=profile, name=name, walls=walls)
    z = flow.cells.at[:, 2]
    slab = (z >= 0) & (z < grid.shape[0])
    if walls:
        flow = replace(flow, stored=flow.stored - _at_entry(flow, slab))
    if (back := comes_back(flow, slab)) > _BACK:
        raise ValueError(
            f"vessel_flow: {back:.0%} of the blood of {name!r} that enters the slab had left it before; "
            "take a slab that holds the bend, or cut the net where it leaves"
        )
    index = grid.flat(flow.cells.at)
    here = (index >= 0).nonzero()[:, 0]
    ways = [
        way(flow, here, slab, onward=o) if o in (False, onward) else None for o in (False, True)
    ]
    carries, wakes = flow.carried(), []
    said: dict = {"reference": net.reference, "carries": carries}
    if vessel is not None:
        said["systolic_cm_s"] = part_speeds(net, carries, top_speed(vessel))
    waves, by_group, by_part = None, np.zeros((0, 0)), None
    if (net.waves or net.swing) and vessel is not None:
        by_group, by_part = wave_of_groups(net, vessel, frames), flow.carried_by_wave()
        said["systolic_cm_s"] = part_peaks(net, by_part, vessel)
        # Of the whole net, so that a slice has the waveforms of the slab.
        waves, said["waves"] = rows(flow.unit, flow.by_wave.mean(2), by_group, reservoir=bool(net.reservoir))
        if net.reservoir:
            said["reservoir"] = held(net, vessel)
        waves = replace(waves, row=waves.row[here])
    elif net.pulse is not None and vessel is not None:
        by_group = wave_of_groups(net, vessel, frames)
        waves = one_wave(len(here), by_group, flow.unit.device)
    if net.pulse is not None and waves is not None:
        waves = delayed(
            waves, net, vessel, frames, flow.cells.part[here], flow.cells.along_mm[here]
        )
        said["pulse"] = {"speed_m_s": net.pulse.speed_m_s, "way_to_parts_mm": ways_mm(net)}
    for jet in net.jets:
        path = net.parts[jet.vessel]
        own, behind = behind_throat(net, jet, carries, flow.cells, here)
        axis = part_speeds(net, carries, 1.0)[jet.vessel]
        mean = axis * (1.0 if profile == "plug" else 0.5)
        about = f"{name}.{jet.vessel}", index[own], behind, 2 * path.radius_mm
        wave = None
        if by_part is not None and vessel is not None:
            s = path.places_mm[-1] / 2 if jet.centre_mm is None else jet.centre_mm
            late = 0.0 if net.pulse is None else net.pulse.share(ways_mm(net)[jet.vessel] + s)
            groups = wave_of_groups(net, vessel, frames, late)
            part = sum(p[jet.vessel] * w for p, w in zip(by_part, groups, strict=True))
            wave = part / carries[jet.vessel]
        wakes.append(Wake(*about, jet.narrowing, axis, mean, wave))
    cells = flow.cells
    gain = torch.ones_like(cells.depth_mm)
    if profile != "plug":
        # On a coarse grid the blood at a wall is faster than the parabola there.
        gain = (1.0 - (1.0 - cells.depth_mm / cells.radius_mm) ** 2).clamp_min(0.1)
    held = (gain[here], None if flow.stored is None else flow.stored[here], cells.part[here])
    tube = Tube(index[here], flow.unit[:, here].float(), *ways, tuple(wakes), *held, waves)
    return tube, said
