r"""The vessels of a stack of layers as tubes that carry one volume flow through the slab. SIMULATED:
paths, speeds and waveforms are ASSUMPTIONS, as in ``vessel_flow``, whose table, profiles, waveforms
and ``Jet`` this module uses.

:func:`vessel_flow` follows three kinds of vessel and returns a ``volume_flow.VolumeFlow``.

* A vessel the anatomy draws **through** the layers (``THROUGH``): its region of blood in each layer is
  the cross-section. The velocity through the layer in the reference layer (``layers // 2``) is that
  of ``vessel_flow.vessel_velocity`` of that layer alone.
* A vessel that :func:`paint_vessels` wrote **along a path** (:class:`Path`), in any direction.
* A net of vessels that branch and join (``vessel_net``), painted by ``net_volume.paint_nets``.

The rest is about the first two. With ``u`` the place in the cross-section over its scale ``rho(s)`` at ``s`` along the path, blood
stays at one ``u`` and moves with ``w(t) g(u) / rho^2`` along the path and ``rho' / rho`` of that away
from the axis: the exact field without divergence that carries the same flow through every section.
A stenosis (``Jet``) has ``rho = 1 - narrowing cos^2`` about its throat; as in a slice the lumen of
the maps stays open, and blood beside the jet rests. On the grid each section holds a whole number of
cells, so its speeds are scaled to carry exactly the flow of the vessel.

Blood that is not in a tube rests and is named in ``record["at_rest"]``: the chambers of the heart,
the veins of the liver, and a vessel in the plane of a layer that has no path. Not modelled:
walls that move, the longer way round the outside of a bend, secondary flow.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.patient_motion import Heartbeat
from spectramr_io.turbulence import Turbulence, Wake, behind_stenoses
from spectramr_io.vessel_flow import (
    _BLOOD_MAPS,
    VESSELS,
    Jet,
    Vessel,
    _blood_values,
    _cell_mm,
    _name,
    _positions,
    _regions,
    _wall_share,
    speed_table,
    turning,
    waveform,
)  # fmt: skip
from spectramr_io.vessel_path import (
    Path,
    Tube,
    along,
    cells_across,
    cerebral_paths,
    near_path,
    profile_gain,
)
from spectramr_io.vessel_swirl import Swirl, with_swirl
from spectramr_io.vessel_wall import Walls, with_walls
from spectramr_io.vessel_waves import split
from spectramr_io.volume_flow import VolumeFlow, stack_identity

__all__ = ["THROUGH", "Path", "add_cerebral_paths", "as_blood", "paint_vessels", "slice_flow", "vessel_flow"]

#: Cells per diameter below which a painted vessel loses too much of its flow in a bend.
_CELLS = 2.0
#: Drawn vessels that run through the layers.
THROUGH = ("anterior_cerebral", "aorta", "sagittal_sinus", "vena_cava")


def _heights(layers: Sequence[Any]) -> np.ndarray:
    """The z of every layer in mm, in the frame of the patient."""
    dz = float(layers[0].slice_mm)
    known = layers[0].record.get("volume", {}).get("z_mm", -(len(layers) // 2) * dz)
    return known + dz * np.arange(len(layers))


def _checked(layers: Any) -> list[Any]:
    layers = list(getattr(layers, "layers", ()) or layers)
    if not layers:
        raise ValueError("vessel_flow: no layers")
    for name in ("fov_mm", "slice_mm", "oversample", "label_names"):
        if len({getattr(m, name) for m in layers}) > 1:
            raise ValueError(f"vessel_flow: the layers differ in {name}")
    if len({(m.pd.shape, m.pd.device) for m in layers}) > 1:
        raise ValueError("vessel_flow: the layers differ in shape or device")
    known = [m.record.get("volume", {}).get("z_mm") for m in layers]
    if None not in known and not np.allclose(known, _heights(layers), atol=1e-6):
        raise ValueError(
            f"vessel_flow: the layers must follow each other upwards, got z_mm {known}"
        )
    return layers


def paint_vessels(layers: Any, paths: Mapping[str, Path]) -> tuple[Any, ...]:
    """``layers`` with a tube of blood along each of ``paths``. The names are those of ``VESSELS`` or
    of the ``speeds`` given to :func:`vessel_flow`; blood runs from the first point to the last."""
    import torch

    layers = _checked(layers)
    first, code = layers[0], layers[0].label_names.index("blood")
    drawn = first.record.get("vessel_paths", {})
    if again := sorted(set(drawn) & set(paths)):
        raise ValueError(f"paint_vessels: {again} are in the layers already")
    y, x = _positions(first)
    taken = torch.stack([m.labels == code for m in layers])
    mask = torch.zeros_like(taken)
    for name, path in paths.items():
        cells = near_path(path, y, x, _heights(layers), _cell(first))[0]
        if not len(cells):
            raise ValueError(f"paint_vessels: the path of {name!r} does not meet the layers")
        if bool(taken.view(-1)[cells].any()):
            raise ValueError(f"paint_vessels: the path of {name!r} runs into another vessel")
        taken.view(-1)[cells] = mask.view(-1)[cells] = True
    record = {"vessel_paths": {**drawn, **paths}, "vessel_paths_status": "assumption"}
    return as_blood(layers, mask, record)


def as_blood(layers: Sequence[Any], mask: Any, record: Mapping[str, Any]) -> tuple[Any, ...]:
    """``layers`` whose cells ``mask`` ``(layer, h, w)`` hold blood, with ``record`` added to theirs."""
    import torch

    values, code = _blood_values(layers[0].field_t), layers[0].label_names.index("blood")
    out = []
    for m, own in zip(layers, mask, strict=True):
        new = {n: torch.where(own, values[n], getattr(m, n)) for n in _BLOOD_MAPS}
        new["labels"] = torch.where(own, code, m.labels)
        new["lesion"] = torch.where(own, 0.0, m.lesion)
        new = {n: v.to(getattr(m, n).dtype) for n, v in new.items()}
        out.append(replace(m, **new, record={**m.record, **record}))
    return tuple(out)


def add_cerebral_paths(layers: Any) -> tuple[Any, ...]:
    """``layers`` of a brain with the vessels of ``vessel_flow.add_cerebral_vessels`` as tubes: the
    middle cerebral arteries come up from below 0.2 of the half width off the midline, bend at the
    reference height and run outwards; the anterior cerebral artery rises on the midline; the
    sagittal sinus follows the back of the brain down. A vessel that meets no cell of the layers is left
    out and named in ``record["vessel_paths_left_out"]``."""
    layers = _checked(layers)
    if layers[0].record.get("anatomy") != "brain":
        raise ValueError("add_cerebral_paths needs a brain")
    paths = cerebral_paths(layers[0].record["pial_semi_axes_mm"])
    z, (y, x) = _heights(layers), _positions(layers[0])
    seen = {n: p for n, p in paths.items() if len(near_path(p, y, x, z, _cell(layers[0]))[0])}
    left_out = {"vessel_paths_left_out": sorted(set(paths) - set(seen))}
    painted = paint_vessels(layers, seen)
    return tuple(replace(m, record={**m.record, **left_out}) for m in painted)


def _cell(maps: Any) -> tuple[float, float, float]:
    """The size of a cell along x, y and z in mm."""
    dy, dx = _cell_mm(maps)
    return dx, dy, float(maps.slice_mm)


def _through(
    layers: list,
    blood: list,
    name: str,
    sign: float,
    profile: str,
    jet: Jet | None,
    z: np.ndarray,
    onward: bool,
) -> Tube:
    """The vessel ``name`` that the anatomy draws through the layers, followed from the reference
    layer up and down as far as it is there."""
    import torch

    y, x = _positions(layers[0])
    ref, dz = len(layers) // 2, float(layers[0].slice_mm)
    parts: dict[int, tuple] = {}
    for step in (1, -1):
        i = ref if step == 1 else ref - 1
        while 0 <= i < len(layers):
            own = [r for r in _regions(blood[i]) if _name(layers[i], r, y, x) == name]
            if not own:
                break
            index = torch.cat([r.flatten().nonzero()[:, 0] for r in own])
            parts[i] = (index, torch.cat([1.0 - _wall_share(r, layers[i]) for r in own]))
            i += step
    if ref not in parts:
        raise ValueError(f"vessel_flow: no {name!r} in the reference layer {ref}")
    held = sorted(parts)
    centre, tilt, widen = _axis(parts, held, z, y, x)
    # The flow of each layer, of the reference layer without a stenosis.
    plain = profile_gain(parts[ref][1], 1.0, profile).sum(dtype=torch.float64)
    gains, flows, scale = {}, [], []
    throat = z[ref] if jet is None or jet.centre_mm is None else jet.centre_mm
    for i in held:
        rho, slope = (1.0, 0.0) if jet is None else jet.scale(z[i] - throat)
        gains[i] = profile_gain(parts[i][1], rho, profile)
        flows.append(gains[i].sum(dtype=torch.float64))
        scale.append(slope / rho)
    carried = (plain / torch.stack(flows)).tolist()
    order = held if sign > 0 else held[::-1]
    before, entry = {}, 0.0
    for i in order:
        before[i] = entry
        entry += dz / carried[held.index(i)]
    ends = (0, len(layers) - 1) if sign > 0 else (len(layers) - 1, 0)
    fresh, leaves = order[0] == ends[0], order[-1] == ends[1]
    cells, unit, travel, ahead, kept, stored = [], [], [], [], [], []
    mean = float(plain) / len(parts[ref][0])
    for n, i in enumerate(held):
        index, gain = parts[i][0], gains[i]
        moving = gain > 0
        index, gain = index[moving], gain[moving]
        up = sign * gain.float() * carried[n]
        off = torch.stack([x.flatten()[index] - centre[n][0], y.flatten()[index] - centre[n][1]])
        lean = off * (widen[n] + scale[n]) + off.new_tensor(tilt[n])[:, None]
        cells.append(index + i * y.numel())
        unit.append(torch.cat([up * lean.float(), up[None]]))
        kept.append(gain)
        stored.append(torch.full_like(gain, sign * (z[ref] - z[i]) / (10.0 * mean)))
        near = before[i] / gain.double()
        far = (before[i] + dz / carried[n]) / gain.double()
        travel.append(
            torch.stack([near, far]) if fresh else torch.full((2, len(gain)), math.inf).to(near)
        )
        rest = entry / gain.double()
        ahead.append(torch.stack([rest - far, rest - near]).clamp_min(0.0))
        if not leaves:
            ahead[-1] = torch.full_like(ahead[-1], math.inf)
    wakes = ()
    if jet is not None:
        lumen = torch.cat([parts[i][0] + i * y.numel() for i in held])
        behind = torch.cat([
            torch.full_like(parts[i][1], sign * (z[i] - throat), dtype=torch.float64) for i in held
        ])  # fmt: skip
        many = len(parts[ref][0])
        across = 2 * math.sqrt(many * _cell(layers[0])[0] * _cell(layers[0])[1] / math.pi)
        wakes = (Wake(name, lumen, behind, across, jet.narrowing, 1.0, mean),)
    return Tube(
        torch.cat(cells), torch.cat(unit, 1), torch.cat(travel, 1),
        torch.cat(ahead, 1) if onward else None, wakes, torch.cat(kept), torch.cat(stored),
    )  # fmt: skip


def _axis(parts: dict, held: list[int], z: np.ndarray, y: Any, x: Any) -> tuple:
    """Per layer the centre ``(x, y)`` and the slopes of the centre and of the log of the
    radius along z, from parabolas through the layers: the cells of a region jump from layer to layer."""
    import torch

    rows = torch.stack([
        torch.stack([x.flatten()[parts[i][0]].mean(), y.flatten()[parts[i][0]].mean(),
                     torch.tensor(float(len(parts[i][0])), device=x.device, dtype=x.dtype)])
        for i in held
    ]).cpu().numpy()  # fmt: skip
    centre, radius = rows[:, :2], 0.5 * np.log(rows[:, 2])
    at = z[held] - z[held[0]]
    slopes = []
    for values in (*centre.T, radius):
        if np.ptp(values) < 1e-9 or len(held) < 2:
            slopes.append(np.zeros(len(held)))
            continue
        slopes.append(np.polyval(np.polyder(np.polyfit(at, values, min(2, len(held) - 1))), at))
    return centre.tolist(), np.stack(slopes[:2], 1).tolist(), slopes[2].tolist()


def vessel_flow(
    layers: Any,
    *,
    frames: int = 16,
    profile: str = "laminar",
    speeds: Mapping[str, Vessel] | None = None,
    jet: Jet | None = None,
    heartbeat: Heartbeat | None = None,
    inflow: bool = True,
    turbulence: Turbulence | None = None,
    walls: Walls | None = None,
    swirl: Swirl | None = None,
) -> VolumeFlow:
    """The moving blood of ``layers`` (inferior first, as ``render_volume`` gives them), ``frames``
    frames over a beat, on their device. The options are those of ``vessel_flow.vessel_velocity``.
    ``turbulence`` spreads the velocities behind every stenosis; ``record["pressure_drop_mmhg"]`` is the drop
    over each in every frame. ``walls`` makes the arteries widen with every beat (``vessel_wall``).
    ``swirl`` turns the blood of one vessel about its axis (``vessel_swirl``)."""
    import torch

    if profile not in ("laminar", "plug"):
        raise ValueError(f"vessel_flow: profile {profile!r} is not 'laminar' or 'plug'")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError(f"vessel_flow: frames must be a positive int, got {frames!r}")
    layers = _checked(layers)
    ref = layers[len(layers) // 2]
    paths, (table, ejected) = ref.record.get("vessel_paths", {}), speed_table(ref, speeds)
    nets = ref.record.get("vessel_nets", {})
    if unknown := sorted(set(speeds or {}) - set(VESSELS) - set(paths) - set(nets)):
        raise ValueError(f"vessel_flow: unknown vessels {unknown}; known: {sorted(table)}")
    if missing := sorted({*paths, *nets} - set(table)):
        raise ValueError(f"vessel_flow: give the speeds of {missing}")
    z = _heights(layers)
    blood, (y, x) = _blood(layers, paths, z), _positions(ref)
    drawn = sorted({_name(ref, r, y, x) for r in _regions(blood[len(layers) // 2])})
    tubes = {n: None for n in drawn if n in THROUGH} | dict(paths) | dict(nets)
    if not tubes:
        raise ValueError(
            f"vessel_flow: no vessel runs through these layers (found {drawn}); a brain needs "
            "add_cerebral_paths first"
        )
    if jet is not None and jet.vessel not in tubes:
        raise ValueError(f"vessel_flow: no {jet.vessel!r} here; found {sorted(tubes)}")
    if jet is not None and jet.vessel in nets:
        raise ValueError("vessel_flow: a stenosis of a net is one of its jets, VesselNet(jets=)")
    if swirl is not None and (swirl.vessel not in tubes or swirl.vessel in nets):
        raise ValueError(
            f"vessel_flow: swirl is of one vessel without branches, {sorted(set(tubes) - set(nets))}, "
            f"got {swirl.vessel!r}"
        )
    if jet is not None and jet.peak_cm_s is not None:
        raise ValueError(
            "vessel_flow: the flow through a slab sets the speed of a jet, not peak_cm_s"
        )
    found, waves, carries = [], [], {}
    turns = _turn(table, tubes, nets, frames)
    for name, path in tubes.items():
        vessel, own = table[name], jet if jet is not None and jet.vessel == name else None
        waves.append([waveform(vessel, (i + 0.5) / frames) for i in range(frames)])
        if name in nets:
            from spectramr_io.net_volume import net_tube

            tube, carries[name] = net_tube(
                path, layers, name, profile=profile, onward=turns, walls=walls is not None,
                vessel=vessel, frames=frames,
            )  # fmt: skip
            found.append(tube)
        elif path is not None:
            faces = (z[0] - _cell(ref)[2] / 2, z[-1] + _cell(ref)[2] / 2)
            if (across := cells_across(path, faces, _cell(ref))) < _CELLS:
                raise ValueError(
                    f"vessel_flow: {name!r} has {across:.1f} cells per diameter, at least {_CELLS:g} "
                    "are needed; take a finer matrix or thinner layers (several to a partition)"
                )
            found.append(along(path, y, x, z, _cell(ref), profile=profile, jet=own, onward=turns))
        elif vessel.direction[0] or vessel.direction[1] or not vessel.direction[2]:
            raise ValueError(f"vessel_flow: {name!r} must run along z, or along a path")
        else:
            sign = math.copysign(1.0, vessel.direction[2])
            found.append(_through(layers, blood, name, sign, profile, own, z, turns))
    record: dict[str, Any] = {
        "status": "assumption", "profile": profile,
        "vessels": {n: [table[n].systolic_cm_s, table[n].diastolic_cm_s, *table[n].direction] for n in tubes},
        "paths": {n: p.record() for n, p in paths.items()},
        "at_rest": sorted(set(drawn) - set(tubes)), "stack": stack_identity(layers),
    }  # fmt: skip
    record |= turning(table, tubes) | ejected
    if nets:
        record["nets"] = {n: net.record() | carries[n] for n, net in nets.items()}
    if jet is not None:
        record["jet"] = [jet.vessel, jet.narrowing, jet.centre_mm, jet.length_mm]
    flow = VolumeFlow(
        (len(layers), *ref.pd.shape), torch.cat([t.cells for t in found]),
        torch.cat([t.unit for t in found], 1),
        torch.cat([torch.full_like(t.cells, i) for i, t in enumerate(found)]), waves,
        torch.cat([t.travel_mm for t in found], 1),
        heartbeat=heartbeat, inflow=inflow, record=record, onward_mm=_onward(found),
    )  # fmt: skip
    if swirl is not None:
        number = list(tubes).index(swirl.vessel)
        flow = with_swirl(flow, layers, swirl, number, tubes[swirl.vessel], profile)
    flow = behind_stenoses(flow, found, turbulence, "vessel_flow")
    if walls is not None:
        lumen = torch.stack([m.labels == m.label_names.index("blood") for m in layers])
        flow = with_walls(flow, found, list(tubes), lumen, walls, profile == "plug")
    return split(flow, found)


def _turn(table: Mapping[str, Vessel], names: Any, nets: Mapping[str, Any], frames: int) -> bool:
    """Whether some blood may run back: in a vessel that does, and in a net whose branches or places have waveforms of their own."""
    if any(n in nets and (nets[n].waves or nets[n].pulse or nets[n].swing) for n in names):
        return True
    return any(waveform(table[n], (i + 0.5) / frames) < 0 for n in names for i in range(frames))


def _onward(tubes: Sequence[Tube]) -> Any:
    """``VolumeFlow.onward_mm`` of ``tubes``, None where they were followed one way only."""
    import torch

    rows = [t.onward_mm for t in tubes]
    return None if rows[0] is None else torch.cat(rows, 1)


def slice_flow(
    maps: Any, table: Mapping[str, Vessel], *, frames: int, profile: str, jet: Jet | None,
    heartbeat: Heartbeat | None, turbulence: Turbulence | None = None,
) -> VolumeFlow:  # fmt: skip
    """The blood of one slice in the vessels painted along a path, as a slab of one layer. A cell has
    the velocity in the middle of the slice, with the speed of ``table`` on the axis; its blood came
    into the slice along its streamline. A stenosis is at the middle of the part in the slice."""
    import torch

    (y, x), z, size = _positions(maps), _heights([maps]), _cell(maps)
    found, waves = [], []
    paths, nets = (maps.record.get(k, {}) for k in ("vessel_paths", "vessel_nets"))
    turns = _turn(table, (*paths, *nets), nets, frames)
    if jet is not None and jet.vessel in nets:
        raise ValueError(
            "vessel_velocity: a stenosis of a net is one of its jets, VesselNet(jets=)"
        )
    for name, net in nets.items():
        from spectramr_io.net_volume import net_tube

        found.append(net_tube(net, [maps], name, profile=profile, onward=turns, vessel=table[name],
                              frames=frames)[0])  # fmt: skip
        waves.append([waveform(table[name], (i + 0.5) / frames) for i in range(frames)])
    for name, path in paths.items():
        if name in VESSELS and tuple(table[name].direction) != tuple(VESSELS[name].direction):
            raise ValueError(
                f"vessel_velocity: {name!r} runs along its path; its direction is fixed"
            )
        own = jet if jet is not None and jet.vessel == name else None
        if own is not None and own.peak_cm_s is not None:
            raise ValueError(
                "vessel_velocity: the flow along a path sets the speed of a jet, not peak_cm_s"
            )
        if own is not None and own.centre_mm is None:
            s = near_path(path, y, x, z, size)[1]
            own = replace(own, centre_mm=float((s.min() + s.max()) / 2))
        found.append(
            along(path, y, x, z, size, profile=profile, jet=own, carry=False, onward=turns)
        )
        waves.append([waveform(table[name], (i + 0.5) / frames) for i in range(frames)])
    flow = VolumeFlow(
        (1, *maps.pd.shape), torch.cat([t.cells for t in found]),
        torch.cat([t.unit for t in found], 1),
        torch.cat([torch.full_like(t.cells, i) for i, t in enumerate(found)]), waves,
        torch.cat([t.travel_mm for t in found], 1), heartbeat=heartbeat, onward_mm=_onward(found),
    )  # fmt: skip
    return split(behind_stenoses(flow, found, turbulence, "vessel_velocity"), found)


def _blood(layers: list, paths: Mapping[str, Path], z: np.ndarray) -> list[Any]:
    """Per layer the blood that the anatomy itself draws, bool ``(h, w)``: none of ``paths`` or of a net."""
    import torch

    y, x = _positions(layers[0])
    blood = torch.stack([m.labels == m.label_names.index("blood") for m in layers])
    for path in paths.values():
        blood.view(-1)[near_path(path, y, x, z, _cell(layers[0]))[0]] = False
    for net in layers[0].record.get("vessel_nets", {}).values():
        from spectramr_io.net_volume import net_cells

        blood.view(-1)[net_cells(net, layers)] = False
    return list(blood)
