r"""Flowing blood in the scans of a volume: what ``volume_flow.VolumeFlow`` changes in the samples of
``scan_volume`` and ``play_volume``. SIMULATED.

A scan with flow is the scan of the object at rest plus the change of the moving cells. A cell that is
at ``r`` at the excitation and moves with ``v`` carries in sample ``n`` of readout ``j``

.. math:: e(r) \exp(-2 \pi i\, v \cdot M_{1,jn})

over the same cell at rest: ``e`` the enhancement of ``VolumeFlow.enhancement`` and ``M_1`` the first
moment of the played gradients about the excitation, or about ``VolumeFlow.placed_s`` after it, when the cell is at ``r``, along all three axes, phase and partition
encoding included. It grows along a readout, which displaces blood by its velocity times the echo
time; blood that leaves the field of view there gives no signal (``flow_edge``). A cell at rest has the factor 1, so a flow of zero changes no bit.

:func:`closed_changes` sums the moving cells over the lines (``flow_sum``), line by line with gradient
errors, concomitant fields and a patient whose pose changes every few lines; all heart phases share the object at rest. :func:`played_frames` weights the
coil maps of the sequence engine as ``velocity_field`` does for a slice, a play per factor: the
reference, and slow. Neither models acceleration, but for what ``placed_s`` takes out of a velocity encoding, or transverse
magnetisation that moves from one repetition to the next.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np

from spectramr_io import scanner_errors
from spectramr_io.eddy_order import carried_moments
from spectramr_io.flow_edge import edges, split
from spectramr_io.flow_moments import (
    _balanced,
    echo_moments,
    readout_gains,
    since_centre,
)
from spectramr_io.flow_pose import line_changes, moves_only, poses_of, still_poses
from spectramr_io.flow_sum import (
    AtRest,
    Beats,
    Lines,
    Motion,
    by_line,
    lines_of,
    summed,
)
from spectramr_io.flow_sum import phasor as _phasor
from spectramr_io.sequence_read import read_periods, read_roles
from spectramr_io.tissue_ops import tissue_mask
from spectramr_io.turbulence import spread_loss
from spectramr_io.vessel_wall import TISSUE, filled
from spectramr_io.volume_flow import VolumeFlow, instants, stack_identity

__all__ = ["check_flow", "closed_changes", "played_frames"]

#: Bytes the products of one chunk of lines may take.
_BYTES = 1 << 28


def check_flow(
    seq: Any, layers: Sequence[Any], scanner: Any, flows: Sequence[VolumeFlow], voxel_mm: float
) -> None:
    """Refuses by name what the model of the flow does not hold for."""
    import torch

    first, flow = layers[0], flows[0]
    for f in flows:
        if not isinstance(f, VolumeFlow):
            raise TypeError(f"volume: flow must be a VolumeFlow, got {type(f).__name__}")
        if f.cells is not flow.cells or f.unit is not flow.unit or f.placed_s != flow.placed_s:
            raise ValueError("volume: the flows of one scan must share their cells, velocities and placed_s")
    shape = (len(layers), *first.pd.shape)
    if tuple(flow.shape) != shape or flow.cells.device != first.pd.device:
        raise ValueError(
            f"volume: the flow is of a stack {flow.shape}, not {shape} on {first.pd.device}"
        )
    made, here = flow.record.get("stack"), stack_identity(layers)
    if made is not None and made != here:
        raise ValueError(f"volume: the flow is of the layers {made}, not of {here}")
    # A flow of csf_slab moves the fluid of the brain, every other flow blood.
    fluid = ("csf", "ventricle") if "csf" in flow.record else ("blood",)
    own = torch.stack([tissue_mask(m, *fluid) for m in layers])
    moves = own.flatten()[flow.cells]
    if flow.wall is not None:
        moves |= flow.wall.kind == TISSUE
    if not bool(moves.all()):
        names = " or ".join(fluid)
        raise ValueError(f"volume: the flow moves cells of these layers that are not {names}")
    slab, stack = seq.definitions.get("FOV", "").split(), len(layers) * float(first.slice_mm)
    if len(slab) == 3 and not math.isclose(float(slab[2]) * 1e3, stack, rel_tol=1e-3):
        raise ValueError(
            f"volume: the sequence excites a slab of {float(slab[2]) * 1e3:g} mm, but the flow enters at "
            f"the faces of a stack of {stack:g} mm"
        )
    errors = scanner.errors or scanner_errors.ScannerErrors()
    bend = errors.gradient_nonlinearity
    beyond = {
        "gradient_nonlinearity": bend is not None and not bend.linear(),
        "a slice_profile": errors.slice_profile != "uniform",
    }
    if named := [n for n, there in beyond.items() if there]:
        raise ValueError(f"volume: flowing blood with {', '.join(named)} is not modelled")
    roles = read_roles(seq)
    if any(refocusing for _, refocusing in roles):
        raise ValueError(
            "volume: flowing blood is modelled for a spoiled gradient echo, not for a spin echo or "
            "fast spin echo, whose refocusing pulses act on blood that moved on"
        )
    if not all(excitation for excitation, _ in roles):
        raise ValueError("volume: flowing blood after a preparation pulse is not modelled")
    if len(roles) > 2 and _balanced(seq, first.field_t, voxel_mm):
        raise ValueError("volume: flowing blood in a balanced sequence is not modelled")


def _times(flow: VolumeFlow, events: Sequence[Any]) -> np.ndarray:
    """When each excitation happens."""
    if flow.clock_s is None:
        return np.asarray([e.t_excitation_s for e in events])
    if len(flow.clock_s) != len(events):
        raise ValueError(
            f"volume: clock_s has {len(flow.clock_s)} times for {len(events)} excitations"
        )
    return flow.clock_s


def _by_frame(
    flow: VolumeFlow, events: Sequence[Any], flips: Any, t1_s: Any, readouts: np.ndarray
) -> tuple[np.ndarray, Any, Any, list]:
    """For a regular beat: ``(state of each readout, enhancement (state, n), axis speed (state, vessel) in m/s, frame of
    each state)``."""
    import torch

    if flow.heartbeat is None or flow.frame is not None:
        frames, state = [flow.frame], np.zeros(len(readouts), dtype=np.int64)
    elif flow.clock_s is not None:
        times = _times(flow, events)[readouts]
        frames, state = instants(times, flow.heartbeat, flow.frames, events[0].tr_s)
    else:
        found, which = instants(_times(flow, events), flow.heartbeat, flow.frames, events[0].tr_s)
        kept, state = np.unique(which[readouts], return_inverse=True)
        frames = [found[i] for i in kept]
    tr = float(events[0].tr_s)
    blood = {"tr_s": tr, "flip_rad": flips, "t1_s": t1_s}
    if not flow.inflow or len(events) < 2:
        more = [torch.ones_like(t1_s)] * len(frames)
    else:
        more = [flow.enhancement(f, **blood) for f in frames]
    if flow.wall is not None:
        more = [e * flow.wall.share(flow.vessel, f) for e, f in zip(more, frames, strict=True)]
    waves = flow.waves_cm_s * 1e-2
    speed = np.stack([waves.mean(1) if f is None else flow.axis_cm_s(f) * 1e-2 for f in frames])
    return state, torch.stack(more), torch.as_tensor(speed, device=t1_s.device), frames


def _taken(speed: Any, held: Any, sigma: Any, states: Any) -> tuple[Any, Any, Any]:
    return speed[states], held[states], None if sigma is None else sigma[states]


def _of_beats(
    flow: VolumeFlow, events: Sequence[Any], flips: Any, t1_s: Any, readouts: np.ndarray, lost: Any,
    unit: Any,
) -> tuple[Beats, Any]:  # fmt: skip
    """The lines of a scan over many real beats, and the least and the most speed ``(2, n)`` of each cell between
    moving walls. Without ``lost``, for lines read each on its own, the edge and
    these speeds are left to who reads them."""
    import torch

    on = lambda v: torch.as_tensor(v, device=t1_s.device)  # noqa: E731
    found, which = instants(
        _times(flow, events)[readouts], flow.heartbeat, flow.frames, events[0].tr_s
    )
    lines = np.argsort(which, kind="stable")
    n, tr, turns = len(t1_s), float(events[0].tr_s), 1e-2 * flow.velocity_phase
    seen = torch.ones((1, 1), device=t1_s.device).expand(len(found), n)
    if flow.inflow and len(events) > 1:
        seen = flow.histories(found, tr_s=tr, flip_rad=flips, t1_s=t1_s)

    def cells(states: Any) -> tuple[Any, Any, Any]:
        many, at = flow.many([found[i] for i in states.tolist()])
        speed, held = many.cell_cm_s(at).view(-1, n) * turns, seen[states]
        if flow.wall is not None:
            held = held * many.wall.share(many.vessel, at).view(-1, n)
        if lost is not None:
            held = torch.where(lost(unit, speed), 0.0, held)
        wide = flow.spread is not None and flow.velocity_phase
        return speed, held, many.spread_cm_s(at).view(-1, n) * 1e-2 if wide else None

    axis = np.stack([flow.axis_cm_s(state) for state in found])
    widest = flow._spread_at(axis.max(0)) * 1e-2 if flow.spread is not None else None
    reach = None
    if flow.wall is not None and lost is not None:
        ends = [
            torch.stack([v.amin(0), v.amax(0)])
            for rows in torch.arange(len(found), device=t1_s.device).split(64)
            for v in (cells(rows)[0],)
        ]
        reach = torch.stack([torch.stack(ends)[:, 0].amin(0), torch.stack(ends)[:, 1].amax(0)])
    return Beats(on(axis * turns), on(which[lines]), on(lines), cells, widest), reach


def closed_changes(
    seq: Any, a: dict, layers: Sequence[Any], fields: tuple[Any, Any, Any], scanner: Any,
    flows: Sequence[VolumeFlow], *, matrix: tuple[int, int], z_mm: Sequence[float],
    layer_mm: float, weight: float, scales: Any, t2_prime: Any, spread: Any, adc_known: bool,
    ideal_spoiling: bool, per_line: bool, base: float = 1.0,
) -> list[Any]:  # fmt: skip
    """For each of ``flows`` what it adds to the ``(coil, line, nx)`` k-space of the object at rest, which holds
    ``base`` times its cells.
    The arguments are those of ``scanner_at_rest.at_rest`` and ``scanner_lines.played_kspace``."""
    import torch

    from spectramr_io.scanner_factor import Factor
    from spectramr_io.scanner_lines import _moved, _played, cells_at, returned

    (coils, b0, b1), given_spread = fields, spread
    flow, device, first = flows[0], coils.device, layers[0]
    (ny, nx), (h, w) = matrix, first.pd.shape
    count, os = len(a["ky"]), w // nx
    out = [coils.new_zeros((count, len(coils), nx)) for _ in flows]
    own = torch.nonzero(torch.stack([m.pd for m in layers]).flatten()[flow.cells] > 0)[:, 0]
    if not len(own):
        return [o.transpose(0, 1).contiguous() for o in out]
    index = flow.cells[own]

    def on(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values), device=device)

    cells, magnetised = cells_at(
        a, layers, index, (b0, b1), matrix=matrix, z_mm=z_mm, scales=scales, t2_prime=t2_prime,
        adc_known=adc_known, ideal_spoiling=ideal_spoiling, checks=[],
    )  # fmt: skip
    errors = scanner.errors or scanner_errors.ScannerErrors()
    k, maxwell = _played(seq, a, errors, scanner, on)
    grid = (
        os,
        matrix,
        first.fov_mm,
        1,
        len(layers),
        layer_mm,
        z_mm[0] + layer_mm * (len(layers) // 2),
    )
    poses = _moved(a, scanner, errors, seq, fields, grid, magnetised, on)
    factor = Factor(k, on(a["t"]), on(a["dephasing"]), poses=poses, bend=None, maxwell=maxwell)
    every = torch.arange(nx, device=device)
    fade = None
    if spread is not None:
        spread = spread if spread.ndim == 4 else spread[:, None].expand(3, len(layers), h, w)
        width = spread.flatten(1)[:, index]
        fade = torch.sinc(width[:, None] * on(a["dephasing"]).float()[:, None]).prod(0)

    moments = echo_moments(seq, float(first.field_t), scanner.errors)[0][a["readouts"]]
    moments = carried_moments(scanner.errors, moments, a["t"], a["readouts"])
    if flow.placed_s:
        moments = moments - flow.placed_s * k[:, nx // 2].cpu().numpy()
    unit, vessel = flow.unit[:, own].double(), flow.vessel[own]
    flips = torch.deg2rad(a["flip"] * b1.flatten()[index].double())
    t1_s = cells.tissue[0] * 1e-3

    def gaining(k: Any) -> Any:
        return since_centre(k, on(a["t"]) - flow.placed_s)

    # All lines of these scans are read alike.
    of, line = edges(seq, float(first.field_t)).about(flow.placed_s), int(a["readouts"][0])
    beats = flow.frame is None and flow.heartbeat is not None and not flow.heartbeat.regular
    alike = not per_line or (poses is not None and moves_only(scanner))
    rows = lines_of(a["ky"], a["kz"], moments, device) if alike else None

    def add(
        factor: Any, cells: Any, weights: Any, unit: Any, rows: Any, readouts: Any, into: list
    ) -> None:
        """Into the ``(line, coil, nx)`` of ``into`` what the cells change in ``readouts``."""

        def seen(lines: Any, samples: Any, some: Any = slice(None), exact: bool = False) -> Any:
            """``(line, sample, n)``: the cells at rest in the samples of ``lines``, but for the phase of
            their place."""
            rows = factor.at(lines, samples, cells.take(some), exact=exact)[:, :, 0]
            return rows if fade is None else rows * fade[samples][:, some]

        states, totals, widest, reach, posed = [], [], None, None, []
        alone = factor.poses is not None or (beats and rows is None)  # each line with its own cells
        for f, total in zip(flows, into, strict=True):
            f = f.only(own)
            if beats:  # a state for every few lines
                lost = None if alone else partial(of.lost, line, cells.where)
                some, ends = _of_beats(f, a["events"], flips, t1_s, readouts, lost, unit)
                if ends is not None:
                    ends = ends if reach is None else torch.cat([ends, reach])
                    reach = torch.stack([ends[::2].amin(0), ends[1::2].amax(0)])
                if alone:
                    posed.append((some.row[torch.argsort(some.lines)], some.cells))
                    continue
                states.append(some)
                totals.append(total)
                continue
            state, more, speeds, frames = _by_frame(f, a["events"], flips, t1_s, readouts)
            wide = [None] * len(frames)
            if f.spread is not None and f.velocity_phase:
                wide = [f.spread_cm_s(frame) * 1e-2 for frame in frames]
                widest = f.widest_cm_s() * 1e-2
            each = [None] * len(frames)
            if f.wall is not None:
                each = [f.cell_cm_s(frame) * (1e-2 * f.velocity_phase) for frame in frames]
                reach = f.wall.reach_cm_s(f.vessel, f.waves_cm_s) * (1e-2 * f.velocity_phase)
            if alone:
                axis = (
                    speeds[:, vessel] * f.velocity_phase if each[0] is None else torch.stack(each)
                )
                sigma = None if wide[0] is None else torch.stack(wide)
                posed.append((on(state), partial(_taken, axis, more, sigma)))
                continue
            for i, speed in enumerate(speeds * f.velocity_phase):
                v = unit * (speed[vessel] if each[i] is None else each[i])
                held = torch.where(of.lost(line, cells.where, v), 0.0, more[i])
                # Gated scans have one state, the same for all lines.
                some = None if len(more) == 1 else on(np.flatnonzero(state == i))
                states.append(Motion(speed, held.float(), some, wide[i], each[i]))
                totals.append(total)
        if alone:
            lost = lambda where, v: of.lost(line, where, v)  # noqa: E731
            gained = gaining(k)
            line_changes(
                factor, cells, weights, k, on(moments), gained, unit, lost, posed, into, base
            )
        elif rows is None:
            place = lambda lines: _phasor(k[lines] @ cells.where)  # noqa: E731
            by_line(lambda lines: seen(lines, every) * place(lines), on(moments),
                    gaining(k), unit, vessel, weights, states, totals, base)  # fmt: skip
        else:
            beat = on(np.hstack([f.waves_cm_s * (1e-2 * f.velocity_phase) for f in flows]).T)
            gained = gaining(k[:1])[0, :, 0]
            first_line, tau = every[:1] * 0, on(a["dephasing"])
            values = [cells.b0_hz + cells.ppm_hz, 1.0 / cells.t2_s]
            values += [] if cells.t2_prime_s is None else [1.0 / cells.t2_prime_s]
            values = torch.cat([torch.stack(values), *([] if spread is None else [width.double()])])

            def valued(values: Any) -> Any:
                hz, rate, *others = values
                some = replace(
                    cells.take(every[:1] * 0), b0_hz=hz, ppm_hz=0 * hz, t2_s=1.0 / rate,
                    where=hz.new_zeros((3, len(hz))), amplitude=torch.ones_like(hz),
                    t2_prime_s=None if cells.t2_prime_s is None else 1.0 / others[0],
                )  # fmt: skip
                rows = factor.at(first_line, every, some, exact=True)[0, :, 0]
                return (
                    rows
                    if spread is None
                    else rows * torch.sinc(values[-3:, None] * tau[:, None]).prod(0)
                )

            at_rest = AtRest(lambda *of_cells: seen(first_line, *of_cells)[0], values, valued)
            _by_tile(rows, k[0, :, 0], gained, cells.where, unit, vessel, weights,
                     at_rest, states, totals, beat, widest, reach, base)  # fmt: skip

    weights = coils.flatten(1)[:, index]
    held = None if rows is None or poses is None else still_poses(factor, cells, weights, unit)
    if held is None:
        add(factor, cells, weights, unit, rows if poses is None else None, a["readouts"], out)
    else:
        for lines, at_pose in held:
            part = [o.new_zeros((len(lines), *o.shape[1:])) for o in out]
            some = replace(rows, at_y=rows.at_y[lines], at_z=rows.at_z[lines])
            add(*at_pose, some, a["readouts"][lines.cpu().numpy()], part)
            for total, more in zip(out, part, strict=True):
                total[lines] = more
    fov = first.fov_mm
    cell_m = on([fov[1] / w * 1e-3, fov[0] / h * 1e-3])
    seen_k = k if poses is None else k @ poses[0][poses[2]]  # cells turn with the patient
    amount = returned(seen_k, cell_m, layer_mm * 1e-3, weight / (os * os * math.sqrt(ny * nx)))
    turn = on(a["phase"])[:, None].expand_as(amount)
    last = torch.polar(amount.abs(), turn + math.pi * (amount < 0)).to(torch.complex64)
    out = [(o * last[:, None]).transpose(0, 1).contiguous() for o in out]
    if flow.wall is None or flow.wall.taken is None:
        return out
    more = closed_changes(
        seq, a, filled(layers, flow), fields, scanner, [f.taken() for f in flows], matrix=matrix,
        z_mm=z_mm, layer_mm=layer_mm, weight=weight, scales=scales, t2_prime=t2_prime,
        spread=given_spread, adc_known=adc_known, ideal_spoiling=ideal_spoiling, per_line=per_line,
        base=0.0,
    )  # fmt: skip
    return [one + two for one, two in zip(out, more, strict=True)]


def _by_tile(
    rows: Lines, kx: Any, gained: Any, where_m: Any, unit: Any, vessel: Any, weights: Any, at_rest: AtRest,
    states: list[Motion], totals: list, speeds: Any, widest: Any = None,
    reach: Any = None, base: float = 1.0,
) -> None:  # fmt: skip
    """:func:`closed_changes` where all lines are read alike: into the ``(line, coil, nx)`` of ``totals``
    the sum over the cells as each of ``states`` moves them less ``base`` times that at rest."""
    import torch

    # Rounding would leave a difference between a scan at rest and itself.
    plain = [s for s in states if isinstance(s, Motion)]
    same = [(s.speed == 0).all() & (s.held == base).all() for s in plain]
    same = iter(torch.stack(same).tolist() if same else [])
    moving = [
        (s, total) for s, total in zip(states, totals, strict=True)
        if isinstance(s, Beats) or not next(same) or s.sigma is not None or s.each is not None
    ]  # fmt: skip
    if not moving:
        return
    still = Motion(unit.new_zeros(speeds.shape[1]), weights.real.new_full((len(vessel),), base))
    every = [still, *(s for s, _ in moving)]
    sums = summed(
        rows, kx, gained, where_m, unit, vessel, weights, at_rest, every, speeds, widest, reach
    )
    rest = next(sums)
    for (state, total), moved in zip(moving, sums, strict=True):
        some = slice(None) if state.lines is None else state.lines
        total[some] = moved - rest[some]


def _factors(
    flow: VolumeFlow,
    seq: Any,
    layers: Sequence[Any],
    b1: Any,
    lines: np.ndarray,
    poses: Any = None,
    errors: Any = None,
) -> Iterator[tuple[np.ndarray, Any, np.ndarray]]:
    """``velocity_field._factors`` of a volume, with factors ``(P, L, h, w)``."""
    import torch

    from spectramr_io.velocity_field import _TAIL, sample_weights
    from spectramr_io.vessel_flow import _positions

    events = seq.timeline()
    moments = echo_moments(seq, float(layers[0].field_t), errors)[0][lines]
    gains = readout_gains(seq, float(layers[0].field_t), errors)
    gains = [gains[j] for j in lines]
    if flow.placed_s:
        found = read_periods(seq, float(layers[0].field_t), errors)[2]
        q = [np.asarray(found[j]["q"]) for j in lines]
        moments = moments - flow.placed_s * np.stack([at[len(at) // 2] for at in q])
        gains = [g - flow.placed_s * (at - at[len(at) // 2]) for g, at in zip(gains, q, strict=True)]
    if poses is not None:
        moments, gains = poses.turned(moments, gains, lines)
    t1_s = torch.stack([m.t1_ms for m in layers]).flatten()[flow.cells].double() * 1e-3
    t1_s = torch.where(t1_s > 0, t1_s, 1.0)
    flips = torch.deg2rad(events[0].flip_excitation_deg * b1.flatten()[flow.cells].double())
    state, more, speed, frames = _by_frame(flow, events, flips, t1_s, lines)
    if not flow.velocity_phase:
        moments, gains = np.zeros_like(moments), [0 * g for g in gains]
    y, x = (v.flatten()[flow.cells % v.numel()] * 1e-3 for v in _positions(layers[0]))
    z = (flow.cells // layers[0].pd.numel() - len(layers) // 2) * float(layers[0].slice_mm) * 1e-3
    of, where = edges(seq, float(layers[0].field_t)).about(flow.placed_s), torch.stack([x, y, z.to(x)])
    for i in range(len(more)):
        each = speed[i][flow.vessel] if flow.wall is None else flow.cell_cm_s(frames[i]) * 1e-2
        v = flow.unit.double() * each
        vmax = v.abs().amax(1).cpu().numpy()
        chosen, place = np.flatnonzero(state == i), (where, v * flow.velocity_phase)
        if poses is None:
            apart = split(of, lines, chosen, *place)
        else:
            apart = split(of, lines, chosen, *poses.placed(*place), poses.of[lines[chosen]])
        wide = None if flow.spread is None else flow.spread_cm_s(frames[i]) * 1e-2
        if wide is not None:
            vmax = vmax + _TAIL * float(wide.max())
        for chosen, lost in apart:
            here = torch.where(lost, 0.0, more[i])
            taken, nodes, weights = sample_weights(moments, gains, chosen, vmax)
            out = torch.ones(
                (len(nodes), math.prod(flow.shape)), dtype=torch.complex64, device=v.device
            )
            for row, node in zip(out, nodes, strict=True):
                turns = torch.as_tensor(node, device=v.device) @ v
                left = here if wide is None else here * spread_loss(wide, node)
                row[flow.cells] = torch.polar(left, -2 * math.pi * turns).to(torch.complex64)
            yield taken, out.unflatten(1, flow.shape), weights


def played_frames(
    run: Callable[..., Any], seq: Any, layers: Sequence[Any], scanner: Any,
    flows: Sequence[VolumeFlow], noise_seeds: Sequence[int | None], *, coils: Any,
    lines: Sequence[int] | None, threads: int | None,
) -> list[Any]:  # fmt: skip
    """One ``run(seq, layers, scanner, noise_seed=...)`` for each of ``flows``. ``coils`` are
    ``(coil, L, h, w)``."""
    import torch

    from spectramr_io.scanner_volume import _layered
    from spectramr_io.velocity_field import with_changes

    b1 = _layered("b1_scale", scanner.b1_scale, flows[0].shape, coils.device)
    taken = np.arange(len(seq.timeline())) if lines is None else np.asarray(lines, dtype=np.int64)
    poses = poses_of(scanner, seq, float(layers[0].field_t))
    exact = replace(scanner, digitiser=None)
    still = run(seq, layers, exact, noise_seed=None)

    def moving(maps: Sequence[Any], given: Sequence[VolumeFlow], base: float) -> tuple:
        parts = [
            list(_factors(f, seq, maps, b1, taken, poses, scanner.errors)) if len(f.cells) else []
            for f in given
        ]
        there = torch.zeros(math.prod(flows[0].shape), dtype=torch.bool, device=coils.device)
        there[given[0].cells] = True
        blood = [
            replace(m, pd=torch.where(own, m.pd, 0.0))
            for m, own in zip(maps, there.unflatten(0, flows[0].shape), strict=True)
        ]
        return blood, parts, base

    given = [moving(layers, flows, 1.0)]
    if flows[0].wall is not None:
        given.append(moving(filled(layers, flows[0]), [f.taken() for f in flows], 0.0))
    return with_changes(run, seq, given, still, exact, coils, noise_seeds, scanner, threads)
