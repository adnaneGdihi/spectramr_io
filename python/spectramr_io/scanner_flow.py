r"""Flowing blood in the scans of a volume: what ``volume_flow.VolumeFlow`` changes in the samples of
``scan_volume`` and ``play_volume``. SIMULATED.

A scan with flow is the scan of the object at rest plus the change of the moving cells. In readout
``j`` a cell at ``r`` with velocity ``v`` carries

.. math:: e(r) \exp(-2 \pi i\, v \cdot M_{1,j})

over the same cell at rest: ``e`` the enhancement of ``VolumeFlow.enhancement`` and ``M_1`` the first
moment of the played gradients about all three axes, phase and partition encoding included
(``blood_flow.echo_moments``). A cell at rest has the factor 1, so a flow of zero changes no bit.

:func:`closed_changes` sums the moving cells over the lines directly, a matrix product for the lines
of a Cartesian scan; all heart phases share the object at rest. :func:`played_frames` weights the
coil maps of the sequence engine as ``velocity_field`` does for a slice, a play per factor: the
reference, and slow. Neither models the velocity within a readout, acceleration, or transverse
magnetisation that moves from one repetition to the next.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io import _native, scanner_errors
from spectramr_io.blood_flow import _balanced, echo_moments
from spectramr_io.volume_flow import VolumeFlow, stack_identity

__all__ = ["check_flow", "closed_changes", "played_frames"]

#: Bytes the products of one chunk of lines may take.
_BYTES = 1 << 28


def check_flow(
    seq: Any, layers: Sequence[Any], scanner: Any, flows: Sequence[VolumeFlow], voxel_mm: float
) -> None:
    """Refuses by name what the model of the flow does not hold for."""
    first, flow = layers[0], flows[0]
    import torch

    for f in flows:
        if not isinstance(f, VolumeFlow):
            raise TypeError(f"volume: flow must be a VolumeFlow, got {type(f).__name__}")
        if f.cells is not flow.cells or f.unit is not flow.unit:
            raise ValueError("volume: the flows of one scan must share their cells and velocities")
    shape = (len(layers), *first.pd.shape)
    if tuple(flow.shape) != shape or flow.cells.device != first.pd.device:
        raise ValueError(
            f"volume: the flow is of a stack {flow.shape}, not {shape} on {first.pd.device}"
        )
    errors = scanner.errors or scanner_errors.ScannerErrors()
    made, here = flow.record.get("stack"), stack_identity(layers)
    if made is not None and made != here:
        raise ValueError(f"volume: the flow is of the layers {made}, not of {here}")
    names = [m.label_names.index("blood") if "blood" in m.label_names else -1 for m in layers]
    own = torch.stack([m.labels == code for m, code in zip(layers, names, strict=True)])
    if not bool(own.flatten()[flow.cells].all()):
        raise ValueError("volume: the flow moves cells of these layers that are not blood")
    bend = errors.gradient_nonlinearity
    beyond = {
        "motion": errors.motion is not None,
        "gradient_nonlinearity": bend is not None and not bend.linear(),
        "a slice_profile": errors.slice_profile != "uniform",
    }
    if named := [n for n, there in beyond.items() if there]:
        raise ValueError(f"volume: flowing blood with {', '.join(named)} is not modelled")
    roles = _native.sequence_pulse_roles(seq.native)
    if any(refocusing for _, refocusing in roles):
        raise ValueError(
            "volume: flowing blood is modelled for a spoiled gradient echo, not for a spin echo or "
            "fast spin echo, whose refocusing pulses act on blood that moved on"
        )
    if not all(excitation for excitation, _ in roles):
        raise ValueError("volume: flowing blood after a preparation pulse is not modelled")
    if len(roles) > 2 and _balanced(seq, first.field_t, voxel_mm):
        raise ValueError("volume: flowing blood in a balanced sequence is not modelled")


def _by_frame(
def _since_centre(k: Any, t: Any) -> Any:
    """What the first moment about the excitation gains between the middle sample, where
    ``echo_moments`` is taken, and every other: ``int G t dt`` of the played ``k`` ``(..., sample,
    axis)`` at the times ``t`` ``(sample,)``."""
    import torch

    mid = len(t) // 2
    area = torch.zeros_like(k)
    area[..., 1:, :] = ((k[..., 1:, :] + k[..., :-1, :]) / 2 * t.diff()[:, None]).cumsum(-2)
    moment = t[:, None] * k - area
    return moment - moment[..., mid : mid + 1, :]


    flow: VolumeFlow, events: Sequence[Any], flips: Any, t1_s: Any, readouts: np.ndarray
) -> tuple[np.ndarray, Any, Any]:
    """``(state of each readout, enhancement (state, n), axis speed (state, vessel) in m/s)``."""
    import torch

    from spectramr_io.velocity_field import readout_frames

    if flow.heartbeat is None or flow.frame is not None:
        frames, state = [flow.frame], np.zeros(len(readouts), dtype=np.int64)
    else:
        frames, state = np.unique(
            readout_frames(events, flow.heartbeat, flow.frames)[readouts], return_inverse=True
        )
        frames = frames.tolist()
    tr = float(events[0].tr_s)
    more = [
        flow.enhancement(f, tr_s=tr, flip_rad=flips, t1_s=t1_s)
        if flow.inflow and len(events) > 1 else torch.ones_like(t1_s)
        for f in frames
    ]  # fmt: skip
    waves = flow.waves_cm_s * 1e-2
    speed = np.stack([waves.mean(1) if f is None else waves[:, f] for f in frames])
    return state, torch.stack(more), torch.as_tensor(speed, device=t1_s.device)


def closed_changes(
    seq: Any, a: dict, layers: Sequence[Any], fields: tuple[Any, Any, Any], scanner: Any,
    flows: Sequence[VolumeFlow], *, matrix: tuple[int, int], z_mm: Sequence[float],
    layer_mm: float, weight: float, scales: Any, t2_prime: Any, spread: Any, adc_known: bool,
    ideal_spoiling: bool, per_line: bool,
) -> list[Any]:  # fmt: skip
    """For each of ``flows`` what it adds to the ``(coil, line, nx)`` k-space of the object at rest.
    The arguments are those of ``scanner_closed._kspace`` and ``scanner_lines.played_kspace``."""
    import torch

    from spectramr_io.scanner_factor import Factor
    from spectramr_io.scanner_lines import _played, cells_at, returned

    coils, b0, b1 = fields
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

    cells, _ = cells_at(
        a, layers, index, (b0, b1), matrix=matrix, z_mm=z_mm, scales=scales, t2_prime=t2_prime,
        adc_known=adc_known, ideal_spoiling=ideal_spoiling, checks=[],
    )  # fmt: skip
    errors = scanner.errors or scanner_errors.ScannerErrors()
    k, maxwell = _played(seq, a, errors, scanner, on)
    factor = Factor(k, on(a["t"]), on(a["dephasing"]), poses=None, bend=None, maxwell=maxwell)
    every = torch.arange(nx, device=device)
    fade = None
    if spread is not None:
        spread = spread if spread.ndim == 4 else spread[:, None].expand(3, len(layers), h, w)
        width = spread.flatten(1)[:, index]
        fade = torch.sinc(width[:, None] * on(a["dephasing"]).float()[:, None]).prod(0)

    def seen(lines: Any, axes: slice) -> Any:
        """``(line, sample, n)``: the cells at rest in the samples of ``lines``."""
        rows = factor.at(lines, every, cells)[:, :, 0]
        rows = rows if fade is None else rows * fade
        return rows * _phasor(k[lines][..., axes] @ cells.where[axes])

    n = len(index)
    weights = coils.flatten(1)[:, index]
    along = seen(every[:1] * 0, slice(0, 1))[0].T.contiguous() if not per_line else None  # (n, nx)
    moments = on(echo_moments(seq, float(first.field_t))[0][a["readouts"]])
    unit, vessel = flow.unit[:, own].double(), flow.vessel[own]
    flips = torch.deg2rad(a["flip"] * b1.flatten()[index].double())
    t1_s = cells.tissue[0] * 1e-3
    states = []
    for f in flows:
        of_cells = replace(
            f, cells=index, unit=f.unit[:, own], vessel=vessel, travel_mm=f.travel_mm[:, own]
        )
        states.append(_by_frame(of_cells, a["events"], flips, t1_s, a["readouts"]))
    size = 8 * n * (nx if per_line else len(coils))
    for lines in torch.arange(count, device=device).split(max(1, _BYTES // size)):
        at_rest = seen(lines, slice(0, 3)).transpose(1, 2) if per_line else None
        lean = moments[lines] @ unit
        for f, (state, more, speed), total in zip(flows, states, out, strict=True):
            now = torch.as_tensor(state, device=device)[lines]
            # Gated scans have one state: its speed is one row for all lines.
            size_of = more[now] if len(more) > 1 else more
            move = (speed[now] if len(speed) > 1 else speed)[:, vessel]
            turns = lean * move if f.velocity_phase else torch.zeros_like(lean)
            change = _phasor(turns) * size_of.float() - 1.0
            if per_line:
                rows = change[:, None] * weights
                total[lines] = torch.bmm(rows, at_rest)
            else:
                change = change * _phasor(k[lines, 0, 1:] @ cells.where[1:])
                total[lines] = ((change[:, None] * weights).flatten(0, 1) @ along).unflatten(
                    0, (len(lines), -1)
                )
    fov = first.fov_mm
    cell_m = on([fov[1] / w * 1e-3, fov[0] / h * 1e-3])
    amount = returned(k, cell_m, layer_mm * 1e-3, weight / (os * os * math.sqrt(ny * nx)))
    turn = on(a["phase"])[:, None].expand_as(amount)
    last = torch.polar(amount.abs(), turn + math.pi * (amount < 0)).to(torch.complex64)
    return [(o * last[:, None]).transpose(0, 1).contiguous() for o in out]


def _phasor(turns: Any) -> Any:
    import torch

    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


def _factors(
    flow: VolumeFlow, seq: Any, layers: Sequence[Any], b1: Any, lines: np.ndarray
) -> Iterator[tuple[np.ndarray, Any, np.ndarray]]:
    """``velocity_field._factors`` of a volume: ``(lines, factors (P, L, h, w), weights)``."""
    import torch

    from spectramr_io.velocity_field import moment_nodes

    events = seq.timeline()
    moments = echo_moments(seq, float(layers[0].field_t))[0][lines]
    t1_s = torch.stack([m.t1_ms for m in layers]).flatten()[flow.cells].double() * 1e-3
    t1_s = torch.where(t1_s > 0, t1_s, 1.0)
    flips = torch.deg2rad(events[0].flip_excitation_deg * b1.flatten()[flow.cells].double())
    state, more, speed = _by_frame(flow, events, flips, t1_s, lines)
    if not flow.velocity_phase:
        moments = np.zeros_like(moments)
    for i in range(len(more)):
        chosen = np.flatnonzero(state == i)
        v = flow.unit.double() * speed[i][flow.vessel]
        nodes, weights = moment_nodes(moments[chosen], v.abs().amax(1).cpu().numpy())
        out = torch.ones(
            (len(nodes), math.prod(flow.shape)), dtype=torch.complex64, device=v.device
        )
        for row, node in zip(out, nodes, strict=True):
            turns = torch.as_tensor(node, device=v.device) @ v
            row[flow.cells] = torch.polar(more[i], -2 * math.pi * turns).to(torch.complex64)
        yield chosen, out.unflatten(1, flow.shape), weights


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
    exact = replace(scanner, digitiser=None)
    still = run(seq, layers, exact, noise_seed=None)
    parts = [list(_factors(f, seq, layers, b1, taken)) if len(f.cells) else [] for f in flows]
    moving = torch.zeros(math.prod(flows[0].shape), dtype=torch.bool, device=coils.device)
    moving[flows[0].cells] = True
    blood = [
        replace(m, pd=torch.where(own, m.pd, 0.0))
        for m, own in zip(layers, moving.unflatten(0, flows[0].shape), strict=True)
    ]
    return with_changes(run, seq, blood, still, exact, coils, parts, noise_seeds, scanner, threads)
