"""K-space of one slice in many states under a scan that runs on: every line from the steady state of its
state (``scanner_steady``), or on request as the scan approaches it from its first pulse.

A Cartesian line sees of every cell one complex weight, the magnetisation after its pulse, times what the
time since that pulse makes of it. So a state is one weighted image, whose lines are sums over the
cells: exact, for any number of tissues, field maps of B0 and B1, a slice profile and a spread of the
field within a voxel. Eddy currents, concomitant fields and nonlinear gradients take ``running_errors``. Refused
by name: eddy currents of a sequence without RF spoiling, motion of the scanner's own, a phase encoding that is not over when the readout begins. SIMULATED
data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.running_errors import bent_steady
from spectramr_io.running_slice import SliceStates, Term, nodes, wave
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_steady import balanced, coherences, settle

__all__ = ["Running", "play_running"]

#: A scan is in its steady state when no cell is off by more, of the equilibrium.
_SETTLED = 1e-4
#: Readouts summed together, between two looks at whether the scan has settled.
_TOGETHER = 256
#: Gains of one state summed together.
_GAINS = 6


@dataclass(frozen=True)
class Running:
    """``signal`` ``(state, coil, line, sample)`` in the steady state, lines in the order of the
    sequence, ``noise_std`` that of a sample, and whether the sequence is ``balanced``. ``first``
    ``(readout, coil, sample)`` are the first readouts of the scan, those before it had settled, if they
    were asked for."""

    signal: Any
    noise_std: float
    balanced: bool
    first: Any = None


def _weights(s: SliceStates) -> tuple[list[tuple[Any, Any]], list[Term]]:
    """``([(term or None, (time or 1, cell))], terms)`` in the steady state: what readouts take of each
    cell, one entry for every image that has lines of its own."""
    import torch

    rep = s.rep
    if s.flat and s.spread is None and rep.step == 0 and not rep.spoiled:
        share, total = s.share(0), 0.0
        for i in range(len(s.z)):
            flip = rep.flip * float(s.flips[i, -1]) * s.b1
            turns = s.hz * rep.tr_s + rep.turn
            total = total + complex(share[i]) * balanced(s.t1, s.t2, flip, turns, rep.tr_s)
        return [(None, total[None])], []
    t1, t2, b1, of = s.kinds()
    each = [coherences(rep, t1, t2, rep.flip * float(v) * b1) for v in s.flips[:, -1]]
    orders, amps = each[0][0], torch.stack([a for _, a in each], 1)  # (order, bin, kind)
    size = amps.abs().amax(2).cpu().numpy()
    terms = s.terms(size, orders.tolist())
    at = {int(v): i for i, v in enumerate(orders.tolist())}
    times = None if s.spread is None else nodes(s.t, float(s.spread.abs().sum(0).amax()))[0]
    alone, together = [], 0.0
    for term in terms:
        w = (term.share @ amps[at[term.order]])[of] * s.waved(term.order)
        w = w[None] if times is None else w * s.blurred(term.order, times)
        whole = bool(term.samples.all() & term.lines.all())
        if whole and (rep.step == 0 or term.order == 0):
            together = together + w * torch.polar(torch.ones_like(term.phase[0]), term.phase[0])
        else:
            alone.append((term, w))
    return ([] if isinstance(together, float) else [(None, together)]) + alone, terms


def _steady(s: SliceStates, images: list[tuple[Any, Any]], n_coils: int, gains: Any = None) -> Any:
    """``(state, coil, line, sample)``, or ``(state, gain, coil, line, sample)``."""
    if gains is not None:
        return _weighed(s, images, gains)
    import torch

    (h, w), t = s.shape, s.t.float()
    ex, ey = wave(s.kx, s.x), wave(s.ky, s.y)
    out = s.coils.new_zeros((len(s.members), n_coils, len(s.ky), len(s.kx)))
    coils = s.coils.permute(1, 0, 2).contiguous()
    lag = None
    if s.spread is not None:
        lag = nodes(s.t, float(s.spread.abs().sum(0).amax()))[1].float()
    with exact_products(out):
        for i, mine in enumerate(s.members):
            place = s.place[mine]
            decay = -t[:, None] / s.t2[mine].float()
            turns = -2 * math.pi * t[:, None] * s.hz[mine].float()
            since = torch.polar(torch.exp(decay), turns)  # (sample, cell)
            for term, weight in images:
                own = (weight[:, mine] * s.pd[mine]).to(torch.complex64)
                own = own if lag is None or len(own) == 1 else lag.T.to(own.dtype) @ own
                volume = out.new_zeros((len(t), h * w))
                volume[:, place] = own * since
                volume = volume.unflatten(1, (h, w)) * ex[:, None]
                lines = ey @ (coils @ volume.permute(1, 2, 0)).flatten(1)
                lines = lines.unflatten(1, (n_coils, -1)).permute(1, 0, 2)
                if term is not None:
                    phase = torch.polar(term.lines.float(), term.phase.float())
                    lines = lines * phase[:, None] * term.samples
                out[i] += lines
    return out * s.scale


def _weighed(s: SliceStates, images: list[tuple[Any, Any]], gains: Any) -> Any:
    """``(state, gain, coil, line, sample)``: the cells times each of their gains, summed over the part of
    the grid that has cells."""
    import torch

    w, t = s.shape[1], s.t.float()
    ex, ey = wave(s.kx, s.x), wave(s.ky, s.y)
    out = s.coils.new_zeros((len(gains), len(gains[0]), len(s.coils), len(s.ky), len(s.kx)))
    lag = None
    if s.spread is not None:
        lag = nodes(s.t, float(s.spread.abs().sum(0).amax()))[1].to(torch.complex64)
    with exact_products(out):
        for i, mine in enumerate(s.members):
            if not len(mine):
                continue
            row, column = s.place[mine] // w, s.place[mine] % w
            (y0, y1), (x0, x1) = (
                torch.stack([v.min(), v.max() + 1]).tolist() for v in (row, column)
            )
            box, place = (y1 - y0, x1 - x0), (row - y0) * (x1 - x0) + column - x0
            coils = s.coils[:, y0:y1, x0:x1].permute(1, 0, 2)
            since = torch.polar(
                torch.exp(-t[:, None] / s.t2[mine].float()),
                -2 * math.pi * t[:, None] * s.hz[mine].float(),
            )
            for term, weight in images:
                own = (weight[:, mine] * s.pd[mine]).to(torch.complex64)
                own = own if lag is None or len(own) == 1 else lag.T @ own
                for first in range(0, len(gains[i]), _GAINS):
                    some = gains[i][first : first + _GAINS][:, s.place[mine]]
                    volume = out.new_zeros((len(some), len(t), math.prod(box)))
                    volume[..., place] = some[:, None] * (own * since)
                    volume = volume.unflatten(2, box) * ex[:, None, x0:x1]
                    lines = coils @ volume.flatten(0, 1).permute(
                        1, 2, 0
                    )  # (y, coil, gain * sample)
                    lines = (ey[:, y0:y1] @ lines.flatten(1)).unflatten(
                        1, (len(s.coils), len(some), -1)
                    )
                    lines = lines.permute(2, 1, 0, 3)
                    if term is not None:
                        phase = torch.polar(term.lines.float(), term.phase.float())
                        lines = lines * phase[:, None] * term.samples
                    out[i, first : first + len(some)] += lines
    out *= s.scale
    return out


def _started(
    s: SliceStates, images: Any, terms: list[Term], state: np.ndarray, line: np.ndarray
) -> Any:
    """``(readout, coil, sample)`` of the first readouts, in the ``state`` and of the ``line`` given, until
    the scan has settled."""
    import torch

    if s.flat and s.spread is not None:
        raise ValueError("start_up: a spread of the field in a balanced sequence is not in it")
    fastest = s.hz.abs().amax() + (0.0 if s.spread is None else s.spread.abs().sum(0).amax())
    times, lag = nodes(s.t, float(fastest))
    line_t = torch.as_tensor(line, device=s.device)
    whole = [Term(0, s.on(v.real) + 1j * s.on(v.imag), torch.ones_like(s.kx, dtype=torch.bool),
                   torch.ones_like(s.ky, dtype=torch.bool), None) for v in (s.share(0),)]  # fmt: skip
    if terms:
        t1, t2, b1, of = s.kinds()
        n = 1 if s.rep.spoiled else 2 * math.ceil(9.0 * float(t2.max()) / s.rep.tr_s) + 2
        grid = torch.arange(n, dtype=torch.float64, device=s.device)[:, None] / n
        zero = torch.zeros_like(t1)
        runs = [settle(s.rep, t1, t2, b1, zero, f, grid) for f in s.flips]
        turn = torch.stack([torch.polar(torch.ones_like(grid[:, 0]), 2 * math.pi * v.order * grid[:, 0])
                            for v in terms]) / n  # fmt: skip
        seen, waves = terms, [s.waved(v.order) for v in terms]
        shares = torch.stack([v.share for v in terms])
        amps = lambda now: torch.einsum("vt,vb,btk->vk", turn, shares, torch.stack(now))  # noqa: E731
        final = None
    else:
        runs = [settle(s.rep, s.t1, s.t2, s.b1, s.hz, f, torch.zeros_like(s.hz)) for f in s.flips]
        seen, waves, of = whole, [None], None
        amps = lambda now: torch.einsum("b,bk->k", whole[0].share, torch.stack(now))[None]  # noqa: E731
        final = images[0][1]
    out, done, before = [], 0, None
    while done < len(state):
        many = min(_TOGETHER, len(state) - done)
        held = torch.stack([amps([next(r) for r in runs]).to(torch.complex64) for _ in range(many)])
        out.append(_first(s, held, seen, waves, of, times, lag, state[done : done + many],
                          line_t[done : done + many]))  # fmt: skip
        done += many
        # Settled: the cells are at their steady state, or the coherences no longer change in size.
        last = held[-1] if final is not None else held[-1].abs()
        goal = final if final is not None else before
        before = last
        if goal is not None and float((last - goal).abs().amax()) < _SETTLED:
            break
    return torch.cat(out)


def _first(
    s: SliceStates, held: Any, seen: list[Term], waves: list[Any], of: Any, times: Any, lag: Any,
    state: np.ndarray, line: Any,
) -> Any:  # fmt: skip
    """``(readout, coil, sample)`` of the magnetisation ``held`` ``(readout, term, cell or kind)``."""
    import torch

    (h, w), t = s.shape, times.float()
    ex, ey = wave(s.x, s.kx), wave(s.ky[line], s.y)
    n_coils = len(s.coils)
    out = held.new_zeros((len(held), n_coils, len(s.kx)))
    with exact_products(out):
        for i in np.unique(state):
            rows = torch.as_tensor(np.flatnonzero(state == i), device=s.device)
            mine = s.members[i]
            place = s.place[mine]
            since = torch.polar(
                torch.exp(-t[:, None] / s.t2[mine].float()),
                -2 * math.pi * t[:, None] * s.hz[mine].float(),
            ) * s.pd[mine].float()  # fmt: skip
            for v, (term, turned) in enumerate(zip(seen, waves, strict=True)):
                own = held[rows, v][:, mine if of is None else of[mine]]
                if turned is not None:
                    own = own * turned[mine].to(own.dtype)
                image = own.new_zeros((len(rows), h * w))
                image[:, place] = own
                image = image.unflatten(1, (h, w)) * ey[rows][:, :, None]
                fine = since if s.spread is None else since * s.blurred(term.order, times)[:, mine]
                seen_by = own.new_zeros((len(t), h * w))
                seen_by[:, place] = fine.to(own.dtype)
                both = (s.coils[:, None] * seen_by.unflatten(1, (h, w))).flatten(0, 1)
                lines = both.permute(2, 0, 1) @ image.permute(2, 1, 0)  # (w, coil * K, readout)
                lines = lines.permute(2, 1, 0) @ ex  # (readout, coil * K, sample)
                lines = (lines.unflatten(1, (n_coils, -1)) * lag.float()).sum(2)
                out[rows] += lines * term.samples * term.lines[line[rows]][:, None, None]
    return out * s.scale


def play_running(
    seq: Any, states: Sequence[Any], scanner: Any, *, matrix: tuple[int, int],
    start: tuple[np.ndarray, np.ndarray] | None = None, offset_mm: float = 0.0,
    gains: Sequence[Any] | None = None, threads: int | None = None,
) -> Running:  # fmt: skip
    """The lines of ``seq`` in each of ``states``, maps on one grid, once the scan has run for long; its
    dummies do not matter. ``start`` ``(state, line)`` names what each readout of a scan reads from its
    beginning, one repetition after the other: ``first`` then holds those before it had settled, each as if the
    patient had been in its state since the first pulse. ``offset_mm`` is the slice position along z, which matters
    with concomitant fields and nonlinear gradients. ``gains``, ``(gain, cell)`` complex64 of the grid for each state, multiply
    its cells: ``signal`` is then ``(state, gain, coil, line, sample)`` (``cine_inflow``); not with ``start``."""
    if gains is not None and start is not None:
        raise ValueError("start_up: the gains are those of a steady state")
    s = SliceStates(seq, states, scanner, matrix, threads, offset_mm=offset_mm)
    if s.bent:
        if start is not None:
            raise ValueError(
                "start_up: eddy currents, concomitant fields and nonlinear gradients are in the steady "
                "state alone"
            )
        errors = scanner.errors or ScannerErrors()
        return Running(bent_steady(s, scanner, errors, seq, gains), s.noise_std, s.flat)
    images, terms = _weights(s)
    signal = _steady(s, images, len(s.coils), gains)
    first = None if start is None else _started(s, images, terms, *map(np.asarray, start))
    return Running(signal, s.noise_std, s.flat, first)
