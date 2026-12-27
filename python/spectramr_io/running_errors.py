"""Steady lines whose cells are not encoded on a grid: eddy currents, concomitant fields and nonlinear gradients
(``scanner_running``). The phase of a cell is a part per line plus one per sample, so the lines of a coil
are a product of two matrices over the cells. What an eddy current of the phase encoding leaves
during the readout is neither, and is interpolated across y. SIMULATED data."""

from __future__ import annotations

import math
from itertools import product
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.repetition_errors import Waveform
from spectramr_io.scanner_steady import balanced, coherences

__all__ = ["bent_steady", "turned"]

#: Cells of a product at once.
_CELLS = 1 << 15


def turned(turns: Any, size: Any = None) -> Any:
    """``size exp(-2 pi i turns)`` complex64."""
    import torch

    angle = (-2 * math.pi * (turns - turns.round())).float()
    size = torch.ones_like(angle) if size is None else size.float().expand_as(angle).contiguous()
    return torch.polar(size, angle)


def bent_steady(s: Any, scanner: Any, errors: Any, seq: Any, gains: Any = None) -> Any:
    """``(state, coil, line, sample)`` of the ``SliceStates`` ``s``, or ``(state, gain, coil, line, sample)``."""
    import torch

    from spectramr_io.running_slice import nodes

    rep, on = s.rep, s.on
    t1, t2, b1, of = s.kinds()
    flat = s.flat and s.spread is None and rep.step == 0 and not rep.spoiled
    kx, ky, kz = s.kx, s.ky, on(rep.k[0, :, 2])
    waves = None
    eddy = [(a, tau * 1e-3) for a, tau in errors.eddy if a]
    if eddy or scanner.concomitant:
        waves = Waveform(seq, rep, [v * 1e-6 for v in errors.gradient_delay_us])
    # What the eddy currents along z turn where the slice lies off the isocentre.
    late, aside = None, 0.0
    if eddy:
        more = on(waves.eddy(eddy))  # (line, sample, 3), along x and z the same in every line
        kx, kz = kx + more[0, :, 0], kz + more[0, :, 2]
        aside = (more[0, :, 2] * s.offset)[:, None]
        late = more[..., 1] - more[..., 1].mean(1, keepdim=True)
        ky = ky + more[..., 1].mean(1)
    if flat:
        terms = [None]
    else:
        each = [coherences(rep, t1, t2, rep.flip * float(v) * b1) for v in s.flips[:, -1]]
        orders, amps = each[0][0], torch.stack([a for _, a in each], 1)
        terms = s.terms(amps.abs().amax(2).cpu().numpy(), orders.tolist())
        at = {int(v): i for i, v in enumerate(orders.tolist())}
    bend = errors.gradient_nonlinearity
    y, x = s.y[s.place // s.shape[1]], s.x[s.place % s.shape[1]]
    many = () if gains is None else (len(gains[0]),)
    out = s.coils.new_zeros((len(s.members), *many, len(s.coils), len(s.ky), len(s.kx)))
    coils, away = s.coils.flatten(1), on([[0.0], [0.0], [s.offset]])
    for b, height in enumerate(s.z):
        where = torch.stack([x, y, torch.full_like(x, float(height))]).double()
        seen = where
        if bend is not None and not bend.linear():
            seen = where + bend.block((where + away) * 1e3)[:3].double()
        whole = ahead = along = 0.0
        if scanner.concomitant:
            larmor = GAMMA_HZ_PER_T * float(scanner.field_t)
            whole, ahead, along = waves.concomitant(
                where + away, larmor, "xyz".index(scanner.b0_axis), eddy
            )
        q = on(rep.q)
        turns = s.hz * rep.tr_s + q[0] * seen[0] + q[1] * seen[1] + whole
        to_line = ky[:, None] * seen[1] + ahead
        to_sample = kx[:, None] * seen[0] + s.hz * s.t[:, None] + along + aside
        size = torch.exp(-s.t[:, None] / s.t2)
        flip = rep.flip * float(s.flips[b, -1])
        for term in terms:
            order = 0 if term is None else term.order
            if term is None:
                weight = balanced(s.t1, s.t2, flip * s.b1, turns + rep.turn, rep.tr_s)
                line = to_line
            else:
                weight = amps[at[order], b][of]
                line = to_line + order * turns
            left = weight.to(torch.complex64) * turned(line)
            if term is not None:
                phase = torch.polar(term.lines.float(), term.phase.float())
                left = left * phase[:, None]
            through = kz + order * q[2]
            sample = to_sample + through[:, None] * seen[2]
            share = s.weight * torch.sinc(through * s.layer)
            fine = size * share[:, None]
            if s.spread is not None:
                fine = fine * s.blurred(order, s.t)
            right = turned(sample, fine)
            if term is not None:
                right = right * term.samples[:, None]
            parts = [(None, None)]
            if late is not None and float(late.abs().max() * s.y.abs().max()) > 1e-5:
                places = torch.sort(s.y).values
                spots, lag = nodes(places, float(late.abs().max()))
                lag = lag[:, torch.searchsorted(places, y)]
                parts = [(lag[i].float(), turned(late * spots[i])) for i in range(len(spots))]
            with exact_products(out):
                for i, mine in enumerate(s.members):
                    for some in mine.split(_CELLS):
                        held = coils[:, s.place[some]] * s.pd[some].float()
                        into = [(out[i], held)]
                        if gains is not None:
                            into = [
                                (o, held * g[s.place[some]])
                                for o, g in zip(out[i], gains[i], strict=True)
                            ]
                        for (to, held), (lag_of, after) in product(into, parts):
                            own = held if lag_of is None else held * lag_of[some]
                            got = (left[:, some] * own[:, None]) @ right[:, some].T
                            to += got if after is None else got * after
    return out * s.scale
