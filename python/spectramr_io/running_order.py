"""The lines of a balanced scan in the order it plays them, one rotation of every cell per pulse: what a line
remembers of the lines before it is then there. ``running_errors`` takes every line as repeated for ever, which
does not hold for eddy currents, nor for concomitant fields at low field with B0 across the bore. The cells of
all states step together on their device. SIMULATED data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.repetition_errors import Waveform, lagged
from spectramr_io.running_errors import turned
from spectramr_io.running_slice import SliceStates, nodes
from spectramr_io.scanner_errors import ScannerErrors

__all__ = ["play_cine", "play_ordered"]

#: Bytes of the magnetisation of the pulses that wait to be read.
_HELD = 1 << 28
#: Values (coil, read, cell) of a product at once.
_PRODUCT = 1 << 24


def _eddies(
    waves: Any, terms: Any, rows: np.ndarray, lap: int, tr_s: float
) -> tuple[np.ndarray, ...]:
    """Moments, cycles/m, of the eddy currents: ``(sample,)`` along x and z, the same for every pulse, and along
    y ``(pulse,)`` over the repetition and ``(pulse, sample)`` up to each sample, and ``(pulse, term)`` the
    lag along y at each pulse. The first ``lap`` pulses were played over and over before."""
    at = np.append(waves.reads_s, tr_s)
    own, left = waves.eddy_from_rest(terms, at)
    decay = np.exp(-tr_s / np.asarray([tau for _, tau in terms]))
    lag = np.zeros((len(rows), len(terms)))
    now = np.zeros(len(terms))
    for row in rows[:lap]:
        now = now * decay + left[row, :, 1]
    now /= 1 - decay**lap
    for i, row in enumerate(rows):
        lag[i] = now
        now = now * decay + left[row, :, 1]
    along_y = own[rows, :, 1] + lag @ lagged(terms, at).T
    both = waves.eddy(terms)[0]
    return both[:, 0], both[:, 2], along_y[:, -1], along_y[:, :-1], lag


def _slopes(waves: Any, where: Any, larmor: float, axis: int, terms: Any) -> list[tuple[Any, Any]]:
    """For every eddy current, the turns that a unit of its lag along y adds to the concomitant phase of a
    repetition and up to its middle sample, ``(line or 1, cell)`` float32 each. The square of the lag is
    left out."""
    if not terms:
        return []
    out, lags = [], waves.lags(terms)
    for k in range(len(terms)):
        size = max(float(np.abs(lags[:, k]).max()), 1.0)
        shift = np.zeros_like(lags)
        shift[:, k, 1] = size
        up = waves.concomitant(where, larmor, axis, terms, lags + shift)[:2]
        down = waves.concomitant(where, larmor, axis, terms, lags - shift)[:2]
        out.append(tuple(((a - b) / (2 * size)).float() for a, b in zip(up, down, strict=True)))
    return out


def _repeated(e1: Any, e2: Any, c: Any, s: Any, angles: Any) -> tuple[Any, Any]:
    """Transverse complex and longitudinal magnetisation after the first of the pulses whose repetitions turn the
    cells by ``angles``, played over and over: the fixed point of one lap, which is an affine map."""
    import torch

    # What a lap makes of each unit vector, and of nothing.
    unit = torch.eye(4, dtype=e1.dtype, device=e1.device)[:, :, None]
    m, z = torch.complex(unit[:, 0], unit[:, 1]), unit[:, 2]
    for angle in angles:
        m = m * torch.polar(e2, angle)
        z = z * e1 + unit[:, 3] * (1 - e1)
        m, z = torch.complex(c * m.real + s * z, m.imag), c * z - s * m.real
    lap = torch.stack([m.real, m.imag, z.expand_as(m.real)], -1).transpose(0, 1)  # (cell, 4, 3)
    rest = unit[:3, :3, 0] - lap[:, :3].transpose(1, 2)
    found = torch.linalg.solve(rest, lap[:, 3])
    return torch.complex(found[:, 0], found[:, 1]), found[:, 2]


def play_ordered(
    seq: Any, states: Sequence[Any], scanner: Any, *, matrix: tuple[int, int], rows: Any, pulse: Any,
    state: Any, offset_mm: float = 0.0, gain: Any = None, threads: int | None = None,
) -> tuple[Any, float]:  # fmt: skip
    """``(read, coil, nx)`` of a scan whose pulse ``i`` plays the readout ``rows[i]`` of ``seq``, and the noise of a
    sample. Read ``r`` is that of the pulse ``pulse[r]`` in ``states[state[r]]``: the patient was always in that
    state, but the lines before were those that the scan played. Its first lines, as many as an image has, were
    played over and over before. ``gain(reads, state, cells)`` is what multiplies the ``cells`` of the grid in some
    reads of one state, ``(read, cell)`` complex64, or None (``cine_inflow``)."""
    import torch

    s = SliceStates(seq, states, scanner, matrix, threads, ordered=True, offset_mm=offset_mm)
    rep, on = s.rep, s.on
    if rep.step != 0 or rep.spoiled or not s.flat:
        raise ValueError("stepped: only a balanced sequence; a spoiled one is played as 'steady'")
    if s.spread is not None:
        raise ValueError("stepped: the spread of the field within a voxel is not in it")
    errors = scanner.errors or ScannerErrors()
    rows, reads, state = (np.asarray(v, np.int64) for v in (rows, pulse, state))
    lap = min(matrix[0], len(rows))
    waves = Waveform(seq, rep, [v * 1e-6 for v in errors.gradient_delay_us])
    kx, ky, kz = s.kx, s.ky[on(rows).long()], on(rep.k[0, :, 2])
    # What the eddy currents along z turn where the slice lies off the isocentre.
    pushed, late, apart, aside = np.zeros(len(rows)), None, None, 0.0
    terms = [(a, tau * 1e-3) for a, tau in errors.eddy if a]
    if terms:
        more_x, more_z, pushed, after, lag = _eddies(waves, terms, rows, lap, rep.tr_s)
        # How far the lag is off that of a line repeated for ever.
        apart = lag - waves.lags(terms)[rows, :, 1]
        aside = on(more_z * s.offset)[:, None]
        kx, kz, after = kx + on(more_x), kz + on(more_z), on(after)
        ky, late = ky + after.mean(1), after - after.mean(1, keepdim=True)
    bend = errors.gradient_nonlinearity
    y, x = s.y[s.place // s.shape[1]], s.x[s.place % s.shape[1]]
    out = s.coils.new_zeros((len(reads), len(s.coils), len(s.kx)))
    coils, wanted = s.coils.flatten(1), np.unique(reads)
    away = on([[0.0], [0.0], [s.offset]])
    late_hz = 0.0 if late is None else float(late.abs().max())
    interpolated = late_hz * float(s.y.abs().max()) > 1e-5
    if interpolated:
        spots, share = nodes(torch.sort(s.y).values, late_hz, 1e-4)
        share = share[:, torch.searchsorted(torch.sort(s.y).values, y)].float()
    fades = [torch.exp(-rep.tr_s / v) for v in (s.t1, s.t2)]
    e1, e2 = (v.float() for v in fades)
    room = max(1, _HELD // (8 * len(s.place)))
    for b, height in enumerate(s.z):
        where = torch.stack([x, y, torch.full_like(x, float(height))]).double()
        seen = where
        if bend is not None and not bend.linear():
            seen = where + bend.block((where + away) * 1e3)[:3].double()
        whole = ahead = along = where.new_zeros((1, len(x)))
        slopes: list[tuple[Any, Any]] = []
        if scanner.concomitant:
            larmor = GAMMA_HZ_PER_T * float(scanner.field_t)
            given = (where + away, larmor, "xyz".index(scanner.b0_axis), terms)
            whole, ahead, along = waves.concomitant(*given)
            slopes = _slopes(waves, *given)
        q = on(rep.q)
        flip = rep.flip * float(s.flips[b, -1]) * s.b1
        still = s.hz * rep.tr_s + (q[:, None] * seen).sum(0) + rep.turn
        own = lambda v, row: v[row if len(v) > 1 else 0]  # noqa: E731
        # The angle by which a repetition of each line turns the cells.
        turns = torch.stack([still + v for v in whole])
        turns, moved = -2 * math.pi * (turns - turns.round()), -2 * math.pi * seen[1]
        tips = torch.cos(flip), torch.sin(flip)

        def turning(i: int, table: Any, up: Any) -> Any:
            """The angle of repetition ``i``."""
            now = torch.add(own(table, rows[i]), up, alpha=float(pushed[i]))
            for k, (slope, _) in enumerate(slopes):
                now = now.add_(own(slope, rows[i]), alpha=-2 * math.pi * float(apart[i, k]))
            return now

        before = (turning(i, turns, moved) for i in range(lap))
        m, z = _repeated(*fades, *tips, before)
        m, z, angle, moved = m.to(torch.complex64), z.float(), turns.float(), moved.float()
        c, si = (v.float() for v in tips)
        sample = kx[:, None] * seen[0] + s.hz * s.t[:, None] + along + kz[:, None] * seen[2]
        sample = sample + aside
        fine = torch.exp(-s.t[:, None] / s.t2) * (s.weight * torch.sinc(kz * s.layer))[:, None]
        right = turned(sample, fine)
        held, kept = m.new_empty((min(room, len(wanted)), len(m))), []
        due = set(wanted.tolist())
        with exact_products(out):
            for i in range(len(rows)):
                if i in due:
                    held[len(kept)] = m
                    kept.append(i)
                    if len(kept) == len(held) or i == wanted[-1]:
                        slot = np.full(len(rows), -1)
                        slot[kept] = np.arange(len(kept))
                        ready = np.flatnonzero(slot[reads] >= 0)
                        for one in np.unique(state[ready]).tolist():
                            r = ready[state[ready] == one]
                            at, slots = on(reads[r]).long(), on(slot[reads[r]]).long()
                            line, to = on(rows[reads[r]]).long(), on(r).long()
                            most = max(1, _PRODUCT // (len(r) * len(coils)))
                            for cells in s.members[one].split(most):
                                turns = (
                                    ky[at][:, None] * seen[1, cells] + own(ahead, line)[..., cells]
                                )
                                for k, (_, slope) in enumerate(slopes):
                                    size = on(apart[reads[r], k])[:, None]
                                    turns = turns + size * own(slope, line)[..., cells]
                                left = held[slots[:, None], cells] * turned(turns)
                                size = None if gain is None else gain(r, one, s.place[cells])
                                if size is not None:
                                    left = left * size
                                weight = coils[:, s.place[cells]] * s.pd[cells].float()
                                spokes = [(None, None)]
                                if interpolated:
                                    spokes = [(lag, turned(late[at] * p))
                                              for lag, p in zip(share, spots, strict=True)]  # fmt: skip
                                for lag, turn in spokes:
                                    mine = weight if lag is None else weight * lag[cells]
                                    got = (left * mine[:, None]) @ right[:, cells].T
                                    out[to] += (got if turn is None else got * turn).transpose(0, 1)
                        kept = []
                        if i == wanted[-1]:
                            break
                m = m * torch.polar(e2, turning(i, angle, moved))
                z = 1 + (z - 1) * e1
                m, z = torch.complex(c * m.real + si * z, m.imag), c * z - si * m.real
    return out * s.scale, s.noise_std


def play_cine(
    seq: Any, states: Sequence[Any], scanner: Any, matrix: tuple[int, int], rows: Any, pulse: Any,
    state: Any, offset_mm: float, threads: int | None, blood: Any = None,
) -> tuple[Any, Any, float]:  # fmt: skip
    """``(state, coil, line, nx)`` of a scan of whole frames, line after line, of each state, the reads of
    ``play_ordered`` and the noise of a sample. With ``blood``, a ``cine_inflow.Blood``, whole frames are those of its
    rows."""
    ny, n = matrix[0], len(states)
    shown, own = np.arange(n), {}
    if blood is not None:
        shown, own = np.append(shown, n + blood.state), {"gain": blood.of_frames(n, ny)}
    given = {"matrix": matrix, "threads": threads, "offset_mm": offset_mm}
    whole, std = play_ordered(
        seq, [*states, *(blood.alone if blood else ())], scanner, **given, **own, rows=np.arange(ny),
        pulse=np.tile(np.arange(ny), len(shown)), state=np.repeat(shown, ny),
    )  # fmt: skip
    whole = whole.unflatten(0, (-1, ny)).transpose(1, 2)
    if blood is not None:
        whole = whole[:n][blood.state] + whole[n:]
        own = {"gain": blood.of_reads}
    if not len(pulse):
        return whole, whole.new_empty((0, *whole.shape[1:2], matrix[1])), std
    got, _ = play_ordered(seq, states, scanner, **given, rows=rows, pulse=pulse, state=state, **own)
    return whole, got, std
