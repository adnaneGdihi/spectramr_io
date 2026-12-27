"""The lines of a balanced scan in the order it plays them, one rotation of every cell per pulse: what a line
remembers of the lines before it is then there. ``running_errors`` takes every line as repeated for ever, which
does not hold for eddy currents, nor for concomitant fields at low field with B0 across the bore. The cells of
all states step together on their device. SIMULATED data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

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
    y ``(pulse,)`` over the repetition and ``(pulse, sample)`` up to each sample. The first ``lap`` pulses were
    played over and over before."""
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
    return both[:, 0], both[:, 2], along_y[:, -1], along_y[:, :-1]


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
    state: Any, threads: int | None = None,
) -> tuple[Any, float]:  # fmt: skip
    """``(read, coil, nx)`` of a scan whose pulse ``i`` plays the readout ``rows[i]`` of ``seq``, and the noise of a
    sample. Read ``r`` is that of the pulse ``pulse[r]`` in ``states[state[r]]``: the patient was always in that
    state, but the lines before were those that the scan played. Its first lines, as many as an image has, were
    played over and over before."""
    import torch

    s = SliceStates(seq, states, scanner, matrix, threads, ordered=True)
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
    pushed, late = np.zeros(len(rows)), None
    if terms := [(a, tau * 1e-3) for a, tau in errors.eddy if a]:
        more_x, more_z, pushed, after = _eddies(waves, terms, rows, lap, rep.tr_s)
        kx, kz, after = kx + on(more_x), kz + on(more_z), on(after)
        ky, late = ky + after.mean(1), after - after.mean(1, keepdim=True)
    bend = errors.gradient_nonlinearity
    y, x = s.y[s.place // s.shape[1]], s.x[s.place % s.shape[1]]
    out = s.coils.new_zeros((len(reads), len(s.coils), len(s.kx)))
    coils, wanted = s.coils.flatten(1), np.unique(reads)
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
            seen = where + bend.block(where * 1e3)[:3].double()
        whole = ahead = along = where.new_zeros((1, len(x)))
        if scanner.concomitant:
            larmor = GAMMA_HZ_PER_T * float(scanner.field_t)
            whole, ahead, along = waves.concomitant(where, larmor, "xyz".index(scanner.b0_axis))
        q = on(rep.q)
        flip = rep.flip * float(s.flips[b, -1]) * s.b1
        still = s.hz * rep.tr_s + (q[:, None] * seen).sum(0) + rep.turn
        own = lambda v, row: v[row if len(v) > 1 else 0]  # noqa: E731
        # The angle by which a repetition of each line turns the cells.
        turns = torch.stack([still + v for v in whole])
        turns, moved = -2 * math.pi * (turns - turns.round()), -2 * math.pi * seen[1]
        tips = torch.cos(flip), torch.sin(flip)
        before = (own(turns, rows[i]) + moved * float(pushed[i]) for i in range(lap))
        m, z = _repeated(*fades, *tips, before)
        m, z, angle, moved = m.to(torch.complex64), z.float(), turns.float(), moved.float()
        c, si = (v.float() for v in tips)
        sample = kx[:, None] * seen[0] + s.hz * s.t[:, None] + along + kz[:, None] * seen[2]
        fine = torch.exp(-s.t[:, None] / s.t2) * (s.weight * torch.sinc(kz * s.layer))[:, None]
        right = turned(sample, fine)
        held, kept = m.new_empty((min(room, len(wanted)), len(m))), []
        due = set(wanted.tolist())
        for i, row in enumerate(rows.tolist()):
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
                            turns = ky[at][:, None] * seen[1, cells] + own(ahead, line)[..., cells]
                            left = held[slots][:, cells] * turned(turns)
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
            m = m * torch.polar(e2, torch.add(own(angle, row), moved, alpha=float(pushed[i])))
            z = 1 + (z - 1) * e1
            m, z = torch.complex(c * m.real + si * z, m.imag), c * z - si * m.real
    return out * s.scale, s.noise_std


def play_cine(
    seq: Any, states: Sequence[Any], scanner: Any, matrix: tuple[int, int], rows: Any, pulse: Any,
    state: Any, threads: int | None,
) -> tuple[Any, Any, float]:  # fmt: skip
    """``(state, coil, line, nx)`` of a scan of whole frames, line after line, of each state, the reads of
    ``play_ordered`` and the noise of a sample."""
    ny, n = matrix[0], len(states)
    given = {"matrix": matrix, "threads": threads}
    whole, std = play_ordered(
        seq, states, scanner, **given, rows=np.arange(ny), pulse=np.tile(np.arange(ny), n),
        state=np.repeat(np.arange(n), ny),
    )  # fmt: skip
    whole = whole.unflatten(0, (n, ny)).transpose(1, 2)
    if not len(pulse):
        return whole, whole.new_empty((0, *whole.shape[1:2], matrix[1])), std
    got, _ = play_ordered(seq, states, scanner, **given, rows=rows, pulse=pulse, state=state)
    return whole, got, std
