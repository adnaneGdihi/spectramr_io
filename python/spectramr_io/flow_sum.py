r"""The sum over the moving cells of a Cartesian scan of a slab, taken at a few lines and samples.

A cell at ``r`` with the velocity ``v`` gives sample ``n`` of the line ``(k_y, k_z)``

.. math:: a_n(r)\, e^{-2 \pi i (k_{x,n} x + g_n \cdot v)}\,
          e^{-2 \pi i (k_y y + M_y v_y)}\, e^{-2 \pi i (k_z z + M_z v_z + M_x v_x)},

as the gradients of an axis, and so its moment, follow the phase encoding of that axis alone. The
cells of a small tile of the image plane differ little in ``x`` and ``y``, so without the phase of the
middle of their tile the factors of the lines, and those of the samples, span few functions. The sum
is taken at the lines and samples that ``scanner_factor.skeleton`` picks and fitted to the others. The
fit is measured on cells it was not made on; above ``TOLERANCE`` every line or sample is summed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.scanner_factor import skeleton

__all__ = [
    "TOLERANCE",
    "AtRest",
    "Beats",
    "Lines",
    "Motion",
    "by_line",
    "lines_of",
    "phasor",
    "summed",
]

#: Error the fit may leave in any cell, over its signal at rest, and to which its rows are chosen: at
#: first and if that is not enough.
TOLERANCE, _CHOSEN = 3e-7, (3e-8, 1e-8)
#: Points the rows are chosen on, and others the fit is measured on.
_MADE, _UNSEEN = 512, 192
#: First moments closer than this, cycles s/m, turn no blood noticeably.
_SAME = 1e-10
#: Voxels across a tile.
_TILE = 12.0
#: Bytes the phase factors of the cells summed at once may take.
_BYTES = 1 << 27


def phasor(turns: Any) -> Any:
    """``exp(-2 pi i turns)`` as complex64."""
    import torch

    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


@dataclass(frozen=True, eq=False)
class Lines:
    """Readouts that are read alike, as pairs of a row of ``y`` ``(rows, 2)``, ``k_y`` in cycles/m and
    ``M_y`` in cycles s/m, and one of ``z``; ``mx`` is the ``M_x`` of all at their middle sample."""

    y: Any
    z: Any
    at_y: Any
    at_z: Any
    mx: float


def lines_of(ky: np.ndarray, kz: np.ndarray, moments: np.ndarray, device: Any) -> Lines | None:
    """The :class:`Lines` of the readouts at ``ky`` and ``kz`` with first ``moments`` ``(line, 3)``;
    None where these do not follow the phase encoding of their axis alone."""
    import torch

    rows, at = [], []
    for k, moment in ((ky, moments[:, 1]), (kz, moments[:, 2])):
        _, first, back = np.unique(np.round(k, 6), return_index=True, return_inverse=True)
        found, back = np.column_stack([k, moment])[first], back.ravel()
        if np.abs(found[back, 1] - moment).max() > _SAME:
            return None
        rows.append(torch.as_tensor(found, device=device))
        at.append(torch.as_tensor(back, device=device))
    if np.ptp(moments[:, 0]) > _SAME:
        return None
    return Lines(*rows, *at, float(moments[0, 0]))


@dataclass(frozen=True, eq=False)
class Motion:
    """How ``n`` cells move in one state of the beat: ``speed`` ``(vessel,)`` m/s over the ``unit`` of
    :func:`summed`, ``held`` ``(n,)`` what is left of their signal, ``lines`` the readouts in it (None:
    all), and ``sigma`` ``(n,)`` m/s the spread of the velocities in a cell, alike in all directions,
    which fades it by ``exp(-2 pi^2 sigma^2 |M|^2)``; None is 0. ``each`` ``(n,)`` m/s, if given, is the
    speed of every cell instead of that of its vessel."""

    speed: Any
    held: Any
    lines: Any = None
    sigma: Any = None
    each: Any = None

    def of(self, vessel: Any) -> Any:
        """The speeds of cells of the ``vessel`` ``(n,)``."""
        return self.speed[vessel] if self.each is None else self.each


@dataclass(frozen=True, eq=False)
class Beats:
    """How ``n`` cells move in many states of an irregular rhythm, each of few lines. ``speed`` ``(state, vessel)``
    m/s; ``row`` ``(m,)`` is the state of each of ``lines`` ``(m,)``, rising; ``cells(states)`` gives the speed of every
    cell, ``held`` and ``sigma`` or None, all ``(state, n)`` as in :class:`Motion`, and ``sigma`` ``(n,)`` is
    the largest."""

    speed: Any
    row: Any
    lines: Any
    cells: Callable[[Any], tuple[Any, Any, Any]]
    sigma: Any = None


@dataclass(frozen=True, eq=False)
class AtRest:
    """What a cell at rest has in the samples but for the phase of its place. ``along(samples, cells, exact)``
    ``(sample, n)`` is that of the cells themselves, complex64, or complex128 if ``exact``, and
    ``of(values)`` ``(sample, m)`` complex128 that of cells with the ``values`` ``(k, m)`` instead of the
    ``(k, n)`` of :attr:`values`, first the off-resonance."""

    along: Callable[..., Any]
    values: Any
    of: Callable[[Any], Any]


def _faded(moment: Any, sigma: Any) -> Any:
    """What a spread ``sigma`` ``(n,)`` leaves at the ``moment`` ``(rows,)`` of one axis."""
    return (-2.0 * (math.pi * moment[:, None] * sigma).square()).exp()


def _factors(k: Any, place: Any, moment: Any, v: Any, sigma: Any) -> Any:
    """``(rows, n)`` complex64: the factors of one axis of cells at ``place`` with the velocity ``v``."""
    out = phasor(k[:, None] * place + moment[:, None] * v)
    return out if sigma is None else out * _faded(moment, sigma).float()


def _fit(rows: Any) -> tuple[Any, Any]:
    """``(chosen (m,), F (rows, m))`` with ``rows = F @ rows[chosen]``; ``rows`` ``(rows, points)``
    complex128 on the host. As many rows are chosen as the first ``_MADE`` points need, and the error is
    the largest of any other point: above ``TOLERANCE`` every row is taken."""
    import torch

    made, unseen = rows.tensor_split([_MADE], 1)
    for tol in _CHOSEN:
        chosen, _ = skeleton(made, tol, len(rows))
        if 4 * len(chosen) > 3 * len(rows):
            break
        fit = made @ torch.linalg.pinv(made[chosen], rcond=1e-9)
        left = (fit @ unseen[chosen] - unseen).norm(dim=0)
        if float(left.max()) <= TOLERANCE * math.sqrt(len(rows)):
            return chosen, fit.to(torch.complex64)
    return torch.arange(len(rows)), torch.eye(len(rows), dtype=torch.complex64)


@dataclass(frozen=True, eq=False)
class _Tiles:
    """The cells in the ``order`` of their tiles: ``off`` ``(2, n)`` m from the middle of its own along x
    and y, ``middle`` one tensor of the used middles of each axis, and ``pieces`` ``(from, to, x tile,
    y tile)`` of at most ``most`` cells."""

    order: Any
    off: Any
    middle: tuple[Any, Any]
    pieces: list[tuple[int, int, int, int]]


def _tiles(where_m: Any, most_k: tuple[Any, Any], most: int) -> _Tiles:
    import torch

    at, middle, off = [], [], []
    for place, k in zip(where_m[:2], most_k, strict=True):
        width = _TILE / (2.0 * k).clamp_min(1e-3)
        tile = torch.floor((place - place.min()) / width)
        used, back = torch.unique(tile, return_inverse=True)
        middle.append(place.min() + (used + 0.5) * width)
        at.append(back)
        off.append(place - middle[-1][back])
    code = at[1] * len(middle[0]) + at[0]
    order = torch.argsort(code, stable=True)
    used, counts = torch.unique(code, return_counts=True)
    pieces, start = [], 0
    for own, count in torch.stack([used, counts], 1).tolist():
        y, x = divmod(own, len(middle[0]))
        for a in range(start, start + count, most):
            pieces.append((a, min(a + most, start + count), x, y))
        start += count
    return _Tiles(order, torch.stack(off)[:, order], (middle[0], middle[1]), pieces)


def _samples(
    off: Any, unit: Any, vessel: Any, values: Any, states: Sequence[Motion], speeds: Any, widest: Any,
    reach: Any,
) -> tuple[Any, ...]:  # fmt: skip
    """``(off (2, points), velocity (3, points), sigma (points,), values (k, _MADE), cells (_UNSEEN,))`` that
    stand for the cells in the fits: any place in a tile, velocity, spread and ``values`` in the ranges of
    the cells and states, as few cells or none may lie between others, first the ends of all ranges. The
    error is measured on ``cells``: for each of ``values`` those nearest to steps from its least to its most, as
    a few cells may be far from all others."""
    import torch

    speeds = torch.cat([speeds, *(torch.atleast_2d(s.speed) for s in states)])
    ends = (speeds.amin(0)[vessel], speeds.amax(0)[vessel]) if reach is None else reach
    most = [unit * v for v in (ends[0].clamp_max(0), ends[1].clamp_min(0))]
    sigma = off.new_zeros((1, off.shape[1])) if widest is None else widest[None]
    for s in states:
        sigma = sigma if s.sigma is None else torch.maximum(sigma, s.sigma[None])
    ranges = torch.cat([off.repeat(1, 2), torch.cat(most, 1), sigma.repeat(1, 2)])
    low, high = ranges.amin(1), ranges.amax(1)
    low[-1] = 0.0
    least, largest = values.amin(1), values.amax(1)
    corners = np.array(list(product((0.0, 1.0), repeat=len(ranges))))
    more = np.random.default_rng(1)
    # Every corner with the least and with the most off-resonance.
    of_values = more.integers(0, 2, (2 * len(corners), len(values))).astype(np.float64)
    of_values[:, 0] = np.repeat([0.0, 1.0], len(corners))
    corners = np.concatenate([corners, corners])
    drawn = np.random.default_rng(0).random((_MADE + _UNSEEN - len(corners), len(ranges)))
    # Closer together towards the ends, where a fit is worst.
    bend = lambda v: 0.5 - 0.5 * np.cos(np.pi * v)  # noqa: E731
    on = lambda v: torch.as_tensor(v.T, device=off.device)  # noqa: E731
    share = on(np.concatenate([corners, bend(drawn)]))
    taken = low[:, None] + (high - low)[:, None] * share
    drawn = bend(more.random((_MADE - len(corners), len(values))))
    share = on(np.concatenate([of_values, drawn]))
    made = least[:, None] + (largest - least)[:, None] * share
    return taken[:2], taken[2:5], taken[5], made, _by_value(values, least, largest)


def _by_value(values: Any, least: Any, largest: Any) -> Any:
    """The ``(_UNSEEN,)`` cells of :func:`_samples` that the error is measured on."""
    import torch

    k = len(values)
    each = -(-_UNSEEN // k)
    steps = torch.linspace(0.0, 1.0, each, dtype=values.dtype, device=values.device)
    rising, order = values.sort(dim=1)
    at = torch.searchsorted(rising, least[:, None] + (largest - least)[:, None] * steps)
    found = order.gather(1, at.clamp_max(values.shape[1] - 1))
    return found.T.flatten()[:_UNSEEN]


def _groups(pieces: list, most: int) -> Iterator[list]:
    """``pieces`` in runs of at most ``most`` cells, or of one piece."""
    held: list = []
    for piece in pieces:
        if held and piece[1] - held[0][0] > most:
            yield held
            held = []
        held.append(piece)
    yield held


def _by_beat(
    state: Beats, lines: Lines, x_rows: tuple, still: Any, where_m: Any, unit: Any, weights: Any, tiles: _Tiles,
    to_x: Any,
) -> Any:  # fmt: skip
    """:func:`summed` for the lines of ``state``, each at its own speeds. ``x_rows`` are ``k_x`` and the moments of the
    chosen samples, and the cells are in the order of ``tiles``."""
    import torch

    (kx, moment), coils = x_rows, weights.shape[1]
    out = to_x.new_zeros((len(state.lines), coils, to_x.shape[-1]))
    y, z = lines.y[lines.at_y[state.lines]], lines.z[lines.at_z[state.lines]]
    by_x: dict[int, list] = {}
    for a, b, x, _ in tiles.pieces:
        by_x.setdefault(x, []).append(torch.arange(a, b, device=kx.device))
    owns = [(x, torch.cat(parts)) for x, parts in by_x.items()]
    amount = weights[:, :, 0].T
    size = 8 * unit.shape[1] * max(len(kx) + coils, 1)
    for some in torch.arange(len(state.lines), device=kx.device).split(max(1, _BYTES // size)):
        rows, back = torch.unique(state.row[some], return_inverse=True)
        speed, held, sigma = (None if v is None else v[:, tiles.order] for v in state.cells(rows))
        # Each cell in the chosen samples (state, cell, sample), and in the middle of each line (line, cell).
        turn = kx[:, None] * tiles.off[0] + moment[:, None] * (unit[0] * speed)[:, None]
        read = phasor(turn) * still * held[:, None].float()
        ky, my, kz, mz = (v[some, None] for v in (*y.T, *z.T))
        turn = ky * where_m[1] + kz * where_m[2]
        middle = phasor(turn + (my * unit[1] + mz * unit[2]) * speed[back])
        if sigma is not None:
            read *= (-2.0 * (math.pi * moment[:, None] * sigma[:, None]).square()).exp().float()
            fade = (my.square() + mz.square()) * sigma[back].square()
            middle *= (-2.0 * math.pi**2 * fade).exp().float()
        read = read.mT
        with exact_products(to_x):
            for x, own in owns:
                left = middle[:, None, own] * amount[:, own]
                out[some] += torch.bmm(left, read[:, own][back]) @ to_x[x]
    return out


def summed(
    lines: Lines, kx: Any, gained: Any, where_m: Any, unit: Any, vessel: Any, weights: Any,
    at_rest: AtRest, states: Sequence[Motion], speeds: Any, widest: Any = None,
    reach: Any = None,
) -> Iterator[Any]:  # fmt: skip
    """For each of ``states`` the k-space ``(line, coil, sample)`` of the cells in its lines.

    ``kx`` ``(sample,)`` cycles/m and ``gained`` ``(sample,)`` cycles s/m, the first moment along x since
    the middle sample, are those of every line. ``where_m`` is ``(3, n)``, ``unit`` ``(3, n)`` the
    velocity over the speed of the ``vessel`` ``(n,)``, ``weights`` ``(coil, n)``. The fits hold for the ``speeds`` ``(some, vessel)``
    and the largest spread ``widest`` ``(n,)`` too, and for the least and the most
    speeds ``reach`` ``(2, n)`` of cells that have their own: with those of a whole beat a state has the same sum alone and among others."""
    import torch

    tiles = _tiles(where_m, (kx.abs().max(), lines.y[:, 0].abs().max()), 1 << 14)
    order, (off_x, off_y) = tiles.order, tiles.off
    unit, vessel = unit[:, order], vessel[order]
    reach = None if reach is None else reach[:, order]
    weights, moment = weights[:, order].T[:, :, None], gained + lines.mx

    off, v, sigma, made, cells = _samples(
        tiles.off, unit, vessel, at_rest.values, states, speeds, widest, reach
    )
    exact = lambda t: torch.polar(torch.ones_like(t), -2.0 * math.pi * t)  # noqa: E731
    of_y = exact(lines.y[:, :1] * off[1] + lines.y[:, 1:] * v[1]) * _faded(lines.y[:, 1], sigma)
    of_x = exact(kx[:, None] * off[0] + moment[:, None] * v[0]) * _faded(moment, sigma)
    every = torch.arange(len(kx), device=kx.device)
    rest = torch.cat([at_rest.of(made), at_rest.along(every, cells, True)], 1)
    of_x *= rest / rest.abs().square().mean(0).sqrt().clamp_min(1e-300)
    host = torch.cat([of_y, of_x]).cpu()
    fits = [_fit(rows) for rows in host.split([len(lines.y), len(kx)])]
    (at_y, fit_y), (at_x, fit_x) = ([v.to(kx.device) for v in fit] for fit in fits)
    # (tile, chosen, sample) and (line, tile * chosen)
    to_x = fit_x.T * phasor(tiles.middle[0][:, None] * kx)[:, None]
    to_y = (fit_y[:, None] * phasor(lines.y[:, :1] * tiles.middle[1])[..., None]).flatten(1)

    still, coils, nz = at_rest.along(at_x, order, False), weights.shape[1], len(lines.z)
    for state in states:
        if isinstance(state, Beats):
            at = (kx[at_x], moment[at_x])
            yield _by_beat(state, lines, at, still, where_m[:, order], unit, weights, tiles, to_x)
            continue
        v = unit * (state.speed[vessel] if state.each is None else state.each[order])
        sigma = None if state.sigma is None else state.sigma[order]
        read = still * _factors(kx[at_x], off_x, moment[at_x], v[0], sigma)
        read = (read * state.held[order]).T[:, None]
        # A state of few lines is summed at these, any other at the chosen rows of every tile.
        few = state.lines is not None and len(state.lines) < len(at_y) * nz
        if few:
            y, z = lines.y[lines.at_y[state.lines]], lines.z[lines.at_z[state.lines]]
            out = to_x.new_zeros((1, len(y) * coils, len(kx)))
        else:
            y, z = lines.y[at_y], lines.z
            out = to_x.new_zeros((len(tiles.middle[1]), len(y) * nz * coils, len(kx)))
        with exact_products(to_x):
            for group in _groups(tiles.pieces, max(1, _BYTES * coils // (8 * out.shape[1]))):
                own = slice(group[0][0], group[-1][1])
                spread = None if sigma is None else sigma[own]
                place = where_m[1, order[own]] if few else off_y[own]
                rows = _factors(y[:, 0], place, y[:, 1], v[1, own], spread)
                more = _factors(z[:, 0], where_m[2, order[own]], z[:, 1], v[2, own], spread)
                rows = rows * more if few else (rows[:, None] * more).flatten(0, 1)
                cells = (read[own] * weights[own]).flatten(1)
                for a, b, at_tile_x, at_tile_y in group:
                    part = (
                        rows[:, a - own.start : b - own.start]
                        @ cells[a - own.start : b - own.start]
                    )
                    out[0 if few else at_tile_y] += part.view(-1, len(at_x)) @ to_x[at_tile_x]
        if few:
            yield out[0].view(-1, coils, len(kx))
            continue
        # (tile * chosen, z row * coil * sample)
        with exact_products(to_y):
            full = to_y @ out.view(to_y.shape[1], -1)
        pick = lines.at_y * nz + lines.at_z
        full = full.view(-1, coils, len(kx))
        yield full[pick if state.lines is None else pick[state.lines]]


def by_line(
    seen: Callable[[Any], Any], moments: Any, gained: Any, unit: Any, vessel: Any, weights: Any,
    states: list[Motion], totals: list, base: float = 1.0,
) -> None:  # fmt: skip
    """Where lines are read differently: into the ``(line, coil, sample)`` of ``totals`` the sum over the
    cells as each of ``states`` moves them less ``base`` times that at rest, line by line. ``seen(lines)`` ``(line,
    sample, n)`` are the cells at rest, ``moments`` ``(line, 3)`` those of the middle samples and
    ``gained`` ``(line, sample, 3)`` what the others have more."""
    import torch

    count, nx, _ = gained.shape
    size = 24 * unit.shape[1] * nx
    for lines in torch.arange(count, device=unit.device).split(max(1, 2 * _BYTES // size)):
        at_rest = seen(lines).transpose(1, 2)
        lean = moments[lines] @ unit
        for state, total in zip(states, totals, strict=True):
            some = slice(None)
            if state.lines is not None:
                some = torch.nonzero(torch.isin(lines, state.lines))[:, 0]
            own, speed = lines[some], state.of(vessel)
            moved = phasor(lean[some] * speed) * state.held
            still = at_rest[some]
            turned = still * (phasor(gained[own] @ (unit * speed)).transpose(1, 2) - 1.0)
            if state.sigma is not None:
                every = moments[own][:, None] + gained[own]
                fade = _faded(every.square().sum(-1).sqrt().flatten(), state.sigma)
                turned = (still + turned) * fade.float().unflatten(0, every.shape[:2]).mT - still
            with exact_products(weights):
                total[own] = torch.bmm((moved - base)[:, None] * weights, still)
                total[own] += torch.bmm(moved[:, None] * weights, turned)
