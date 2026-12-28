"""One slice in several states as a running scan sees it (``scanner_running``): its cells, each pair of a place
and a material once, its bins through the slice, and which coherences of a repetition the samples reach."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import scanner_errors
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.scanner_steady import Repetition, coherences, repetition
from spectramr_io.sequence_entries import noise_levels

__all__ = ["SliceStates", "Term", "nodes", "wave"]

#: Coherences that together hold less than this of the strongest one are left out.
_FAINT = 3e-4
#: Below this field concomitant fields with B0 across the bore put a balanced line off by more than 0.01: 0.086 at
#: 64 mT, 0.024 at 0.3 T, 0.006 at 0.55 T with 96 lines.
_LOW_FIELD_T = 0.5
#: With B0 along the bore, the same for a slice further than this from the isocentre: at 64 mT 0.004 at 20 mm, 0.032 at
#: 50 mm and 0.068 at 80 mm.
_NEAR_MM = 20.0


@dataclass(frozen=True)
class Term:
    """Coherence ``order`` as the samples see it: its ``share`` per slice bin, the ``samples`` and
    ``lines`` for which it lies within a cell's response, and its phase per line."""

    order: int
    share: Any
    samples: Any
    lines: Any
    phase: Any


class SliceStates:
    """The states' cells, each pair of a place and a material once, and what the readouts share."""

    def __init__(
        self, seq: Any, states: Sequence[Any], scanner: Any, matrix: tuple[int, int],
        threads: int | None, ordered: bool = False, offset_mm: float = 0.0,
    ) -> None:  # fmt: skip
        import torch

        from spectramr_io.scanner_fields import positions
        from spectramr_io.scanner_twin import _spread
        from spectramr_io.scanner_volume import _coils, _layered

        if not math.isfinite(offset_mm):
            raise ValueError(f"offset_mm must be finite, got {offset_mm}")
        #: Of the slice along z from the isocentre, m.
        self.offset = float(offset_mm) * 1e-3
        errors = scanner.errors or scanner_errors.ScannerErrors()
        first, bend = states[0], errors.gradient_nonlinearity
        #: Whether a cell is encoded elsewhere than on the grid, or by more than its place.
        self.bent = bool(
            scanner.concomitant or any(a for a, _ in errors.eddy)
            or (bend is not None and not bend.linear())
        )  # fmt: skip
        self.rep = rep = _served(seq, first, scanner, errors)
        if not ordered:
            _forgets(rep, scanner, errors, float(offset_mm))
        self.device, self.shape = first.pd.device, tuple(first.pd.shape)
        on = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=self.device)  # noqa: E731
        self.on, (ny, nx) = on, matrix
        shape = (1, *self.shape)
        self.coils = _coils(scanner, first, shape, matrix, threads)[:, 0]
        self.os = self.shape[1] // nx
        b0, b1 = (_layered(n, getattr(scanner, n), shape, self.device).flatten()
                  for n in ("b0_hz", "b1_scale"))  # fmt: skip
        #: B0 in Hz and the scale of B1 of every cell of the grid.
        self.fields = (b0, b1)
        spread = _spread(scanner, first.pd, 1)
        layers = [scanner_errors.as_played(m, errors.fat_suppression) for m in states]
        kept = [torch.stack([getattr(m, n) for m in layers]).flatten(1) for n in
                ("t1_ms", "t2_ms", "pd", "ppm")]  # fmt: skip
        held = kept[2] != 0
        state, place = held.nonzero(as_tuple=True)
        rows = torch.stack([v[state, place].double() for v in kept])
        bad = torch.stack([(~rows.isfinite()).any(), (rows[2] < 0).any(), (rows[:2] <= 0).any()])
        if bool(bad.any()):
            raise ValueError("play: a cell holds a non-finite or negative value of its tissue")
        kinds, of = torch.unique(rows, dim=1, return_inverse=True)
        pair, back = torch.unique(place * kinds.shape[1] + of, return_inverse=True)
        self.place, kind = pair // kinds.shape[1], pair % kinds.shape[1]
        t1, t2, self.pd, ppm = kinds[:, kind]
        self.t1, self.t2 = t1 * 1e-3, t2 * 1e-3
        self.hz = ppm * GAMMA_MHZ_T * float(first.field_t) + b0[self.place].double()
        self.b1 = b1[self.place].double()
        self.spread = None if spread is None else spread.reshape(3, -1)[:, self.place].double()
        counts = torch.bincount(state, minlength=len(states)).tolist()
        self.members = back.split(counts)

        fov = tuple(float(v) for v in first.fov_mm)
        where = positions(self.shape, matrix, fov, device=self.device) * 1e-3
        self.y, self.x = where[1, :, 0], where[0, 0]
        q = on(rep.q)
        self.turned = (
            q[0] * self.x[self.place % self.shape[1]] + q[1] * self.y[self.place // self.shape[1]]
        )
        self.kx, self.ky = on(rep.k[0, :, 0]), on(rep.k[:, rep.k.shape[1] // 2, 1])
        self.t = on(rep.t_s)
        self.cell = [fov[1] * 1e-3 / self.shape[1], fov[0] * 1e-3 / self.shape[0]]
        self._bins(seq, first, errors)
        extent = (fov[1], fov[0], self.layer * 1e3)
        self.flat = rep.balanced(extent)
        self.scale = complex(math.cos(rep.receive), math.sin(rep.receive)) / (
            self.os * self.os * math.sqrt(ny * nx)
        )
        grid = {"matrix": matrix, "fov_mm": fov, "field_t": float(first.field_t)}
        self.noise_std = float(noise_levels([rep.dwell_s], {
            **grid, "slice_mm": float(first.slice_mm), "snr0": scanner.snr0_at_3t,
            "noise_crossover_t": float(scanner.noise_crossover_t),
        })[0])  # fmt: skip

    def _bins(self, seq: Any, maps: Any, errors: Any) -> None:
        """The slice as layers of thickness ``layer`` m at ``z`` with their flip angles per pulse."""
        n = 1 if errors.slice_profile == "uniform" else errors.slice_bins
        width = float(maps.slice_mm) * (1.0 if n == 1 else errors.slice_extent)
        self.layer = width / n * 1e-3
        z = (np.arange(n) + 0.5) * width / n - 0.5 * width
        flips = np.ones((n, self.rep.pulse + 1))
        self.weight = 1.0
        if errors.slice_profile != "uniform":
            flips = scanner_errors.profile_scales(seq, errors.slice_profile, z)
            flips = flips[:, : self.rep.pulse + 1]
            keep = (np.abs(flips) > 1e-4).any(1)
            z, flips, self.weight = z[keep], flips[keep], width / n / float(maps.slice_mm)
        self.z, self.flips = z * 1e-3, flips

    def share(self, order: int) -> Any:
        """``(bin,)``: what a readout takes of coherence ``order`` of each bin of the slice."""
        kz = float(self.rep.k[0, 0, 2]) + order * float(self.rep.q[2])
        size = self.weight * np.sinc(kz * self.layer)
        return size * np.exp(-2j * math.pi * kz * self.z)

    def seen(self, orders: np.ndarray) -> np.ndarray:
        """Which of the coherences ``orders`` a sample sees; of hundreds in a repetition, a few."""
        out = np.full(len(orders), True)
        for k, q, cell in zip((self.kx, self.ky), self.rep.q, self.cell, strict=False):
            off = np.abs((k.cpu().numpy() + orders[:, None] * float(q)) * cell)
            out &= (off <= 0.5 * (1 + 1e-9)).any(1)
        return out

    def held(self, t1: Any, t2: Any, b1: Any) -> tuple[list[Term], Any]:
        """The coherences that the samples see and ``(term, bin, kind)`` complex128, what each kind has of them."""
        import torch

        each = [
            coherences(self.rep, t1, t2, self.rep.flip * float(v) * b1, self.seen)
            for v in self.flips[:, -1]
        ]
        orders, amps = each[0][0].tolist(), torch.stack([a for _, a in each], 1)
        terms = self.terms(amps.abs().amax(2).cpu().numpy(), orders)
        return terms, amps[[orders.index(v.order) for v in terms]]

    def terms(self, size: Any, orders: Any) -> list[Term]:
        """The coherences ``orders``, of which a kind of matter holds ``size`` ``(order, bin)`` at most,
        whose signal is not negligible."""
        out, bound = [], []
        for order, most in zip(orders, size, strict=True):
            sees = [
                ((k + order * float(q)) * cell).abs() <= 0.5 * (1 + 1e-9)
                for k, q, cell in zip((self.kx, self.ky), self.rep.q, self.cell, strict=False)
            ]
            share = self.share(order)
            line = np.arange(len(self.ky))
            turns = order * (self.rep.turn + line * float(self.rep.step))
            phase = self.on(-2 * math.pi * (turns - np.round(turns)))
            out.append(Term(order, self.on(share.real) + 1j * self.on(share.imag), *sees, phase))
            bound.append(float((np.abs(share) * most).sum()))
        order = np.argsort(bound)
        left = _FAINT * max(bound)
        weak = {int(i) for i, total in zip(order, np.cumsum(np.asarray(bound)[order]), strict=True)
                if total < left}  # fmt: skip
        return [v for i, v in enumerate(out) if i not in weak]

    def kinds(self) -> tuple[Any, Any, Any, Any]:
        """T1, T2 (s) and B1 of every distinct material, and which one each cell is."""
        import torch

        rows, of = torch.unique(
            torch.stack([self.t1, self.t2, self.b1]), dim=1, return_inverse=True
        )
        return *rows, of

    def waved(self, order: int) -> Any:
        """What the precession and the moment of ``order`` repetitions make of each cell."""
        import torch

        turns = order * (self.hz * self.rep.tr_s + self.turned)
        return torch.polar(torch.ones_like(turns), -2 * math.pi * (turns - turns.round()))

    def blurred(self, order: int, times: Any) -> Any:
        """``(time, cell)``: what the spread of the field within a voxel leaves of ``order``."""
        import torch

        total = order * self.rep.tr_s + times
        return torch.sinc(self.spread * total[:, None, None]).prod(1)


def _served(seq: Any, maps: Any, scanner: Any, errors: Any) -> Repetition:
    if errors.motion is not None:
        raise ValueError("steady state: motion of the scanner's own is not in it")
    if float(scanner.field_t) != float(maps.field_t):
        raise ValueError(
            f"play: scanner.field_t {scanner.field_t} is not maps.field_t {maps.field_t}"
        )
    delay = [float(v) * 1e-6 for v in errors.gradient_delay_us]
    rep = repetition(seq, maps.field_t, (delay[0], delay[1], delay[2]))
    if (
        np.abs(rep.k[:, :, 0] - rep.k[0, :, 0]).max() > 1e-3
        or np.ptp(rep.k[..., 1], 1).max() > 1e-3
    ):
        raise ValueError("steady state: each readout must be a line along x")
    return rep


def _forgets(rep: Repetition, scanner: Any, errors: Any, offset_mm: float) -> None:
    """Refuse a scan whose lines remember more of the lines before than a line repeated for ever does."""
    if any(a for a, _ in errors.eddy) and rep.step == 0 and not rep.spoiled:
        raise ValueError(
            "steady state: without RF spoiling the magnetisation remembers the eddy currents of the lines "
            "before, which are others after every jump; acquire_cine(method='stepped') plays the lines in their "
            "order, scanner_twin.play one state of the patient"
        )
    aside = "with B0 across the bore" if scanner.b0_axis != "z" else None
    if aside is None and abs(offset_mm) > _NEAR_MM:
        aside = f"with the slice {offset_mm:g} mm off the isocentre"
    low = scanner.concomitant and aside and scanner.field_t < _LOW_FIELD_T
    if low and rep.step == 0 and not rep.spoiled:
        raise ValueError(
            f"steady state: a balanced sequence at {scanner.field_t:g} T {aside} remembers the "
            "concomitant phase of the lines before, which differs from line to line; "
            "acquire_cine(method='stepped') plays the lines in their order, scanner_twin.play one state of "
            "the patient"
        )


def nodes(times: Any, hz: float, close: float | None = None) -> tuple[Any, Any]:
    """``(times (K,), weights (K, sample))`` that interpolate what turns at up to ``hz`` over ``times``, by as few
    as leave an error of ``close``, or by enough for any."""
    import torch

    low, high = times[0], times[-1]
    turn = math.pi * hz * float(high - low)
    n = math.ceil(8 + 2.5 * turn)
    if close is not None:
        # The remainder of the interpolation at Chebyshev nodes.
        n = next((k for k in range(2, n) if 2 * (turn / 2) ** k / math.factorial(k) < close), n)
    at = torch.cos((torch.arange(n, dtype=times.dtype, device=times.device) + 0.5) * math.pi / n)
    off = (2 * times - low - high) / (high - low).clamp_min(1e-12)
    # Lagrange polynomials on Chebyshev nodes, by their series.
    k = torch.arange(n, dtype=times.dtype, device=times.device)
    series = torch.cos(k[:, None] * torch.arccos(off.clamp(-1, 1)))
    basis = torch.cos(k[:, None] * torch.arccos(at)) * (2.0 - (k == 0).double())[:, None] / n
    return 0.5 * (low + high + at * (high - low)), basis.T @ series


def wave(k: Any, at: Any) -> Any:
    """``exp(-2 pi i k at)`` ``(k, at)`` complex64."""
    import torch

    turns = k[:, None] * at
    angle = (-2 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)
