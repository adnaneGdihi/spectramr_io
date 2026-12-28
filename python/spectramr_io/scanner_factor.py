"""What each readout of a closed-form scan sees of a cell besides the phase linear in its position.

The sample of line ``j`` at time ``s`` is ``sum_r F(j, s; r) exp(-2 pi i k(j, s) . p_j(r))``. The
sum is a non-uniform Fourier transform once ``F`` is a short sum of products
``T(j, s; n) F(line_n, sample_n; r)``: the skeleton rows ``n`` are samples of the scan itself, taken
greedily, and ``T`` fits every other sample to them on a few cells. The rank follows from the wanted
error, so one mechanism serves off-resonance, decay, moving coils, bent gradients and concomitant
fields together, and the error is measured rather than assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.dispatch import exact_products

__all__ = ["Cells", "Factor", "skeleton"]

#: Gradient nodes whose concomitant fields are summed at once.
_NODES = 16


@dataclass(frozen=True)
class Cells:
    """The occupied cells, or some of them, at rest: ``where`` ``(3, n)`` metres float64, the maps
    the factor reads, and ``tissue`` ``(m, n)``, what their amplitude follows from."""

    where: Any
    t2_s: Any
    ppm_hz: Any
    t2_prime_s: Any
    amplitude: Any
    b0_hz: Any
    tissue: Any

    def take(self, index: Any) -> Cells:
        values = (getattr(self, name) for name in self.__dataclass_fields__)
        return Cells(*(None if v is None else v[..., index] for v in values))


def concomitant_hz(g: Any, r: Any, larmor_hz: float, axis: int) -> Any:
    """``gamma (|B| - B0 - G.r)`` for gradients ``g`` ``(..., 3)`` Hz/m at ``r`` ``(..., 3, n)`` m:
    ``kernels/sequence/field.rs``, not expanded in ``1 / B0``. Returns ``(..., n)``."""
    along = larmor_hz + (g[..., None] * r).sum(-2)
    across = 0.0
    for p in range(3):
        if p != axis:
            part = g[..., p, None] * r[..., axis, :] - 0.5 * g[..., axis, None] * r[..., p, :]
            across = across + part * part
    size = (along * along + across).sqrt()
    return (across / (size + along)).where(along > 0, size - along)


class Factor:
    """``F`` of a scan. ``k`` ``(line, sample, 3)`` cycles/m as played; ``poses`` is ``None`` or
    ``(R (P, 3, 3), d (P, 3) m, pose of each line, fields(where, cells) -> (b0, amplitude, coils))``;
    ``bend(where)`` the displacement of a nonlinear gradient (m); ``maxwell`` the dict of
    ``sequence_lines`` with ``larmor_hz`` and ``axis``. With ``trains(lines, where, tissue, b1)``, the complex echoes
    ``(line, n)``, the amplitude of a cell is its transmit scale."""

    def __init__(
        self, k: Any, t_s: Any, dephasing_s: Any, *, poses: Any, bend: Any, maxwell: Any,
        trains: Any = None,
    ) -> None:  # fmt: skip
        self.k, self.t_s, self.dephasing_s = k, t_s, dephasing_s
        self.poses, self.bend, self.maxwell, self.trains = poses, bend, maxwell, trains

    def at(
        self, lines: Any, samples: Any, cells: Cells, *, exact: bool = False, apart: bool = False
    ) -> Any:
        """``(line, sample, coil, n)`` complex64, or complex128 if ``exact``, without the coils (one of
        them) of a patient whose coils do not move: they are the same in every row. ``apart``, of one that
        moves, gives ``(line, sample, n)`` and the coils ``(line, coil, n)``."""
        import torch

        where, b0, amplitude, coils = cells.where, cells.b0_hz, cells.amplitude, None
        if self.poses is not None:
            rot, shift, of_line, fields = self.poses
            pose = of_line[lines]
            where = rot[pose] @ where + shift[pose][:, :, None]
            b0, amplitude, coils = fields(where, cells)
        t, tau = self.t_s[samples], self.dephasing_s[samples]
        rate = t[:, None] / cells.t2_s
        if cells.t2_prime_s is not None:
            rate = rate + tau.abs()[:, None] / cells.t2_prime_s
        # (line or 1, sample, n) turns.
        turns = (b0 + cells.ppm_hz).unsqueeze(-2) * tau[:, None]
        if turns.ndim == 2:
            turns = turns[None]
        if self.bend is not None:
            d = self.bend(where)  # (3, n) or (line, 3, n)
            turns = turns + self.k[lines][:, samples] @ d.double()
        if self.maxwell is not None:
            turns = turns + self._maxwell(lines, samples, where)
        turns = turns.expand(len(lines), -1, -1)
        size, angle = torch.exp(-rate), -2.0 * math.pi * (turns - turns.round())
        if not exact:
            size, angle = size.float(), angle.float()
        if self.trains is None:
            size = size * (amplitude if amplitude.ndim == 1 else amplitude[:, None])
        out = torch.polar(size.expand_as(angle).contiguous(), angle)
        if self.trains is not None:
            out = out * self.trains(lines, where, cells.tissue, amplitude)[:, None].to(out.dtype)
        if apart:
            return out, coils
        return out[:, :, None] if coils is None else out[:, :, None] * coils[:, None]

    def _maxwell(self, lines: Any, samples: Any, where: Any) -> Any:
        """Turns ``(line, sample, n)`` of the concomitant field since the excitation."""
        import torch

        m = self.maxwell
        nodes, runs = m["nodes"][lines], m["run_of_sample"][samples]
        r = where.expand(len(lines), 3, -1)[:, None]
        hz = lambda g, r: concomitant_hz(g, r, m["larmor_hz"], m["axis"])  # noqa: E731
        used, at = torch.unique(runs, return_inverse=True)
        before = m["before"][lines][:, used]
        total = r.new_zeros((len(lines), len(used), r.shape[-1]))
        for start in range(0, nodes.shape[1], _NODES):
            part = nodes[:, start : start + _NODES]
            order = torch.arange(start, start + part.shape[1], device=part.device)
            on = (order < before[:, :, None]) * part[:, None, :, 0]
            total += on @ hz(part[..., 1:], r)
        held = hz(m["grad"][lines][:, used], r)
        since = self.t_s[samples][None, :] - m["mid_s"][lines][:, runs]
        return total[:, at] + held[:, at] * since[:, :, None]


def skeleton(rows: Any, tol: float, most: int) -> tuple[Any, float]:
    """The rows of ``rows`` ``(m, n)`` that span the others to a relative Frobenius error ``tol``,
    greedily by what the ones before leave, and the error reached with at most ``most`` of them.
    Rows in complex128 stay as they are and only their sizes are followed, several times faster."""
    import torch

    if rows.dtype == torch.complex128:
        return _followed(rows, tol, most)
    left = rows.clone()
    size = left.abs().square().sum(1)
    total = size.sum().clamp_min(1e-38)
    picked, errors = [], []
    for i in range(min(most, *rows.shape)):
        best = size.argmax()
        q = left[best]
        for _ in range(2):  # the second pass takes out what rounding left of the earlier rows
            q = q / q.norm().clamp_min(1e-30)
            with exact_products(left):
                left = left - torch.outer(left @ q.conj(), q)
        picked.append(best)
        size = left.abs().square().sum(1)
        errors.append((size.sum() / total).sqrt())
        if i % 8 == 7 and float(errors[-1]) < tol:
            break
    return _reached(picked, errors, tol)


def _followed(rows: Any, tol: float, most: int) -> tuple[Any, float]:
    """``skeleton`` by the sizes of what is left: rounding leaves them right to ``1e-16`` of all."""

    square = lambda v: v.real.square() + v.imag.square()  # noqa: E731
    size = square(rows).sum(1)
    total = size.sum().clamp_min(1e-300)
    most = min(most, *rows.shape)
    basis = rows.new_zeros((most, rows.shape[1]))
    picked, errors = [], []
    for i in range(most):
        best = size.argmax()
        q = rows[best]
        for _ in range(2):
            q = q - (basis[:i].conj() @ q) @ basis[:i]
        basis[i] = q / q.norm().clamp_min(1e-150)
        picked.append(best)
        size = (size - square(rows @ basis[i].conj())).clamp_min(0.0)
        errors.append((size.sum() / total).sqrt())
        if i % 8 == 7 and float(errors[-1]) < tol:
            break
    return _reached(picked, errors, tol)


def _reached(picked: list[Any], errors: list[Any], tol: float) -> tuple[Any, float]:
    import torch

    reached = torch.stack(errors).tolist()
    count = next((i + 1 for i, e in enumerate(reached) if e < tol), len(reached))
    return torch.stack(picked[:count]), reached[count - 1]
