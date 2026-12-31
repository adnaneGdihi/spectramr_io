"""The echoes of a CPMG train on a scanner with late or decaying gradients or a patient who moves between the trains, for
``scanner_lines``. SIMULATED.

With such gradients the moment between two refocusing pulses is no longer twice that after the excitation, so the echo of
each pathway has a phase of its own that depends on the place of the cell and on the shot. Here every cell has its own
phase graph for every shot. The rest of a moment only turns the cell: it does not dephase it, nor add diffusion weighting.
Every shot is taken at the steady state that it alone would reach. ``play_volume`` has neither simplification.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept, frozen
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_line_terms import active_terms
from spectramr_io.scanner_sequence import refuse

__all__ = ["Trains", "check_train_errors"]

#: The errors of a scanner that the closed form of a fast spin echo takes.
SERVED = ("gradient_delay_us", "eddy", "motion")
_PLAYED = Kept(4)


def check_train_errors(scanner: Any) -> None:
    """Raise for what the closed form of a fast spin echo leaves out."""
    errors = scanner.errors or ScannerErrors()
    if names := active_terms(errors):
        raise ValueError(
            f"closed form: a fast spin echo takes no {', '.join(names)}, nor does play; take it off"
        )
    wrong = [n for n in errors.beyond_scan() if n not in SERVED]
    wrong += ["concomitant"] if scanner.concomitant else []
    if wrong:
        raise refuse(f"a fast spin echo takes no {', '.join(wrong)}")


class Trains:
    """The trains of ``a`` (``read_echo_train``) as ``errors`` play them on the device of ``on``. ``k`` is
    ``(line, sample, 3)`` cycles/m from the echo's own order."""

    def __init__(
        self, seq: Any, a: dict, errors: Any, field_t: float, adc_known: bool, on: Any
    ) -> None:
        given = (
            float(field_t),
            [v * 1e-6 for v in errors.gradient_delay_us],
            [(v, t * 1e-3) for v, t in errors.eddy if v],
        )
        q, reads = _PLAYED.of(seq.native, frozen(given), lambda: _moments(seq.native, *given))
        first = q[a["pulses"][:, 0]]  # (shot, 3)
        self.a, self.known = a, adc_known
        self.k = on(reads[a["readouts"]] - first[a["shot"]][:, None])
        # What the period after each refocusing pulse has beyond two orders; the last one is crushed.
        rest = q[a["pulses"][:, 1:]] - 2.0 * first[:, None]
        if a["restore"] is not None:  # half a period, up to the pulse at its echo
            rest[:, -1] += first
        self.rest = on(rest)
        self.shot, self.echo = on(a["shot"]).long(), on(np.asarray(a["echo"])).long()
        self._last: tuple[Any, ...] = (None, None, None)

    def __call__(self, lines: Any, where: Any, tissue: Any, b1: Any) -> Any:
        """``(line, n)`` complex128: the echo that each of ``lines`` reads of cells at ``where`` ``(3, n)`` or
        ``(line, 3, n)`` m in the scanner, ``b1`` ``(n,)`` or ``(line, n)``. The echoes of the last shot asked
        for by one line are kept: ask line by line in the order of the shots."""
        import torch

        # Lines of one shot share their graph, as they share the pose.
        shots, at = torch.unique(self.shot[lines], return_inverse=True)
        one = torch.zeros(len(shots), dtype=torch.long, device=at.device)
        one[at] = torch.arange(len(at), device=at.device)
        place = where if where.ndim == 2 else where[one]
        b1 = b1 if b1.ndim == 1 else b1[one]
        alone = int(shots[0]) if len(lines) == 1 else None
        if alone is None or self._last[0] != alone or self._last[1] is not tissue:
            self._last = alone, tissue, self._echoes(shots, place, tissue, b1)
        return self._last[2][self.echo[lines], at]

    def _echoes(self, shots: Any, place: Any, tissue: Any, b1: Any) -> Any:
        """``(echo, shot, n)`` complex128 of ``shots``, with ``place`` and ``b1`` for each of them or for all."""
        import torch

        a, rad = self.a, math.pi / 180.0
        t1, t2, pd, adc, excite, refocus = tissue
        t1, t2 = t1 * 1e-3, t2 * 1e-3
        turns = (self.rest[shots][..., None] * place.unsqueeze(-3)).sum(-2)  # (shot, echo, n)
        turn = torch.polar(torch.ones_like(turns), -2.0 * math.pi * turns)
        scale = (b1 * rad).expand(len(shots), -1)
        echoes, z = _graph(
            a["flip"] * scale * excite, [r * scale * refocus for r in a["refocus"]], turn,
            torch.exp(-0.5 * a["esp"] / t1), torch.exp(-0.5 * a["esp"] / t2),
            None if a["restore"] is None else a["restore"] * scale * excite,
        )  # fmt: skip
        lift, keep = torch.zeros_like(t1), torch.ones_like(scale)
        if a["inversion"] is not None:
            left = torch.exp(-a["ti"] / t1)
            lift, keep = 1.0 - left, torch.cos(a["inversion"] * scale) * left
        rest = torch.exp(-(a["tr"] - a["ti"] - len(a["refocus"]) * a["esp"]) / t1)
        dz = z[1] - z[0]
        m = (1.0 - rest * (1.0 - z[0] - dz * lift)) / (1.0 - rest * dz * keep)
        out = echoes[: len(a["b_echo"])] * (lift + keep * m) * pd
        if self.known and a["b"] > 0:
            out = out * torch.exp(-t1.new_tensor(a["b_echo"])[:, None, None] * adc)
        return out


def _moments(native: Any, *given: Any) -> tuple[np.ndarray, np.ndarray]:
    """The moments of all periods ``(p, 3)`` and readouts ``(r, sample, 3)``."""
    periods, reads = _native.sequence_periods(native, *given)
    return np.array([p["q"] for p in periods]), np.stack([r["q"] for r in reads])


def _graph(
    angle: Any, refocus: list[Any], turn: Any, e1: Any, e2: Any, back: Any = None
) -> tuple[Any, Any]:
    """The echoes ``(echo, shot, n)`` complex per unit ``Mz`` before the excitation ``angle`` ``(shot, n)``, and ``Mz``
    at the end of the train, ``(2, shot, n)``, from ``Mz`` of 0 and of 1. ``turn`` ``(shot, echo, n)`` is what each
    refocusing interval adds to the phase. The refocusing axis is x and the excitation puts ``Mz`` on it.

    Odd orders at the pulses come from the excitation, even ones from what is longitudinal after it: only the
    first reach an echo and only the second ``Mz`` at the end, so both are followed at once. ``back`` is the
    angle of a pulse that turns the last echo to z.
    """
    import torch

    count = len(refocus)
    plus = turn.new_zeros((count + 2, 3, *angle.shape))
    minus, z = plus.clone(), plus.clone()
    # Three starts: the transverse part alone, and the longitudinal one from Mz of 0 and of 1.
    plus[0, 0] = torch.sin(angle)
    z[0, 2] = torch.cos(angle)

    def half() -> None:
        nonlocal plus, minus, z
        plus, minus, z = plus * e2, minus * e2, z * e1
        z[0, 1:] += 1.0 - e1
        minus = torch.cat([minus[1:], torch.zeros_like(minus[:1])])
        plus = torch.cat([minus[:1].conj(), plus[:-1]])

    echoes = []
    for i, a in enumerate(refocus):
        half()
        cos2, sin2 = torch.cos(0.5 * a) ** 2, torch.sin(0.5 * a) ** 2
        sin, cos = 1j * torch.sin(a), torch.cos(a)
        plus, minus, z = (
            cos2 * plus + sin2 * minus - sin * z,
            sin2 * plus + cos2 * minus + sin * z,
            0.5 * sin * (minus - plus) + cos * z,
        )
        echoes.append(minus[1, 0].conj() * e2)
        half()
        plus, minus = plus * turn[:, i], minus * turn[:, i].conj()
    end = z[0, 1:].real
    if back is not None:
        end = torch.cos(back) * end
        end[1] += torch.sin(back) * plus[0, 0].real
    return torch.stack(echoes), end
