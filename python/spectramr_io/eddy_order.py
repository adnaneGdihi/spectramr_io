"""Eddy currents along the order in which the lines of several files are really played. SIMULATED.

Each velocity encoding of a phase contrast scan is a file, and a play of it alone gives every line the eddy currents of the
lines before it in that file. A scanner that plays the encodings in turn has others there: those of the other encodings.
A lag decays as ``exp(-t / tau)`` and adds up, so what a line has more or less than in its file is one number for each
time constant and axis, the difference of the lags at its excitation (:class:`Carried`), and the moments of
that part are known in closed form.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from itertools import accumulate
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_line_terms import active_terms
from spectramr_io.sequence_read import read_roles

__all__ = [
    "CarriedErrors", "LineErrors", "carried_gradients", "carried_k", "carried_moments", "for_lines", "in_turn", "with_carried",
]  # fmt: skip


@dataclass(frozen=True)
class CarriedErrors(ScannerErrors):
    """``ScannerErrors`` of one file whose readouts have ``carried`` ``(readout, term, 3)`` Hz/m more of the lag of each
    eddy current at their excitation than the file alone gives them."""

    carried: Any = None


@dataclass(frozen=True)
class LineErrors(ScannerErrors):
    """``ScannerErrors`` in the hands of ``scanner_lines``, which plays the terms of ``scanner_line_terms``."""

    def refuse_line_terms(self) -> None:
        """Nothing: they are served."""


def for_lines(scanner: Any) -> Any:
    """``scanner`` for ``scan_volume``, which serves the terms of ``scanner_line_terms``."""
    errors = scanner.errors
    if errors is None or not active_terms(errors):
        return scanner
    return replace(scanner, errors=LineErrors(**{f.name: getattr(errors, f.name) for f in fields(errors)}))


def with_carried(errors: ScannerErrors, carried: np.ndarray) -> CarriedErrors:
    return CarriedErrors(**{f.name: getattr(errors, f.name) for f in fields(errors)}, carried=carried)


def _terms(errors: Any) -> tuple[np.ndarray, np.ndarray]:
    """The amplitude and the time constant in s of every eddy current."""
    return np.array([(a, t * 1e-3) for a, t in errors.eddy if a]).reshape(-1, 2).T


def _more(errors: Any, lines: np.ndarray, of_time: Any) -> np.ndarray:
    """``(line, *t, 3)``: ``-sum_i a_i lag_i of_time(t, tau_i)`` of the readouts ``lines``."""
    size, tau = _terms(errors)
    return -np.einsum("rix,i,...i->r...x", errors.carried[lines], size, of_time(tau))


def carried_k(errors: Any, k: np.ndarray, t_s: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """``k`` ``(line, sample, 3)`` cycles/m of the readouts ``lines``, at ``t_s`` after their excitation, with what they
    carry over."""
    if getattr(errors, "carried", None) is None:
        return k
    t = np.asarray(t_s, dtype=np.float64)[:, None]
    return k + _more(errors, lines, lambda tau: tau * -np.expm1(-t / tau))


def carried_moments(errors: Any, moments: np.ndarray, t_s: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """The first ``moments`` ``(line, 3)`` cycles s/m of the readouts ``lines``, at the middle one of the samples ``t_s``,
    with what they carry over."""
    if getattr(errors, "carried", None) is None:
        return moments
    t = float(t_s[len(t_s) // 2])
    return moments + _more(errors, lines, lambda tau: tau * (tau - (t + tau) * np.exp(-t / tau)))


def carried_gradients(errors: Any, row: dict, lines: np.ndarray, on: Any) -> None:
    """Adds ``carried`` to the gradients of ``_native.sequence_lines`` in ``row``: to the mean over each of the ``nodes``
    and to ``grad``, at the times ``mid_s``."""
    if getattr(errors, "carried", None) is None:
        return
    size, tau = _terms(errors)
    lag, (dt, mid) = errors.carried[lines], (row[n].cpu().numpy() for n in ("nodes", "mid_s"))
    dt = dt[..., 0]
    end = np.cumsum(dt, axis=1)
    held = tau * (np.exp(-(end - dt)[..., None] / tau) - np.exp(-end[..., None] / tau))
    held = held / np.where(dt > 0, dt, 1.0)[..., None]
    row["nodes"][..., 1:] -= on(np.einsum("lix,i,lni->lnx", lag, size, held))
    row["grad"] -= on(np.einsum("lix,i,lni->lnx", lag, size, np.exp(-mid[..., None] / tau)))


def in_turn(files: Sequence[Any], errors: Any, order: np.ndarray | None) -> list[np.ndarray]:
    """What the scan carries over where it plays the ``files`` in turn, one excitation of each: for each file
    ``(turn, term, 3)`` for ``CarriedErrors``, of the readout ``order[turn]`` of all files. None: each once, in the order of
    the files. The dummy repetitions come first, in turn too."""
    tau = _terms(errors)[1]
    delay = [v * 1e-6 for v in errors.gradient_delay_us]
    own, change, step = [], [], None
    for seq in files:
        t, lag = _native.sequence_lags(seq.native, delay, tau.tolist())
        steps = np.diff(t)
        step = steps[0] if step is None else step
        if any(not excites for excites, _ in read_roles(seq)) or np.abs(steps - step).max() > 1e-9:
            raise ValueError(
                "eddy currents of encodings played in turn need files of one excitation every TR"
            )
        # Before the first pulse the gradients rest, so its lag is that of the pulse itself.
        decay, head = np.exp(-step / tau)[:, None], lag[0]
        after = lag[1:].copy()
        after[-1] += head
        own.append(lag[:-1])
        change.append(after - decay * lag[:-1])
    dummies = len(own[0]) - len(files[0].timeline())
    if order is None:
        order = np.arange(len(own[0]) - dummies)
    turns = np.concatenate([np.arange(dummies), np.asarray(order) + dummies])
    more = np.stack([c[turns] for c in change], 1).reshape(-1, *head.shape)
    lags = np.stack(list(accumulate(more[:-1], lambda lag, new: decay * lag + new, initial=head)))
    lags = lags.reshape(len(turns), len(files), *head.shape)
    return [lags[dummies:, e] - lag[turns[dummies:]] for e, lag in enumerate(own)]
