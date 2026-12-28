"""Flowing blood in a patient that moves rigidly between the excitations (``scanner_errors.Motion``). SIMULATED.

Blood keeps its place and velocity in the patient. In the pose ``R r + d`` it lies there in the scanner, moves
with ``R v``, and gathers ``M . R v = (R^T M) . v`` turns; coils, B0 and B1 stay with the scanner. ASSUMPTIONS:
the inflow history is that of the patient at rest, so the faces at which fresh blood enters, and the B1 its
earlier pulses had, move with the patient; and the motion itself, between two excitations, gives no velocity
phase, neither to blood nor to tissue.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import scanner_errors
from spectramr_io.dispatch import exact_products
from spectramr_io.flow_sum import phasor
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_read import read_periods

__all__ = [
    "Carried",
    "Poses",
    "carried",
    "line_changes",
    "moves_only",
    "poses_of",
    "still_poses",
]

#: Bytes the factors of one chunk of lines may take.
_BYTES = 1 << 28
#: Lines a pose needs on average to be summed as a patient at rest there; for fewer each line alone is faster.
_LINES = 16


@dataclass(frozen=True)
class Carried(ScannerCondition):
    """A scanner whose object carries ``factors`` ``(set, h, w)`` or ``(set, layer, h, w)`` complex64 in every
    pose: a play has the coils of each set in turn."""

    factors: Any = None


def carried(scanner: Any, coils: Any, factors: Any) -> Carried:
    """``scanner`` with the ``coils`` given and an object that carries ``factors``."""
    given = {n: getattr(scanner, n) for n in ScannerCondition.__dataclass_fields__}
    given |= {"coil_maps": coils, "coil_seed": None, "n_coils": len(coils)}
    return Carried(**given, factors=factors)


@dataclass(frozen=True, eq=False)
class Poses:
    """The distinct poses ``rot`` ``(P, 3, 3)`` and ``shift_m`` ``(P, 3)`` of a scan, and that of each readout."""

    rot: np.ndarray
    shift_m: np.ndarray
    of: np.ndarray

    def turned(
        self, moments: np.ndarray, gains: Sequence[np.ndarray], lines: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """The first ``moments`` ``(line, 3)`` of the readouts ``lines``, and what their samples gain, along the
        axes of the patient."""
        rot = self.rot[self.of[lines]]
        return np.einsum("ji,jik->jk", moments, rot), [
            g @ r for g, r in zip(gains, rot, strict=True)
        ]

    def placed(self, where_m: Any, v_m_s: Any) -> tuple[Any, Any]:
        """``(P, 3, n)``: where the cells are and how they move along the axes of the scanner."""
        import torch

        rot, shift = (torch.as_tensor(v, device=v_m_s.device) for v in (self.rot, self.shift_m))
        return rot @ where_m.double() + shift[:, :, None], rot @ v_m_s.double()


def poses_of(scanner: Any, seq: Any, field_t: float) -> Poses | None:
    """The :class:`Poses` of ``seq``, None for a patient at rest."""
    motion = None if scanner.errors is None else scanner.errors.motion
    moves, of = scanner_errors.poses(motion, seq)
    if not moves:
        return None
    roles, _, readouts = read_periods(seq, field_t)
    excitation = np.cumsum([excites for excites, _ in roles]) - 1
    of_readout = np.asarray(of)[excitation[[r["period"] for r in readouts]]]
    rot, shift = (np.stack([np.asarray(m[i], dtype=np.float64) for m in moves]) for i in (0, 1))
    return Poses(rot, shift * 1e-3, of_readout)


def moves_only(scanner: Any) -> bool:
    """Whether motion is all that makes the lines of a scan differ in more than their place in k-space."""
    return not scanner.concomitant and set(scanner.errors.beyond_scan()) <= {
        "slice_profile",
        "motion",
    }


def still_poses(factor: Any, cells: Any, weights: Any, unit: Any) -> Iterator[tuple] | None:
    """For each pose its lines and ``(factor, cells, weights, unit)`` of the patient at rest in it, along the axes of
    the scanner; None where the poses have too few lines for that."""
    import torch

    rot, shift, of_line, fields = factor.poses
    used = torch.unique(of_line)
    if len(used) * _LINES > len(of_line):
        return None
    still = copy(factor)
    still.poses = None

    def each() -> Iterator[tuple]:
        for pose in used.tolist():
            where = rot[pose] @ cells.where + shift[pose][:, None]
            b0, amplitude, coils = fields(where[None], cells)
            amplitude = amplitude if amplitude.ndim == 1 else amplitude[0]
            there = replace(cells, where=where, b0_hz=b0[0], amplitude=amplitude)
            seen = weights if coils is None else coils[0]
            yield torch.nonzero(of_line == pose)[:, 0], (still, there, seen, rot[pose] @ unit)

    return each()


def line_changes(
    factor: Any, cells: Any, weights: Any, k: Any, moments: Any, gained: Any, unit: Any,
    lost: Callable[..., Any], flows: Sequence[tuple], totals: Sequence[Any], base: float,
) -> None:  # fmt: skip
    """Into the ``(line, coil, sample)`` of ``totals`` what each of ``flows`` adds to ``base`` times the ``cells``
    at rest, line by line. ``factor`` has the poses, or None and the cells have the coils ``weights`` ``(coil, n)``;
    ``k`` ``(line, sample, 3)``, ``moments`` ``(line, 3)`` and ``gained`` ``(line, sample, 3)`` are along the axes of
    the scanner. A flow is the state ``(line,)`` and ``of(states)``, which gives ``(states, n)`` each of the speed in m/s
    over ``unit``, what is held, and sigma or None; ``lost(where, v)`` are the cells beyond the edge."""
    import torch

    count, nx, _ = gained.shape
    every = torch.arange(nx, device=k.device)
    size = 64 * unit.shape[1] * nx
    for lines in torch.arange(count, device=k.device).split(max(1, _BYTES // size)):
        where, along = cells.where[None], unit[None]
        if factor.poses is not None:
            rot, shift, pose, _ = factor.poses
            turn = rot[pose[lines]]
            where, along = turn @ where[0] + shift[pose[lines]][:, :, None], turn @ unit
        still, coils = factor.at(lines, every, cells, apart=True)
        coils = weights if coils is None else coils
        still = still * phasor(k[lines] @ where)
        moment = moments[lines][:, None] + gained[lines]
        for (state, of), total in zip(flows, totals, strict=True):
            speed, held, sigma = of(state[lines])
            v = along * speed[:, None]
            left = torch.where(lost(where, v), 0.0, held)[:, None]
            if sigma is not None:
                square = moment.square().sum(-1)[..., None]
                left = left * torch.exp(-2.0 * math.pi**2 * square * sigma[:, None].square())
            change = still * (phasor(moment @ v) * left.float() - base)
            with exact_products(coils):
                total[lines] = coils @ change.mT
