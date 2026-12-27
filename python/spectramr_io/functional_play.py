"""The basis images of ``functional_basis`` for every weight and head pose from one play.

The states of a slice do not depend on its proton density, so the slice and its weighted copies share
them and the fit or the sum over the cells (``scanner_tissue``'s ``densities``). Several poses are several copies of
the sequence one after the other, each :data:`APART_S` later, when the magnetisation of the last has
recovered to within ``exp(-APART_S / T1)``, 1e-6 for the longest T1 of the brain. SIMULATED data.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.contrast_signal import require_contrast
from spectramr_io.fat_pulse import FatPulse, pulse_weight
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_volume import play_slice

__all__ = ["APART_S", "copies", "shared_basis"]

#: Recovery between the copies of a sequence, s.
APART_S = 60.0
#: Excitations and poses of one play at most.
_EXCITATIONS, _POSES = 256, 16
_COPIES = Kept(8)


def copies(text: str, count: int) -> Any:
    """``count`` copies of the Pulseq file ``text``, :data:`APART_S` apart, as one parsed sequence."""

    def make() -> Any:
        # The signature is that of one copy.
        head, rest = text.split("[SIGNATURE]")[0].split("[BLOCKS]\n", 1)
        body, tail = rest.split("\n\n", 1)
        rows = [line.split()[1:] for line in body.splitlines()]
        raster = next(
            float(line.split()[1]) for line in head.splitlines() if "BlockDurationRaster" in line
        )
        rows.append([str(round(APART_S / raster)), *["0"] * (len(rows[0]) - 1)])
        total = sum(int(row[0]) for row in rows) * raster * count
        head = "\n".join(
            f"TotalDuration {total!r}" if line.startswith("TotalDuration") else line
            for line in head.split("\n")
        )
        blocks = "\n".join(f"{i} {' '.join(row)}" for i, row in enumerate(rows * count, 1))
        return read_pulseq(f"{head}[BLOCKS]\n{blocks}\n\n{tail}".encode())

    return _COPIES.of(None, (text, count), make)


def shared_basis(
    text: str, maps: Any, weights: Any, scanner: Any, poses: np.ndarray, **kw: Any
) -> tuple[Any, Any]:
    """``(basis (pose, 1 + Q, coil, sample), Played)`` for the ``Q`` ``weights`` and
    the ``poses`` ``(P, 3)`` (tx mm, ty mm, rz deg). ``text`` is the Pulseq file
    of one volume. ``Played`` holds the readouts and noise levels of one volume."""
    import torch

    pulse = None if scanner.errors is None else scanner.errors.fat_suppression
    if isinstance(pulse, FatPulse):
        fields = (scanner.b0_hz, scanner.b1_scale)
        if np.any(poses) and any(isinstance(v, torch.Tensor) for v in fields):
            raise ValueError(
                'FatPulse: a map of B0 or B1+ that a moving head passes through needs method="tissues" or "cells"'
            )
        left = pulse_weight(copies(text, 1), [maps], scanner, kw.get("threads"))[0]
        plain = replace(scanner, errors=replace(scanner.errors, fat_suppression=0.0))

        def of_density(w: Any) -> tuple[Any, Any]:
            return shared_basis(text, replace(maps, pd=maps.pd * w), weights, plain, poses, **kw)

        basis, once = of_density(left.clamp(min=0.0))
        if bool((left < 0).any()):
            basis = basis - of_density((-left).clamp(min=0.0))[0]
        return basis, once
    parts = torch.stack([torch.ones_like(maps.pd), *weights])
    size = parts.abs().amax((1, 2)).clamp_min(1.0)
    parts = parts / size[:, None, None]
    kw = {**kw, "noise_seed": None, "offset_mm": 0.0, "min_amplitude": 1e-4}
    seq = copies(text, 1)
    require_contrast(maps, seq)
    shots, lines = excitations(seq), len(seq.timeline())
    errors = scanner.errors or ScannerErrors()

    def played(some: np.ndarray, together: int) -> tuple[Any, Any]:
        """The poses ``some``, filled up to ``together`` so that the plan of a play is kept."""
        full = np.concatenate([some, np.repeat(some[-1:], together - len(some), 0)])
        run, moved = copies(text, together), errors
        if full.any():
            table = np.repeat(full, shots, 0)
            shift, turn = np.zeros_like(table), np.zeros_like(table)
            shift[:, :2], turn[:, 2] = table[:, :2], table[:, 2]
            moved = replace(errors, motion=Motion(shift, turn))
        out = play_slice(
            run,
            maps,
            replace(scanner, errors=moved),
            method="tissues",
            densities=parts,
            readouts=np.arange(together * lines) < len(some) * lines,
            **kw,
        )
        signal = out.signal.reshape(len(parts), -1, together, out.signal.shape[1] // together)
        return signal.permute(2, 0, 1, 3)[: len(some)], out

    limit = max(1, min(_POSES, _EXCITATIONS // shots))

    def of(some: np.ndarray) -> tuple[Any, Any]:
        try:
            return played(some, limit if len(some) > 1 else 1)
        except ValueError as refused:
            if len(some) == 1 or "do not span" not in str(refused):
                raise
        halves = [of(half) for half in np.array_split(some, 2)]
        return torch.cat([h[0] for h in halves]), halves[0][1]

    pieces = [of(poses[i : i + limit]) for i in range(0, len(poses), limit)]
    first = pieces[0][1]
    once = replace(first, samples=first.samples[:lines], noise_std=first.noise_std[:lines])
    return torch.cat([p[0] for p in pieces]) * size[:, None, None], once
