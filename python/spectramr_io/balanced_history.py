"""Magnetisation of blood that has not always been where a scan excites it: every pulse of a train on parcels
that come, stay and go. A balanced sequence keeps transverse magnetisation from one pulse to the next, so
this follows all three components; an ideally spoiled one is the case without T2. The kernel is ``kernels/parcels.rs``. SIMULATED."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["over_rest"]

#: The op's row in ``coverage.TENSOR_OPS``.
FOLLOW = "scanner_twin:parcels"


def follow_cpu(
    flips: Any, *, flat: list[Any], scan: tuple[Any, ...], shape: Any, threads: Any = None
) -> Any:
    """``flat`` and ``scan`` are what ``follow_parcels`` takes."""
    import torch

    out = _native.follow_parcels(*flat, *scan, threads=threads)
    return torch.from_numpy(out).view(shape)


def follow_cuda(
    flips: Any, *, frame: tuple[int, int], flat: list[Any], scan: tuple[Any, ...], shape: Any,
    threads: Any = None,
) -> Any:  # fmt: skip
    """As ``follow_cpu``, single precision; the arrays are of the host, the result is on the device."""
    import torch

    from spectramr_io import gpu

    gpu.init()
    on = [torch.from_numpy(a).to(flips.device) for a in flat]
    out = torch.empty(shape, dtype=torch.float32, device=flips.device)
    _native.gpu_follow_parcels(frame, *flat, *scan, on, out.view(-1))
    return out


def over_rest(
    tracks: Sequence[Any], level: Any, lift: Any, wanted: Any, *, flips: Any, e1: Any, e2: Any,
    turns: Any, still: Any, low: float, width: float, periodic: bool, grown: Any = 0.0,
    spoil: tuple[float, float] = (0.0, 0.0), threads: int | None = None,
) -> Any:  # fmt: skip
    """``(wanted, track, kind)`` complex64: the signal right after the pulses ``wanted``, which rise, of the parcels of
    each :class:`~spectramr_io.chamber_flow.Track` in the slice, over that of blood that was always there, ``still``
    ``(bin, kind)``; 1 where the slice holds none of them.

    A pulse finds the heart at ``level`` of the tracks' tables and ``lift`` mm higher, and turns the ``bin`` of the slice,
    ``width`` mm each from ``low`` on, by ``flips`` ``(bin, kind)``, rad. Between two pulses the kinds relax by
    ``e1`` and ``e2`` and turn by ``turns``; an ``e2`` of 0 is an ideally spoiled sequence. All kinds turn by ``grown``, the
    turns that the phase of each pulse gains on the one before (RF spoiling), and by ``spoil`` for every mm of
    their height at the pulse before and at this one, which the gradients between them leave. Blood that the ventricle has no
    room for is replaced by blood at equilibrium. A ``periodic`` train is one lap of an endless one; else all
    blood starts at equilibrium."""
    import torch

    from spectramr_io import dispatch

    fall = torch.polar(e2, -2 * math.pi * (turns - turns.round()))
    at_rest = torch.view_as_real(still.to(torch.complex128))
    by_bin = torch.stack([torch.cos(flips), torch.sin(flips), *at_rest.unbind(-1)], -1)
    kinds = torch.cat(
        [torch.stack([e1, fall.real, fall.imag], 1), by_bin.transpose(0, 1).flatten(1)], 1
    )
    due = np.full(len(level), -1, np.int32)
    due[wanted] = np.arange(len(wanted))
    arrays = (
        kinds.double().cpu().numpy(),
        np.concatenate([t.heights for t in tracks], 1).astype(np.float32),
        np.stack([level, lift, *(t.held for t in tracks), np.zeros(len(level)) + grown], 1).astype(
            np.float32
        ),
        np.asarray([[t.heights.shape[1] - 1, t.first, t.one] for t in tracks], np.float32),
        due,
    )
    flat = [a.ravel() for a in arrays]
    out = dispatch.op(
        FOLLOW, flips, flat=flat, shape=(len(e1), len(wanted), len(tracks), 4), threads=threads,
        scan=([len(arrays[1]), len(flips), len(wanted)], [low, width, *spoil], periodic),
    )  # fmt: skip
    seen, rest = torch.view_as_complex(out.unflatten(3, (2, 2)).contiguous()).unbind(3)
    return torch.where(rest == 0, 1.0, seen / rest).permute(1, 2, 0)
