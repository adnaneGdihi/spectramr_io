"""The basis images of a functional series, and how the time points are made from them.

A fall ``c_q(t)`` of R2* in the cells of region ``q`` multiplies their signal at the sample time
``s`` after the excitation by ``exp(c_q s)``. With ``c`` held during one readout,

``K(t, s) = K0(s) + sum_q sum_{m=1}^{M} (c_q(t) s)^m / m! K_q(s)``

where ``K0`` is the play of the whole slice and ``K_q`` that of the cells of region ``q`` alone, so
``1 + Q`` plays per slice and pose serve any number of volumes. The part of a region's signal left
out is at most ``x^{M+1} / (M+1)! e^x``, ``x = max |c_q s|`` (:func:`taylor_bound`). SIMULATED data.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.scanner_errors import held_at
from spectramr_io.scanner_twin import play

__all__ = ["frames", "play_basis", "taylor_bound"]

#: Time points made at once.
_BATCH = 64


def taylor_bound(x: float, order: int) -> float:
    """The largest share of a region's signal that ``order`` terms leave out at ``x = max |c s|``."""
    return x ** (order + 1) / math.factorial(order + 1) * math.exp(x)


def play_basis(
    seq: Any, maps: Any, weights: Any, scanner: Any, pose: tuple[float, float, float],
    **kw: Any,
) -> tuple[Any, Any]:  # fmt: skip
    """``(basis (1 + Q, coil, sample), Played)``: the slice ``maps`` and, for each of the ``Q``
    ``weights``, the slice with its PD times that weight, at ``pose`` ``(tx mm, ty mm, rz deg)``."""
    # A density is positive: a weight below 0 is played raised and the slice taken off again.
    import torch

    scanner = held_at(scanner, seq, pose)
    first = play(seq, maps, scanner, noise_seed=None, **kw)
    out = [first.signal]
    for weight in weights:
        low = min(0.0, float(weight.min()))
        part = replace(maps, pd=maps.pd * (weight - low if low else weight))
        signal = play(seq, part, scanner, noise_seed=None, **kw).signal
        out.append(signal + low * first.signal if low else signal)
    return torch.stack(out), first


def frames(basis: Any, courses: Any, sample_s: Any, orders: Any, pose: Any = None, gains: Any = None) -> Any:
    """``(volume, coil, sample)`` complex64 from ``basis`` ``(1 + Q, coil, sample)``, the fall of
    R2* ``courses`` ``(volume, sample, Q)`` in 1/s, the sample times ``sample_s`` since the
    excitation and the number of terms ``orders[q]`` of each component. With ``pose`` ``(volume,)`` the
    basis is ``(pose, 1 + Q, coil, sample)`` and each volume takes that of its own.
    ``gains``, of the shape of ``courses``, multiplies the signal of each component besides."""
    import torch

    volumes = len(courses)
    still = pose is None
    out = basis[0].expand(volumes, *basis[0].shape).clone() if still else basis[:, 0][pose]
    if not courses.shape[2]:
        return out
    x = courses * sample_s[None, :, None]
    with exact_products(out):
        for start in range(0, volumes, _BATCH):
            part = x[start : start + _BATCH]
            term = part
            total = part.clone()
            for m in range(2, int(max(orders)) + 1):
                term = term * part / m
                keep = torch.as_tensor([o >= m for o in orders], device=part.device)
                total = total + term * keep
            if gains is not None:
                size = gains[start : start + _BATCH]
                total = total * size + (size - 1.0)
            total = total.float().to(basis.dtype)
            if still:
                out[start : start + _BATCH] += torch.einsum("tsq,qcs->tcs", total, basis[1:])
            else:
                own = basis[pose[start : start + _BATCH], 1:]
                out[start : start + _BATCH] += torch.einsum("tsq,tqcs->tcs", total, own)
    return out
