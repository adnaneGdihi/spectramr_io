"""Slice timing: the value every slice of a volume would have had at one reference time."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["correct_slice_timing", "slice_times_from_header"]

_UNITS = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}


def _orders(n: int) -> dict[int, list[int]]:
    """The slices in the order of acquisition for each NIfTI ``slice_code``."""
    up = list(range(n))
    down = up[::-1]
    return {
        1: up,  # sequential increasing
        2: down,  # sequential decreasing
        3: up[::2] + up[1::2],  # alternating increasing
        4: down[::2] + down[1::2],  # alternating decreasing
        5: up[1::2] + up[::2],  # alternating increasing, from the second slice
        6: down[1::2] + down[::2],  # alternating decreasing, from the second slice
    }


def slice_times_from_header(
    meta: Mapping[str, Any], shape: Sequence[int], *, slice_axis: int | None = None
) -> np.ndarray:
    """The acquisition time (s) of each slice within a volume, from the attributes ``read_nifti``
    returns. Raises when the header does not determine them: then pass the times yourself.

    ``slice_axis`` is needed when ``dim_info`` does not name the slice axis. ``slice_start`` and
    ``slice_end`` must cover every slice (or both be 0, unset): padded slices have no time.
    """
    named = meta["dim_info"][2]
    if named is None and slice_axis is None:
        raise ValueError("the header names no slice axis (dim_info); pass slice_axis")
    if named is not None and slice_axis not in (None, named):
        raise ValueError(f"slice_axis {slice_axis} contradicts dim_info, which names {named}")
    n = int(shape[named if slice_axis is None else slice_axis])
    code, duration = int(meta["slice_code"]), float(meta["slice_duration"])
    unit = meta["xyzt_units"][1]
    orders = _orders(n)
    if code not in orders:
        raise ValueError(f"the header holds no slice order (slice_code {code}); pass slice times")
    if not (math.isfinite(duration) and duration > 0):
        raise ValueError(f"the header holds no slice_duration ({duration}); pass slice times")
    if unit not in _UNITS:
        raise ValueError(f"the header's time unit is {unit!r}, not sec, msec or usec")
    first, last = int(meta["slice_start"]), int(meta["slice_end"])
    if (first, last) not in ((0, 0), (0, n - 1)):
        raise ValueError(
            f"slice_start {first} and slice_end {last} do not cover the {n} slices; pass slice times"
        )
    times = np.empty(n)
    times[orders[code]] = np.arange(n) * duration * _UNITS[unit]
    return times


def correct_slice_timing(
    series: Any,
    slice_times_s: Any,
    tr_s: float,
    *,
    slice_axis: int,
    reference_s: float,
) -> Any:
    """``series (..., T)`` as if every slice had been acquired ``reference_s`` after the start of its
    volume, by a Fourier phase shift of each voxel's time course.

    The course is mirrored at both ends before the transform, so its two ends do not wrap onto each
    other. ``slice_axis`` is the axis of ``series`` along which ``slice_times_s`` runs.
    """
    import torch

    if not series.is_floating_point():
        raise ValueError("series must be a real floating-point tensor (..., T)")
    axis = slice_axis % series.ndim
    if axis == series.ndim - 1:
        raise ValueError("slice_axis is the time axis")
    times = np.asarray(slice_times_s, dtype=np.float64)
    if times.shape != (series.shape[axis],):
        raise ValueError(f"need {series.shape[axis]} slice times, got shape {times.shape}")
    if not (tr_s > 0 and np.isfinite(times).all() and (times >= 0).all() and (times < tr_s).all()):
        raise ValueError("slice times must lie in [0, tr_s)")
    if not 0 <= reference_s < tr_s:
        raise ValueError(f"reference_s must lie in [0, tr_s), got {reference_s}")
    n = series.shape[-1]
    f = torch.fft.rfftfreq(2 * n, device=series.device, dtype=torch.float64)
    out = torch.empty_like(series)
    for i, shift in enumerate(((reference_s - times) / tr_s).tolist()):  # bounds the memory
        x = series.select(axis, i).to(torch.float64)
        angle = 2 * math.pi * f * shift
        phase = torch.polar(torch.ones_like(angle), angle)
        moved = torch.fft.irfft(torch.fft.rfft(torch.cat([x, x.flip(-1)], -1)) * phase, n=2 * n)
        out.select(axis, i).copy_(moved[..., :n])
    return out
