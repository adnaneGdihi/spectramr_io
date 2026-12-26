"""The noise a later scan of a measured object still has to add.

The object carries the noise of its input image (``record['input_noise_std']``, per component, at
the original protocol). A new protocol scales it with the signal, so what is missing for a wanted
noise level is the quadrature difference. A level below what the input has cannot be had and raises.
The noise is treated as white and even over the object, which a division by a signal is not. Levels
are in the units of a replay of the maps, that is image units divided by ``unit``.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import dispatch
from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.measured_object import MeasuredObject
from spectramr_io.tissue_maps import Slab

__all__ = ["add_missing_noise", "missing_noise", "present_noise"]


def present_noise(obj: MeasuredObject, contrast: Contrast | None = None) -> float:
    """The input's noise per component in a replay with ``contrast`` (default: the original), as
    the median over the resolved voxels of new over original signal times the input's level."""
    import torch

    level = obj.maps.record.get("input_noise_std")
    if level is None:
        raise ValueError("the input's noise is unknown: build the object with noise_std=")
    contrast = contrast or obj.contrast
    os = obj.maps.oversample
    layers = obj.maps.layers if isinstance(obj.maps, Slab) else (obj.maps,)
    total = weight = 0.0
    for m in layers:
        cut = [getattr(m, n)[::os, ::os] for n in ("t1_ms", "t2_ms", "adc", "pd")]
        total = total + signal(contrast, cut[0], cut[1], cut[2]) * cut[3]
        weight = weight + cut[3].double()
    ok = ~obj.ill_conditioned & (weight > 0) & (obj.original_signal > 0)
    gain = torch.where(ok, total / torch.where(ok, weight * obj.original_signal, 1.0), math.nan)
    value = float(gain.flatten().nanmedian())
    if not math.isfinite(value):
        raise ValueError("no voxel of the object is resolved")
    return level * value


def missing_noise(
    obj: MeasuredObject, target_std: float, contrast: Contrast | None = None
) -> float:
    """The noise per component to add so that the replay has ``target_std``."""
    present = present_noise(obj, contrast)
    if not math.isfinite(target_std) or target_std < present * (1.0 - 1e-6):
        raise ValueError(
            f"noise {target_std:.3g} is below the {present:.3g} the input already carries"
        )
    return math.sqrt(max(target_std**2 - present**2, 0.0))


def add_missing_noise(
    kspace: Any,
    obj: MeasuredObject,
    target_std: float,
    *,
    seed: int,
    contrast: Contrast | None = None,
) -> Any:
    """``kspace`` ``(line, nx)`` or ``(1, line, nx)`` complex64 of a noiseless replay, with the
    missing noise. One coil only: a combination of coils changes the level."""
    if kspace.ndim not in (2, 3) or (kspace.ndim == 3 and kspace.shape[0] != 1):
        raise ValueError(f"add_missing_noise takes one coil, got {tuple(kspace.shape)}")
    flat = kspace.reshape(1, -1).clone()  # the noise is added in place
    std = flat.real.new_full((flat.shape[1],), missing_noise(obj, target_std, contrast))
    return dispatch.op("scanner_twin:noise", flat, std, seed=seed, threads=None).reshape(
        kspace.shape
    )
