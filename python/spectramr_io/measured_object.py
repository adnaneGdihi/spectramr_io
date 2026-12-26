"""A measured magnitude image as the object a scanner twin images again.

:func:`object_from_image` keeps the image's contrast: the replay with the original protocol returns
the image, and maps made this way refuse any other sequence. ``measured_labels`` and
``measured_fit`` give the object tissue values, so that contrast follows the sequence.

The object grid is the image grid: ``oversample`` repeats voxels and adds no detail. CPU and CUDA
follow the image's device. Results are SIMULATED objects made from measured data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.contrast_signal import (
    FROZEN,
    Contrast,
    as_contrast,
    freeze_record,
    signal,
)
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["MeasuredObject", "object_from_image"]

_OTHER_SEQUENCES = ("refuse", "frozen")
#: A frozen object's transverse magnetisation left after one TR.
_SURVIVAL = 1e-3
#: A frozen object's T1, ms: recovered fully before every excitation.
_FROZEN_T1_MS = 1e-3


@dataclass(frozen=True)
class MeasuredObject:
    """``maps`` to scan. ``ill_conditioned`` (bool, image grid) marks the voxels whose density is
    not measured; ``original_signal`` (float64, image grid) is the signal per unit density of the
    original protocol; an image value of ``unit`` is a density of 1; ``receive_phase`` (complex64,
    object grid) is the phase of the input, if one was given."""

    maps: TissueMaps
    ill_conditioned: Any
    original_signal: Any
    unit: float
    contrast: Contrast
    receive_phase: Any = None

    def coil_maps(self, coils: Any = None) -> Any:
        """Coil maps ``(coil, h, w)`` that carry the input's phase: ``coils`` times it, or the
        phase alone. Pass them as ``ScannerCondition.coil_maps`` with ``coil_seed=None``."""
        if self.receive_phase is None:
            raise ValueError("this object was built without a phase")
        return self.receive_phase[None] if coils is None else coils * self.receive_phase


def _image(name: str, image: Any, shading: Any) -> Any:
    """The image in float64, divided by ``shading``."""
    import torch

    if not isinstance(image, torch.Tensor) or image.ndim != 2 or not image.dtype.is_floating_point:
        raise ValueError(f"{name}: image must be a real (y, x) tensor")
    if not bool((torch.isfinite(image) & (image >= 0)).all()):
        raise ValueError(f"{name}: image must be a finite magnitude, none of it negative")
    image = image.double()
    if shading is None:
        return image
    if shading.shape != image.shape or not bool((torch.isfinite(shading) & (shading > 0)).all()):
        raise ValueError(f"{name}: shading must be a positive map of the image's shape")
    return image / shading.double()


def _repeat(x: Any, os: int) -> Any:
    return x if os == 1 else x.repeat_interleave(os, -2).repeat_interleave(os, -1)


def _phase(name: str, phase: Any, shape: Any, os: int) -> Any:
    import torch

    if phase is None:
        return None
    if phase.shape != shape or not bool(torch.isfinite(phase).all()):
        raise ValueError(f"{name}: phase must be a finite map in radians of the image's shape")
    return torch.polar(torch.ones_like(phase.float()), _repeat(phase.float(), os))


def _record(
    image: Any,
    fov_mm: tuple,
    slice_mm: float,
    os: int,
    noise_std: float | None,
    unit: float,
    shading: Any,
) -> dict:
    """What every object records of its input."""
    ny, nx = image.shape
    noise = None
    if noise_std is not None:
        if not (math.isfinite(noise_std) and noise_std >= 0):
            raise ValueError(f"noise_std must be finite and not negative, got {noise_std}")
        over = 1.0 if shading is None else float((1.0 / shading.double()).median())
        noise = float(noise_std) * over / unit
    return {
        "input_matrix": [ny, nx],
        "input_resolution_mm": [fov_mm[0] / ny, fov_mm[1] / nx, float(slice_mm)],
        "object_oversample": os,
        "input_noise_std": noise,
        "unit": unit,
        "shading": "none" if shading is None else "divided by the caller's map",
    }


def _oversample(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"oversample must be a positive int, got {value!r}")
    return value


def _unit(name: str, unit: float | None, estimate: Any) -> float:
    value = float(estimate() if unit is None else unit)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name}: unit {value} is not positive (an empty image?)")
    return value


def object_from_image(
    image: Any,
    *,
    contrast: Contrast | PulseqSequence,
    field_t: float,
    fov_mm: tuple[float, float],
    slice_mm: float,
    phase: Any = None,
    shading: Any = None,
    noise_std: float | None = None,
    unit: float | None = None,
    oversample: int = 1,
    original: PulseqSequence | None = None,
    other_sequences: str = "refuse",
) -> MeasuredObject:
    """The image ``(y, x)`` as an object of frozen contrast.

    ``contrast`` is the protocol that made the image; ``original`` its ``.seq`` when the protocol is
    one :func:`contrast_of` cannot read back (an inversion, an echo train). ``noise_std`` is the
    image's noise per component. ``unit`` defaults to the 99th percentile of the density.
    ``other_sequences='frozen'`` lets any sequence scan the maps, and each returns this contrast,
    at a level that changes with its TE and flip angle.
    """
    import torch

    if other_sequences not in _OTHER_SEQUENCES:
        raise ValueError(f"other_sequences must be one of {_OTHER_SEQUENCES}")
    os = _oversample(oversample)
    values = _image("object_from_image", image, shading)
    protocol = as_contrast(contrast, field_t, float(slice_mm))
    if original is None and isinstance(contrast, PulseqSequence):
        original = contrast
    t2 = protocol.tr_ms / -math.log(_SURVIVAL)
    t1_map = values.new_full(values.shape, _FROZEN_T1_MS)
    t2_map = values.new_full(values.shape, t2)
    adc = torch.zeros_like(values)
    per = signal(protocol, t1_map, t2_map, adc)
    if not bool((per > 1e-12).all()):
        raise ValueError(f"object_from_image: {protocol} gives no signal to divide by")
    density = values / per
    scale = _unit("object_from_image", unit, lambda: density.flatten().quantile(0.99))
    fov = (float(fov_mm[0]), float(fov_mm[1]))
    record = _record(image, fov, slice_mm, os, noise_std, scale, shading)
    record |= {
        "source": "measured magnitude image as the object, contrast frozen",
        "measured": ["magnitude image"] + ([] if phase is None else ["phase, as receive phase"]),
        "assumed": ["contrast (frozen: T1 and T2 are placeholders, not tissue values)"],
        "simulated": ["every later acquisition"],
    }
    if other_sequences == "refuse":
        record[FROZEN] = freeze_record(protocol, original, field_t)
    pd = _repeat((density / scale).float(), os)
    maps = TissueMaps(
        t1_ms=_repeat(t1_map.float(), os),
        t2_ms=_repeat(t2_map.float(), os),
        pd=pd,
        adc=torch.zeros_like(pd),
        ppm=torch.zeros_like(pd),
        labels=torch.zeros_like(pd, dtype=torch.uint8),
        lesion=torch.zeros_like(pd),
        adc_known=True,
        field_t=float(field_t),
        fov_mm=fov,
        slice_mm=float(slice_mm),
        label_names=("unlabelled",),
        record=record,
        oversample=os,
    )
    return MeasuredObject(
        maps=maps,
        ill_conditioned=torch.zeros_like(values, dtype=torch.bool),
        original_signal=per,
        unit=scale,
        contrast=protocol,
        receive_phase=_phase("object_from_image", phase, image.shape, os),
    )
