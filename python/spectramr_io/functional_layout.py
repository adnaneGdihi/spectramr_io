"""The host bookkeeping of ``functional_series``: what it refuses, where a sample lies in k-space,
the fields of one slice and the disturbances that act on the samples."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.scanner_errors import fat_suppressed
from spectramr_io.tissue_ops import tissue_mask

__all__ = [
    "PHYSIO_WEIGHT", "carried_field", "checked", "disturbed", "heights", "of_slice", "physio_weight",
    "sample_places",
]  # fmt: skip

#: Share of the breathing and cardiac change of R2* by tissue. Assumptions.
PHYSIO_WEIGHT = {"cortical_grey": 1.0, "deep_grey": 1.0, "white_matter": 0.4, "csf": 1.5}


def checked(maps: Sequence[Any], scanner: Any, protocol: Any, order: int) -> None:
    if not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be a positive int, got {order!r}")
    if scanner.digitiser is not None:
        raise ValueError("functional_series: scanner.digitiser is not supported")
    if scanner.errors is not None and scanner.errors.motion is not None:
        raise ValueError("functional_series: give motion as Nuisance(motion=HeadMotion(...))")
    for m in maps:
        if getattr(m, "layers", None) or getattr(m, "flow", None) is not None:
            raise ValueError("functional_series: a Slab and flowing blood are not supported")
        if tuple(float(v) for v in m.fov_mm) != tuple(float(v) for v in protocol.fov_mm):
            raise ValueError(f"the maps cover {m.fov_mm} mm, the protocol {protocol.fov_mm} mm")
        image = tuple(n // m.oversample for n in m.pd.shape)
        if image != tuple(protocol.matrix):
            raise ValueError(f"the maps are of matrix {image}, the protocol of {protocol.matrix}")


def sample_places(events: Sequence[Any], protocol: Any) -> np.ndarray:
    """The flat ``(ny, nx)`` index of every sample, from the k of the sequence."""
    ny, nx = protocol.matrix
    k = np.concatenate([e.k for e in events])
    column = np.rint(k[:, 0] * protocol.fov_mm[1] * 1e-3).astype(np.int64) + nx // 2
    row = np.rint(k[:, 1] * protocol.fov_mm[0] * 1e-3).astype(np.int64) + ny // 2
    place = row * nx + column
    if len(place) != ny * nx or not np.array_equal(np.sort(place), np.arange(ny * nx)):
        raise ValueError("functional_series: the sequence does not sample the matrix once")
    return place


def of_slice(scanner: Any, s: int, slices: int, maps: Any) -> Any:
    """``scanner`` with the fields of slice ``s``."""
    import torch

    changes = {}
    for name in ("b0_hz", "b1_scale"):
        value = getattr(scanner, name)
        if isinstance(value, torch.Tensor) and value.ndim == 3:
            if value.shape != (slices, *maps.pd.shape):
                raise ValueError(f"{name} must be (slices, h, w), got {tuple(value.shape)}")
            changes[name] = value[s].contiguous()
    spread = scanner.b0_spread_hz
    if isinstance(spread, torch.Tensor) and spread.ndim == 4:
        if spread.shape != (3, slices, *maps.pd.shape):
            raise ValueError(f"b0_spread_hz must be (3, slices, h, w), got {tuple(spread.shape)}")
        changes["b0_spread_hz"] = spread[:, s].contiguous()
    return replace(scanner, **changes) if changes else scanner


def carried_field(maps: Any, scanner: Any) -> tuple[Any, Any]:
    """``(maps, scanner)`` of one slice with the map ``scanner.b0_hz`` given to the cells as a chemical
    shift, so that it goes where they go. A number stays with the scanner. Fat is suppressed here, by
    its own shift, as in a head at rest: the plays would take the field for a part of it."""
    import torch

    if not isinstance(scanner.b0_hz, torch.Tensor):
        return maps, scanner
    if scanner.errors is not None:
        maps = fat_suppressed(maps, scanner.errors.fat_suppression)
        scanner = replace(scanner, errors=replace(scanner.errors, fat_suppression=0.0))
    shift = scanner.b0_hz.double() / (42.577 * float(maps.field_t))  # as the plays turn ppm into Hz
    return replace(maps, ppm=(maps.ppm + shift).to(maps.ppm)), replace(scanner, b0_hz=0.0)


def heights(maps: Sequence[Any]) -> list[float]:
    """The height of each slice in the head, mm: that of its record, or of a stack about 0."""
    out = []
    for i, m in enumerate(maps):
        about = (i - len(maps) // 2) * float(m.slice_mm)
        out.append(float(m.record.get("volume", {}).get("z_mm", about)))
    return out


def physio_weight(maps: Any) -> Any:
    import torch

    out = torch.zeros_like(maps.pd)
    for name, value in PHYSIO_WEIGHT.items():
        out = torch.where(tissue_mask(maps, name), value, out)
    return out


def disturbed(out: Any, other: dict, s: int, of_readout: np.ndarray, t: Any) -> Any:
    """Gain drift and a uniform field shift, on the samples ``(volume, coil, sample)``."""
    import torch

    gain, shift = other["gain"][:, s, :-1], other["b0_hz"][:, s, :-1]
    if np.any(shift):
        turns = torch.as_tensor(shift[:, of_readout], device=out.device) * t
        angle = (-2.0 * math.pi * (turns - turns.round())).float()
        out = out * torch.polar(torch.ones_like(angle), angle)[:, None]
    if np.any(gain != 1.0):
        out = out * torch.as_tensor(gain[:, of_readout], device=out.device).float()[:, None]
    return out
