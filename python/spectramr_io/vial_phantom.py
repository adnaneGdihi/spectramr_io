"""A phantom of round vials in a bath as the object of a scan, with the values the caller gives.

A slice of a real quality phantom is discs of known place, T1, T2 and density in a liquid. The
library holds no values of a product: take them from its data sheet or from a fit of the scan.
SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["Vial", "disc_labels", "vial_phantom"]


@dataclass(frozen=True)
class Vial:
    """A disc at ``centre_mm`` ``(y, x)`` from the isocentre. ``pd`` is relative to the density 1 of
    the maps, ``adc`` in mm^2/s."""

    name: str
    centre_mm: tuple[float, float]
    radius_mm: float
    t1_ms: float
    t2_ms: float
    pd: float = 1.0
    adc: float | None = None

    def __post_init__(self) -> None:
        sizes = (self.radius_mm, self.t1_ms, self.t2_ms)
        if not all(math.isfinite(v) and v > 0 for v in sizes):
            raise ValueError(f"vial {self.name!r}: radius_mm, t1_ms and t2_ms must be positive")
        if not (math.isfinite(self.pd) and self.pd >= 0):
            raise ValueError(f"vial {self.name!r}: pd must be 0 or more, got {self.pd}")
        if self.adc is not None and not (math.isfinite(self.adc) and self.adc >= 0):
            raise ValueError(f"vial {self.name!r}: adc must be 0 or more, got {self.adc}")


def disc_labels(
    centres_mm: Sequence[tuple[float, float]],
    radii_mm: float | Sequence[float],
    *,
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    oversample: int = 1,
    device: Any = "cpu",
) -> Any:
    """A uint8 map with ``k + 1`` in the disc ``k`` and 0 outside; a later disc covers an earlier one.
    On the image grid it marks the same regions of a real and of a simulated image."""
    import torch

    if isinstance(oversample, bool) or not isinstance(oversample, int) or oversample < 1:
        raise ValueError(f"oversample must be an int of 1 or more, got {oversample!r}")
    count = len(centres_mm)
    radii = [float(radii_mm)] * count if isinstance(radii_mm, (int, float)) else list(radii_mm)
    if not 0 < count < 256 or len(radii) != count or not all(r > 0 for r in radii):
        raise ValueError("disc_labels: need 1 to 255 centres and one positive radius for each")
    cells = (matrix[0] * oversample, matrix[1] * oversample)
    x, y, _ = positions(cells, matrix, fov_mm, device=device)
    out = torch.zeros(cells, dtype=torch.uint8, device=device)
    for k, ((cy, cx), r) in enumerate(zip(centres_mm, radii, strict=True)):
        box = tuple(
            _reach(c, r, f / n, m // 2 * oversample + (oversample - 1) / 2, n)
            for c, f, n, m in zip((cy, cx), fov_mm, cells, matrix, strict=True)
        )
        inside = (y[box] - cy) ** 2 + (x[box] - cx) ** 2 <= r * r
        out[box] = out[box].masked_fill(inside, k + 1)
    return out


def _reach(centre: float, radius: float, cell: float, middle: float, n: int) -> slice:
    """The cells along one axis that a disc can touch, on the grid of ``n`` whose isocentre is at ``middle``."""
    low, high = ((centre + s * radius) / cell + middle for s in (-1.0, 1.0))
    return slice(min(max(math.floor(low), 0), n), min(max(math.ceil(high) + 1, 0), n))


def vial_phantom(
    vials: Sequence[Vial],
    *,
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    slice_mm: float,
    field_t: float,
    oversample: int = 4,
    device: Any = "cpu",
) -> TissueMaps:
    """The slice as ``TissueMaps`` for any scan of the twin. ``vials`` are drawn in order, so the bath
    comes first and what lies in it after. Outside them there is no signal. ADC counts as known
    only when every vial has one. Edges are those of the cells: raise ``oversample`` for small vials."""
    import torch

    vials = list(vials)
    names = ("background", *(v.name for v in vials))
    if len(set(names)) != len(names):
        raise ValueError(f"vial_phantom: a name comes twice or is 'background': {names}")
    labels = disc_labels(
        [v.centre_mm for v in vials], [v.radius_mm for v in vials],
        matrix=matrix, fov_mm=fov_mm, oversample=oversample, device=device,
    )  # fmt: skip

    def of(empty: float, values: Sequence[float]) -> Any:
        return torch.tensor([empty, *values], dtype=torch.float32, device=device)[labels.long()]

    known = all(v.adc is not None for v in vials)
    zero = torch.zeros(labels.shape, dtype=torch.float32, device=device)
    return TissueMaps(
        t1_ms=of(1.0, [v.t1_ms for v in vials]),
        t2_ms=of(1.0, [v.t2_ms for v in vials]),
        pd=of(0.0, [v.pd for v in vials]),
        adc=of(0.0, [v.adc or 0.0 for v in vials]) if known else zero,
        ppm=zero,
        labels=labels,
        lesion=zero,
        adc_known=known,
        field_t=float(field_t),
        fov_mm=(float(fov_mm[0]), float(fov_mm[1])),
        slice_mm=float(slice_mm),
        label_names=names,
        record={
            "source": "phantom of vials with the caller's values",
            "vials": [v.__dict__.copy() for v in vials],
        },
        oversample=oversample,
    )
