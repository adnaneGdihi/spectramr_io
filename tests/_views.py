"""Small pictures of the simulated patients: how a volume is cut, and where the cuts to compare with are kept."""

from pathlib import Path

import numpy as np
import torch
from _validation import PEOPLE, drawn, patients
from scipy import ndimage

VIEWS = Path(__file__).parent / "data" / "patient_views.npz"
SMALL = 48


def shown_slice(layers: tuple) -> int:
    """The slice with most of the lesion, the middle one without."""
    cells = [int((m.lesion > 0).sum()) for m in layers]
    return cells.index(max(cells)) if any(cells) else len(layers) // 2


def sections(layers: tuple, size: int) -> np.ndarray:
    """The labels ``(3, size, size)`` of a slice and of two cuts across the slices, last slice up, through the middle of the lesion or
    of the volume; 255 outside the volume. Nearest cells of equal size in mm."""
    labels = torch.stack([m.labels for m in layers]).numpy().astype(np.uint8)
    middle = [n // 2 for n in labels.shape]
    middle[0] = shown_slice(layers)
    lesion = layers[middle[0]].lesion.numpy() > 0
    if lesion.any():
        middle[1:] = (round(float(v)) for v in ndimage.center_of_mass(lesion))
    cell = (
        layers[0].slice_mm,
        layers[0].fov_mm[0] / labels.shape[1],
        layers[0].fov_mm[1] / labels.shape[2],
    )
    side = max(n * c for n, c in zip(labels.shape, cell, strict=True))
    at = (np.arange(size) + 0.5) / size * side - side / 2
    # A rim of 255 takes every point outside.
    rim = np.pad(labels, 1, constant_values=255)
    out = []
    for fixed, plane in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        cells = [
            np.floor(at / cell[a] + labels.shape[a] / 2).astype(int).clip(-1, labels.shape[a]) + 1 for a in plane
        ]  # fmt: skip
        view = rim.take(middle[fixed] + 1, fixed)[np.ix_(*cells)]
        out.append(view if fixed == 0 else view[::-1])
    return np.stack(out)


def every() -> list[tuple]:
    """``(key, person, pathology, stage)`` of all patients with a volume."""
    return [("/".join((p.name, d, s or "")), p, d, s) for p, d, s in patients()]


def views() -> dict[str, np.ndarray]:
    """The small sections of every patient, as numbers of ``names``."""
    out = {key: sections(drawn(p, d, s), SMALL) for key, p, d, s in every()}
    return {"names": np.array(drawn(PEOPLE[0], "healthy", None)[0].label_names), **out}
