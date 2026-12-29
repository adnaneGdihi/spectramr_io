"""Volumes of an abdomen or a pelvis for the tests of their shapes."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

#: Reach in mm of a volume that holds the organs, and its slice thickness.
SPAN = {"abdomen": (152, 4.0), "prostate": (152, 4.0), "female_pelvis": (112, 4.0)}
FOV, MATRIX = 440.0, 176
TRUE = ("true_shape",)
#: The labels of a kidney.
KIDNEY = ("renal_cortex", "renal_medulla")


@lru_cache(maxsize=24)
def body(
    anatomy: str, pathology: str = "healthy", seed: int = 1, breath: float = 0.0, **options: Any
) -> tuple:
    """The slices of a volume from the feet up; an abdomen and a prostate have their true shape."""
    reach, thick = SPAN[anatomy]
    details = () if anatomy == "female_pelvis" else TRUE
    spec = pt.PatientSpec(anatomy, pathology, seed, details=details, **options)
    return render_volume(
        spec, matrix=MATRIX, fov_mm=FOV, slices=int(2 * reach / thick) + 1, slice_mm=thick, field_t=3.0, oversample=1,
        phase=(breath, 0.0),
    )  # fmt: skip


def mask(layers: tuple, *names: str) -> np.ndarray:
    """Bool ``(z, y, x)`` of the cells with one of the labels ``names``."""
    of = [layers[0].label_names.index(n) for n in names]
    return np.isin(torch.stack([m.labels for m in layers]).numpy(), of)


def ml(layers: tuple, *names: str) -> float:
    thick = SPAN[layers[0].record["anatomy"]][1]
    return float(mask(layers, *names).sum()) * (FOV / MATRIX) ** 2 * thick * 1e-3


def centre(where: np.ndarray, anatomy: str) -> np.ndarray:
    """The centre ``(z, y, x)`` in mm of the cells of ``where``."""
    at = np.array([v.mean() for v in np.nonzero(where)])
    middle = (np.array(where.shape) - 1) / 2
    return (at - middle) * np.array([SPAN[anatomy][1], FOV / MATRIX, FOV / MATRIX])
