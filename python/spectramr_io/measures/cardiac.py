"""Ventricular volumes over the heart cycle from a short-axis label stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.measures.organ import check_labels

__all__ = ["MYOCARDIUM_G_PER_ML", "Ventricle", "ventricle_function"]

#: Density of myocardium used by convention for the mass.
MYOCARDIUM_G_PER_ML = 1.05


@dataclass(frozen=True)
class Ventricle:
    """``volumes_ml`` per frame. End diastole and end systole are the frames of the largest and the
    smallest volume. ``output_l_min`` is None without a heart rate, the masses without a
    myocardium label."""

    volumes_ml: np.ndarray
    ed_frame: int
    es_frame: int
    edv_ml: float
    esv_ml: float
    stroke_ml: float
    ejection_fraction: float
    output_l_min: float | None
    mass_ed_g: float | None
    mass_es_g: float | None


def ventricle_function(
    labels: Any,
    affine: Any,
    *,
    blood: int,
    myocardium: int | None = None,
    heart_rate_bpm: float | None = None,
) -> Ventricle:
    """The function of one ventricle from ``labels (X, Y, Z, T)``: ``blood`` is its cavity's label
    and ``myocardium`` its wall's. Volumes are voxel counts times the voxel volume of ``affine``
    (summation of disks: the slice step of the affine includes any gap)."""
    voxel = abs(float(np.linalg.det(check_labels(labels, affine, 4)[:3, :3]))) / 1000
    if heart_rate_bpm is not None and not heart_rate_bpm > 0:
        raise ValueError(f"heart_rate_bpm must be positive, got {heart_rate_bpm}")
    frames = (labels == blood).sum((0, 1, 2)).cpu().numpy()
    if not frames.all():
        raise ValueError(
            f"label {blood} is absent from frames {np.flatnonzero(frames == 0).tolist()}"
        )
    volumes = frames * voxel
    ed, es = int(volumes.argmax()), int(volumes.argmin())
    edv, esv = float(volumes[ed]), float(volumes[es])
    masses: list[float | None] = [None, None]
    if myocardium is not None:
        wall = (labels == myocardium).sum((0, 1, 2)).cpu().numpy()
        if not wall.all():
            raise ValueError(f"label {myocardium} is absent from some frames")
        masses = [float(wall[f]) * voxel * MYOCARDIUM_G_PER_ML for f in (ed, es)]
    return Ventricle(
        volumes_ml=volumes,
        ed_frame=ed,
        es_frame=es,
        edv_ml=edv,
        esv_ml=esv,
        stroke_ml=edv - esv,
        ejection_fraction=(edv - esv) / edv,
        output_l_min=None if heart_rate_bpm is None else (edv - esv) * heart_rate_bpm / 1000,
        mass_ed_g=masses[0],
        mass_es_g=masses[1],
    )
