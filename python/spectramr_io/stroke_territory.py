"""The territories of the arteries of the brain on tissue maps, and the ventricle beside an infarct.

The territories are those of the patient twin (``patient/stroke.rs``), half planes that are not an atlas; this module reads
them from the record of a rendered stroke. Runs on the device of the maps.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["beside", "territory_cells"]

_CEREBRUM = ("white_matter", "cortical_grey", "deep_grey")
#: What an infarct takes where the twin gives an artery no cerebral tissue.
_TISSUES = {"vertebrobasilar": ("cerebellum_brainstem",)}


@lru_cache(maxsize=16)
def _planes(name: str) -> tuple[tuple[float, ...], ...]:
    """``(nx, ny, d)`` of ``nx |x| / a + ny y / b <= d`` for the semi-axes ``a`` and ``b`` of a brain."""
    from spectramr_io.patient_twin import PatientSpec, render_patient

    spec = PatientSpec("brain", "stroke", 0, stage="chronic", territory=name)
    record = render_patient(spec, matrix=8, fov_mm=224.0, field_t=3.0).record
    side = 1.0 if record["side"] == "positive_x" else -1.0
    a, b, _ = record["pial_semi_axes_mm"]
    # The first plane keeps the infarct off the midline, in mm.
    return tuple((side * nx * a, ny * b, d) for nx, ny, d in record["territory_half_planes"][1:])


def territory_cells(maps: TissueMaps, base: TissueMaps, name: str, seed: int) -> Any:
    """Bool cells of the territory ``name``, or ``"own"`` for that of the rendered stroke ``maps``, in the tissue of ``base``: on the
    side of the lesion of ``maps``, or on one drawn from ``seed``."""
    from spectramr_io import _native
    from spectramr_io.vessel_flow import _positions

    record = maps.record
    if name == "own":
        if "territory" not in record:
            raise ValueError(
                "StrokeCourse: territory 'own' needs the maps of a rendered stroke; name an artery"
            )
        name = record["territory"]
    if "pial_semi_axes_mm" not in record:
        raise ValueError("StrokeCourse: a territory needs a brain of the patient twin")
    a, b, _ = record["pial_semi_axes_mm"]
    y, x = _positions(maps if maps.pd.ndim == 2 else _layer(maps))
    held = (maps.lesion >= 0.5).nonzero()
    if len(held):
        side = 1.0 if float(x[0][held[:, -1]].mean()) > 0 else -1.0
    else:
        side = 1.0 if _native.derive_seed(int(seed), "stroke_side", []) % 2 else -1.0
    inside = side * x > 0.5
    for nx, ny, d in _planes(name):
        inside = inside & (side * nx * x / a + ny * y / b <= d)
    cells = tissue_mask(base, *_TISSUES.get(name, _CEREBRUM)) & inside
    if not bool(cells.any()):
        raise ValueError(f"StrokeCourse: these slices hold no tissue of the territory {name}")
    return cells


def _layer(maps: TissueMaps) -> Any:
    from dataclasses import replace

    return replace(maps, pd=maps.pd[0])


def beside(maps: TissueMaps, centre: tuple[float, ...]) -> tuple[float, ...]:
    """The cell of the ventricles nearest to ``centre`` (cells), moved to the middle of the ventricle around it."""
    from spectramr_io.tissue_ops import spacing

    cells = tissue_mask(maps, "ventricle").nonzero().double()
    if not len(cells):
        raise ValueError("StrokeCourse: ventricle needs maps that hold a ventricle")
    size = cells.new_tensor(spacing(maps))
    apart = ((cells - cells.new_tensor(centre)) * size).norm(dim=1)
    near = cells[apart.argmin()]
    around = ((cells - near) * size).norm(dim=1) <= 12.0
    return tuple(cells[around].mean(0).tolist())
