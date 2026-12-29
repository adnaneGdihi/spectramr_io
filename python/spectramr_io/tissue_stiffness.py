"""The complex shear modulus of each tissue, for ``elastic_wave``. SIMULATED.

Brain values are the pooled ones of a meta-analysis at 40 to 90 Hz (doi:10.1063/5.0277950), interpolated in frequency. Others were read at one
frequency, or are ASSUMPTIONS, and go with the frequency as ``(f / 60)^0.5`` (an ASSUMPTION; soft tissue lies between springs and dashpots).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from spectramr_io.tissue_ops import NUCLEI

__all__ = ["TABLE", "Modulus", "Row", "modulus"]


@dataclass(frozen=True)
class Modulus:
    """``storage`` and ``loss`` in Pa at the frequency asked for."""

    storage: float
    loss: float
    status: str
    doi: str | None


def _measured(row: Row, frequency: float) -> list[float]:
    """Between the frequencies of the study, and nowhere else."""
    if not row.hz[0] <= frequency <= row.hz[-1]:
        raise ValueError(
            f"tissue_stiffness: the brain was measured at {row.hz[0]:g} to {row.hz[-1]:g} Hz, not {frequency:g}; give stiffness="
        )
    return [1e3 * float(np.interp(frequency, row.hz, kpa)) for kpa in (row.storage, row.loss)]


def _root(row: Row, frequency: float) -> list[float]:
    """From one frequency on with its square root. ASSUMPTION."""
    grow = 1e3 * math.sqrt(frequency / row.hz[0])
    return [kpa[0] * grow for kpa in (row.storage, row.loss)]


def _same(row: Row, frequency: float) -> list[float]:
    return [1e3 * kpa[0] for kpa in (row.storage, row.loss)]


@dataclass(frozen=True)
class Row:
    """``storage`` and ``loss`` in kPa at ``hz``, and the ``rule`` that takes them to another frequency."""

    storage: tuple[float, ...]
    loss: tuple[float, ...]
    hz: tuple[float, ...]
    rule: Callable[[Row, float], list[float]]
    status: str = "assumption"
    doi: str | None = None


def _one(storage: float, loss: float, hz: float = 60.0, status: str = "assumption", doi: str | None = None) -> Row:  # fmt: skip
    return Row((storage,), (loss,), (hz,), _root, status, doi)


_META, _BREAST = "10.1063/5.0277950", "10.12659/msm.952112"
_HZ = (40.0, 50.0, 60.0, 80.0, 90.0)
_GREY = Row((1.41, 1.88, 2.01, 2.36, 2.73), (0.71, 1.10, 0.96, 1.15, 1.72), _HZ, _measured, "source", _META)  # fmt: skip
_WHITE = Row((1.56, 2.07, 2.10, 2.43, 2.53), (0.68, 1.23, 1.05, 1.18, 1.69), _HZ, _measured, "source", _META)  # fmt: skip
#: Fluid carries no shear wave and bone moves as one: a very soft, damped stand-in for the first and a stiff one for the second. ASSUMPTION.
_FLUID, _HARD = Row((0.3,), (0.3,), (60.0,), _same), Row((40.0,), (8.0,), (60.0,), _same)
_CAVITIES = ("bile", "ascites", "renal_cyst", "hydronephrosis", "dilated_duct")
TABLE: dict[str, Row] = {
    "cortical_grey": _GREY,
    "deep_grey": _GREY,
    "white_matter": _WHITE,
    **dict.fromkeys(("cerebellum_brainstem", *NUCLEI), replace(_GREY, status="assumption")),
    "oedema": replace(_WHITE, status="assumption"),
    "ms_lesion": replace(_WHITE, status="assumption"),
    "tumour_rim": _one(1.40, 0.66, 50.0, "source", _META),
    "tumour_core": _one(0.8, 0.4, 50.0),
    "stroke": _one(1.4, 0.7),
    "spleen": _one(4.5, 1.4, 60.0, "derived", "10.1007/s00247-024-06107-z"),
    "liver": _one(2.1, 0.5),
    "liver_lesion": _one(6.0, 1.5),
    "fatty_liver": _one(2.1, 0.5),
    "renal_cortex": _one(4.0, 1.5),
    "renal_medulla": _one(4.0, 1.5),
    "pancreas": _one(1.2, 0.4),
    "muscle": _one(3.0, 1.5),
    "fibroglandular": _one(2.9, 0.9, 60.0, "derived", _BREAST),
    "fat": _one(1.8, 0.6, 60.0, "derived", _BREAST),
    "breast_cancer": _one(8.0, 3.0),
    "cirrhotic_liver": _one(6.5, 1.6),
    "liver_metastasis": _one(6.0, 1.5),
    "haemangioma": _one(2.7, 0.6),
    "renal_cancer": _one(6.0, 2.0),
    "pancreatic_cancer": _one(4.5, 1.5),
    "adrenal": _one(2.0, 0.6),
    **dict.fromkeys(("csf", "ventricle", "blood", "fluid", "urine", "amniotic_fluid", "bowel", *_CAVITIES), _FLUID),
    **dict.fromkeys(("bone", "marrow", "vertebral_marrow", "cartilage", "nucleus_pulposus", "annulus_fibrosus", "gallstone"), _HARD),
}  # fmt: skip


def modulus(
    tissue: str, frequency: float, stiffness: Mapping[str, tuple[float, float]] | None = None
) -> Modulus:
    """The shear modulus of ``tissue`` at ``frequency`` Hz. ``stiffness`` ``{tissue: (storage, loss) in Pa}`` replaces or adds one."""
    if tissue in (stiffness or {}):
        storage, loss = (float(v) for v in (stiffness or {})[tissue])
        if not (storage > 0 and loss >= 0 and math.isfinite(storage + loss)):
            raise ValueError(f"tissue_stiffness: {tissue} needs storage > 0 and loss >= 0 in Pa")
        return Modulus(storage, loss, "given", None)
    row = TABLE.get(tissue)
    if row is None:
        raise ValueError(
            f"tissue_stiffness: no stiffness is held for {tissue!r}; give {{{tissue!r}: (storage, loss)}} in Pa with stiffness="
        )
    storage, loss = row.rule(row, frequency)
    return Modulus(storage, loss, row.status, row.doi)
