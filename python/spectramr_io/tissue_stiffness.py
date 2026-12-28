"""The complex shear modulus of each tissue, for ``elastic_wave``. SIMULATED.

Brain values are the pooled ones of a meta-analysis at 40 to 90 Hz (doi:10.1063/5.0277950), interpolated in frequency. Others were read at one
frequency, or are ASSUMPTIONS, and go with the frequency as ``(f / 60)^0.5`` (an ASSUMPTION; soft tissue lies between springs and dashpots).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from spectramr_io.tissue_ops import NUCLEI

__all__ = ["BRAIN", "OTHER", "Modulus", "modulus"]


@dataclass(frozen=True)
class Modulus:
    """``storage`` and ``loss`` in Pa at the frequency asked for."""

    storage: float
    loss: float
    status: str
    doi: str | None


_META = "10.1063/5.0277950"
_HZ = (40.0, 50.0, 60.0, 80.0, 90.0)
#: ``(storage, loss)`` in kPa at :data:`_HZ`.
BRAIN = {
    "grey": ((1.41, 1.88, 2.01, 2.36, 2.73), (0.71, 1.10, 0.96, 1.15, 1.72)),
    "white": ((1.56, 2.07, 2.10, 2.43, 2.53), (0.68, 1.23, 1.05, 1.18, 1.69)),
}
_KIND = {
    "cortical_grey": ("grey", "source"), "deep_grey": ("grey", "source"), "white_matter": ("white", "source"),
    "cerebellum_brainstem": ("grey", "assumption"), "oedema": ("white", "assumption"), "ms_lesion": ("white", "assumption"),
    **dict.fromkeys(NUCLEI, ("grey", "assumption")),
}  # fmt: skip
#: ``(storage, loss in kPa, Hz they hold at, status, DOI)``.
OTHER = {
    "tumour_rim": (1.40, 0.66, 50.0, "source", _META),
    "tumour_core": (0.8, 0.4, 50.0, "assumption", None),
    "stroke": (1.4, 0.7, 60.0, "assumption", None),
    "spleen": (4.5, 1.4, 60.0, "derived", "10.1007/s00247-024-06107-z"),
    "liver": (2.1, 0.5, 60.0, "assumption", None),
    "liver_lesion": (6.0, 1.5, 60.0, "assumption", None),
    "fatty_liver": (2.1, 0.5, 60.0, "assumption", None),
    "renal_cortex": (4.0, 1.5, 60.0, "assumption", None),
    "renal_medulla": (4.0, 1.5, 60.0, "assumption", None),
    "pancreas": (1.2, 0.4, 60.0, "assumption", None),
    "muscle": (3.0, 1.5, 60.0, "assumption", None),
    "fibroglandular": (2.9, 0.9, 60.0, "derived", "10.12659/msm.952112"),
    "fat": (1.8, 0.6, 60.0, "derived", "10.12659/msm.952112"),
    "breast_cancer": (8.0, 3.0, 60.0, "assumption", None),
}
#: Fluid carries no shear wave and bone moves as one: a very soft, damped stand-in for the first and a stiff one for the second. ASSUMPTION.
_FLUID = ("csf", "ventricle", "blood", "fluid", "urine", "amniotic_fluid", "bowel")
_HARD = ("bone", "marrow", "vertebral_marrow", "cartilage")
_ANY = {**dict.fromkeys(_FLUID, (0.3, 0.3)), **dict.fromkeys(_HARD, (40.0, 8.0))}


def modulus(
    tissue: str, frequency: float, stiffness: Mapping[str, tuple[float, float]] | None = None
) -> Modulus:
    """The shear modulus of ``tissue`` at ``frequency`` Hz. ``stiffness`` ``{tissue: (storage, loss) in Pa}`` replaces or adds one."""
    if tissue in (stiffness or {}):
        storage, loss = (float(v) for v in (stiffness or {})[tissue])
        if not (storage > 0 and loss >= 0 and math.isfinite(storage + loss)):
            raise ValueError(f"elastic_wave: {tissue} needs storage > 0 and loss >= 0 in Pa")
        return Modulus(storage, loss, "given", None)
    if tissue in _KIND:
        if not _HZ[0] <= frequency <= _HZ[-1]:
            raise ValueError(
                f"elastic_wave: the brain was measured at {_HZ[0]:g} to {_HZ[-1]:g} Hz, not {frequency:g}; give stiffness="
            )
        kind, status = _KIND[tissue]
        storage, loss = (1e3 * float(np.interp(frequency, _HZ, row)) for row in BRAIN[kind])
        return Modulus(storage, loss, status, _META)
    if tissue in OTHER:
        storage, loss, at, status, doi = OTHER[tissue]
        grow = 1e3 * math.sqrt(frequency / at)
        return Modulus(storage * grow, loss * grow, status, doi)
    if tissue in _ANY:
        storage, loss = _ANY[tissue]
        return Modulus(1e3 * storage, 1e3 * loss, "assumption", None)
    raise ValueError(
        f"elastic_wave: no stiffness is held for {tissue!r}; give {{{tissue!r}: (storage, loss)}} in Pa with stiffness="
    )
