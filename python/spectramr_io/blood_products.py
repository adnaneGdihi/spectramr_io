"""Tissue that a magnetic field finds: blood by its age, calcium and iron. SIMULATED.

A row of :data:`MAGNETIC` holds what a lesion of that label does to T1, T2, PD and ADC, over white matter, its
susceptibility over that of the tissue around it, and how much of that is clumped, which makes R2'. Blood
products are paramagnetic (above 0), calcium is diamagnetic (below 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "HAEMOSIDERIN", "MAGNETIC", "R2_PER_PPM", "STAGES", "Magnetic", "chi_ppm", "magnetic_table",
    "r2_prime_per_s", "stage_of",
]  # fmt: skip

#: R2' in 1/s at 3 T for each ppm of susceptibility: 142 +- 24 in the iron-rich deep nuclei of healthy people
#: (10.1002/mrm.70034). For blood and calcium that slope is an ASSUMPTION, and so is its growth with the field.
R2_PER_PPM = 142.0

_ICH = "10.1002/jmri.25143"
_CALCIUM = "10.1038/s41598-023-30745-2"
_IRON = "10.1016/j.neuroimage.2012.05.049"


@dataclass(frozen=True)
class Magnetic:
    """``chi`` in ppm over the tissue around, read in ``doi`` (an ASSUMPTION without one); ``clumped``, the share
    of it that dephases a voxel: 1 for blood in cells or in deposits, less where it is dissolved. ``t1`` to
    ``adc`` are ratios to white matter, ASSUMPTIONS; None for tissue that keeps its own."""

    chi: float
    t1: float | None = None
    t2: float | None = None
    pd: float | None = None
    adc: float | None = None
    clumped: float = 1.0
    doi: str | None = None

    def ratios(self) -> dict[str, float]:
        """``t1``, ``t2``, ``pd``, ``adc`` over white matter."""
        out = {q: getattr(self, q) for q in ("t1", "t2", "pd", "adc")}
        if None in out.values():
            raise ValueError("this tissue keeps the relaxation of its own cells")
        return out


HAEMOSIDERIN = "haemosiderin"
#: Susceptibility of haematomas of 42 patients by stage, 0.57, 1.30, 1.14, 0.40 and 0.71 ppm (10.1002/jmri.25143);
#: that of the chronic stage is given to its rim, the fluid inside has none. Whether T1 and T2 are longer or
#: shorter than those of the brain follows Bradley 1993 (10.1148/radiology.189.1.8372185), by how much is an
#: ASSUMPTION. A microbleed is taken as haemosiderin. Calcium: -0.208 ppm in the walls of intracranial arteries
#: (10.1038/s41598-023-30745-2). Iron: means of 13 brains (10.1016/j.neuroimage.2012.05.049).
MAGNETIC = {
    "haemorrhage_hyperacute": Magnetic(0.57, 1.3, 1.5, 1.15, 0.8, doi=_ICH),
    "haemorrhage_acute": Magnetic(1.30, 1.3, 0.6, 1.0, 0.7, doi=_ICH),
    "haemorrhage_early_subacute": Magnetic(1.14, 0.45, 0.55, 1.0, 0.7, doi=_ICH),
    "haemorrhage_late_subacute": Magnetic(0.40, 0.45, 2.0, 1.2, 1.5, clumped=0.2, doi=_ICH),
    "haemorrhage_chronic": Magnetic(0.0, 3.0, 5.0, 1.3, 3.0),
    HAEMOSIDERIN: Magnetic(0.71, 1.1, 0.5, 0.9, 1.0, doi=_ICH),
    "microbleed": Magnetic(0.71, 1.1, 0.5, 0.9, 1.0),
    "cavernoma": Magnetic(0.4, clumped=0.5),
    "cavernoma_rim": Magnetic(0.71),
    "calcification": Magnetic(-0.208, 1.0, 0.6, 0.35, 0.8, doi=_CALCIUM),
    "globus_pallidus": Magnetic(0.155, doi=_IRON),
    "putamen": Magnetic(0.129, doi=_IRON),
    "caudate": Magnetic(0.078, doi=_IRON),
    "thalamus": Magnetic(0.012, doi=_IRON),
}

#: ``(first day, label)`` of the stages of a haemorrhage, in the limits of 10.1002/jmri.25143.
STAGES = (
    (0.0, "haemorrhage_hyperacute"),
    (1.0, "haemorrhage_acute"),
    (3.0, "haemorrhage_early_subacute"),
    (7.0, "haemorrhage_late_subacute"),
    (14.0, "haemorrhage_chronic"),
)


def stage_of(age_days: float) -> str:
    """The label of blood that left its vessel ``age_days`` ago."""
    if not (math.isfinite(age_days) and age_days >= 0):
        raise ValueError(f"the age of blood must be finite and not negative, got {age_days} days")
    return next(name for first, name in reversed(STAGES) if age_days >= first)


def chi_ppm(label: str, record: dict) -> float:
    """The susceptibility of ``label`` in maps of ``record``, ppm over the tissue around: what
    ``record["susceptibility_ppm"]`` says, else that of :data:`MAGNETIC`, else 0."""
    own = record.get("susceptibility_ppm", {})
    if label in own:
        return float(own[label])
    return MAGNETIC[label].chi if label in MAGNETIC else 0.0


def r2_prime_per_s(label: str, record: dict, field_t: float) -> float:
    """The R2' that the susceptibility of ``label`` makes at ``field_t``, 1/s."""
    row = MAGNETIC[label]
    return R2_PER_PPM * abs(chi_ppm(label, record)) * row.clumped * float(field_t) / 3.0


def magnetic_table() -> list[dict]:
    """Every value of :data:`MAGNETIC` with its status, in the columns of ``patient_twin.tissue_table``."""
    out = []
    for name, row in MAGNETIC.items():
        where = {"name": name, "field_t": 3.0}
        status = "assumption" if row.doi is None else "source"
        chi = {"quantity": "chi", "value": row.chi, "unit": "ppm", "status": status}
        out.append({**where, **chi, "reference": row.doi or ""})
        ratios = {f"{q}_ratio": getattr(row, q) for q in ("t1", "t2", "pd", "adc")}
        for quantity, value in {**ratios, "clumped": row.clumped}.items():
            if value is not None:
                entry = {"quantity": quantity, "value": value, "unit": "1"}
                out.append({**where, **entry, "status": "assumption", "reference": ""})
    slope = {"quantity": "r2_prime_slope", "value": R2_PER_PPM, "unit": "1/s/ppm"}
    out.append({"name": "deep_grey", "field_t": 3.0, **slope, "status": "source",
                "reference": "10.1002/mrm.70034"})  # fmt: skip
    return out
