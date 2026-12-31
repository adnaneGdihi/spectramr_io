"""How the organs of an abdomen and a pelvis, and the lesions in them, take up contrast agent and blood. SIMULATED.

Every number is an ASSUMPTION, chosen so that the order of the curves is that of a clinical series: a cancer of the kidney brighter than
the liver in the first minute and paler later, a haemangioma that fills over minutes, a metastasis and a cancer of the pancreas below the tissue
around them, and no change in a cyst, a stone or a collection of fluid. The liver's two blood supplies are one here, and there is no excretion.

The lesions are part of the default tables of ``tissue_micro`` and ``tissue_flow``. The healthy organs are not, so that an earlier patient keeps
its values: give :data:`PERMEABILITY` to ``uptake``, :data:`PERFUSION` to ``ivim`` and :data:`CBF` to ``asl_pair`` to have both.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "AVASCULAR",
    "CBF",
    "LESIONS",
    "ORGANS",
    "PERFUSION",
    "PERMEABILITY",
    "WITHOUT_VALUE",
    "Vessels",
    "blood_flow",
    "fractions",
    "permeability",
]  # fmt: skip


class Vessels(NamedTuple):
    """``ktrans`` in 1/min, ``ve`` and ``vp`` as shares of the tissue, ``flow`` in ml / 100 g / min and the IVIM ``fraction``."""

    ktrans: float
    ve: float
    vp: float
    flow: float
    fraction: float


ORGANS = {
    "liver": Vessels(0.30, 0.26, 0.10, 110.0, 0.20),
    "spleen": Vessels(0.80, 0.25, 0.20, 150.0, 0.12),
    "renal_cortex": Vessels(1.20, 0.30, 0.25, 300.0, 0.20),
    "renal_medulla": Vessels(0.40, 0.30, 0.12, 80.0, 0.12),
    "pancreas": Vessels(0.70, 0.25, 0.13, 120.0, 0.18),
    "adrenal": Vessels(0.60, 0.25, 0.12, 120.0, 0.12),
    "bowel": Vessels(0.30, 0.25, 0.08, 50.0, 0.10),
    "prostate_peripheral": Vessels(0.12, 0.25, 0.03, 20.0, 0.05),
    "prostate_transition": Vessels(0.20, 0.25, 0.05, 30.0, 0.07),
    "myometrium": Vessels(0.40, 0.30, 0.10, 90.0, 0.12),
    "junctional_zone": Vessels(0.20, 0.25, 0.06, 60.0, 0.08),
    "endometrium": Vessels(0.18, 0.30, 0.05, 50.0, 0.08),
    "cervix": Vessels(0.18, 0.30, 0.05, 40.0, 0.07),
    "ovary": Vessels(0.20, 0.30, 0.05, 40.0, 0.07),
}
LESIONS = {
    "renal_cancer": Vessels(1.20, 0.16, 0.22, 200.0, 0.18),
    "cirrhotic_liver": Vessels(0.20, 0.34, 0.08, 80.0, 0.14),
    "liver_metastasis": Vessels(0.05, 0.30, 0.02, 30.0, 0.06),
    "haemangioma": Vessels(0.09, 0.65, 0.03, 40.0, 0.10),
    "pancreatic_cancer": Vessels(0.08, 0.35, 0.03, 35.0, 0.07),
    "prostate_hyperplasia": Vessels(0.28, 0.28, 0.06, 45.0, 0.08),
    "fibroid": Vessels(0.25, 0.28, 0.07, 60.0, 0.09),
    "endometrial_cancer": Vessels(0.12, 0.25, 0.04, 45.0, 0.06),
}
#: Lesions that hold no vessels: they are in none of the tables.
AVASCULAR = (
    "renal_cyst", "hydronephrosis", "ascites", "gallstone", "dilated_duct", "ovarian_cyst",
)  # fmt: skip

#: Tissues of a trunk without a value here. The tables below state 0 for them, which is a gap and no finding: a cancer of the prostate and
#: marrow do enhance. Give rows of your own where they matter.
WITHOUT_VALUE = (
    "blood", "fatty_liver", "ligament", "liver_lesion", "lung", "marrow", "muscle", "prostate_cancer", "seminal_vesicle", "vertebral_marrow",
)  # fmt: skip
_ALL = ORGANS | LESIONS | dict.fromkeys(WITHOUT_VALUE, Vessels(0.0, 1.0, 0.0, 0.0, 0.0))


def permeability(rows: dict[str, Vessels]) -> dict[str, tuple[float, float, float]]:
    """``{tissue: (ktrans, ve, vp)}``, the argument of ``tissue_micro.uptake``."""
    return {name: v[:3] for name, v in rows.items()}


def blood_flow(rows: dict[str, Vessels]) -> dict[str, float]:
    """``{tissue: ml / 100 g / min}``, the argument of ``tissue_flow.asl_pair``."""
    return {name: v.flow for name, v in rows.items()}


def fractions(rows: dict[str, Vessels]) -> dict[str, float]:
    """``{tissue: share of blood}``, the argument of ``tissue_flow.ivim``."""
    return {name: v.fraction for name, v in rows.items()}


PERMEABILITY = permeability(_ALL)
CBF = blood_flow(_ALL)
PERFUSION = fractions(_ALL)
