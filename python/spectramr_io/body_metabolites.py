"""Metabolites outside the adult brain, as rows for ``metabolites``: breast, shoulder, spine, neck and fetus. SIMULATED.

What was read: choline of the healthy breast (doi:10.1002/jmri.23748, 0.48 mmol/kg at 4 T; the same paper finds more than 1 in cancers) and
T1 and T2 of the creatine of muscle at 1.5 T (doi:10.1002/nbm.4266). All other amounts are ASSUMPTIONS: they are of the
size that such spectra have, and no study was read for them. Lipids inside muscle cells are not modelled.
"""

from __future__ import annotations

__all__ = ["BODY", "BODY_EMPTY"]

_BREAST, _MUSCLE = "10.1002/jmri.23748", "10.1002/nbm.4266"

#: Relaxation ``(T1 ms, T2 ms, status, DOIs)`` that differs from that of white matter.
_OWN = {"Cr": (1100.0, 140.0, "source", (_MUSCLE,))}
_MUSCULAR = {"Cr": (30.0, "assumption", None), "Cho": (1.0, "assumption", None)}
_CORD = {
    "NAA": (9.0, "assumption", None), "Cr": (5.5, "assumption", None), "Cho": (2.0, "assumption", None),
    "mI": (6.0, "assumption", None), "Glu": (5.0, "assumption", None),
}  # fmt: skip
#: In the third trimester NAA and creatine still rise and choline and inositol fall (doi:10.3174/ajnr.a4512): only that was read.
_FETAL = {
    "NAA": (3.0, "assumption", None), "Cr": (4.0, "assumption", None), "Cho": (3.0, "assumption", None),
    "mI": (8.0, "assumption", None), "Glu": (3.0, "assumption", None),
}  # fmt: skip

#: ``{tissue: ({name: (mM, status, DOI)}, relaxation)}``; relaxation not named is that of white matter, as an assumption.
BODY: dict[str, tuple[dict[str, tuple[float, str, str | None]], dict[str, tuple]]] = {
    "fibroglandular": ({"Cho": (0.48, "source", _BREAST)}, {}),
    "breast_cancer": ({"Cho": (2.0, "assumption", None)}, {}),
    "muscle": (_MUSCULAR, _OWN),
    "fetal_body": ({"Cr": (10.0, "assumption", None), "Cho": (2.0, "assumption", None)}, _OWN),
    "spinal_cord": (_CORD, {}),
    "thyroid": ({"Cho": (0.5, "assumption", None)}, {}),
    "placenta": ({"Cho": (1.0, "assumption", None)}, {}),
    "myometrium": ({"Cr": (3.0, "assumption", None), "Cho": (1.5, "assumption", None)}, {}),
    "fetal_white_matter": (_FETAL, {}),
    "fetal_grey_matter": (_FETAL, {}),
}
#: Tissues of those anatomies that show no metabolite here. ASSUMPTION: fluid and discs hold a little lactate.
BODY_EMPTY = (
    "cartilage", "cartilage_damage", "ligament", "ligament_tear", "tendon", "cuff_tear", "vertebral_marrow", "nucleus_pulposus",
    "annulus_fibrosus", "disc_degenerated", "disc_herniation", "amniotic_fluid",
)  # fmt: skip
