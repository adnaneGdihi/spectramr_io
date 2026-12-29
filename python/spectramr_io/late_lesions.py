"""The lesions of the later diseases of the head, the spine, the neck and the joints in one table: their labels, and what the
modules of flow, uptake, diffusion and susceptibility hold for each. Every number is an ASSUMPTION, set beside those of
the lesions the modules had. SIMULATED.
"""

from __future__ import annotations

from dataclasses import dataclass

from spectramr_io.blood_products import STAGES

__all__ = ["DISEASES", "LESIONS", "PUSHING", "REPLACING", "Late", "column"]

#: Pathology to its labels; () for a change of the whole organ.
DISEASES = {
    "meningioma": ("meningioma", "oedema"),
    "subdural_haematoma": tuple(name for _, name in STAGES),
    "hydrocephalus": (),
    "abscess": ("abscess_rim", "abscess_core", "oedema"),
    "metastases": ("metastasis", "oedema"),
    "cavernoma": ("cavernoma", "cavernoma_rim"),
    "epilepsy_sclerosis": ("hippocampal_sclerosis",),
}
#: Diseases that push the brain aside.
PUSHING = ("meningioma", "subdural_haematoma", "abscess")
#: Lesions that stand in the place of the tissue and of any other lesion.
REPLACING = ("meningioma", "abscess_rim", "abscess_core", "metastasis", "cavernoma", "cavernoma_rim")


@dataclass(frozen=True)
class Late:
    """A lesion that ``grew_in`` a tissue: the perfusion ``fraction``, blood ``flow`` (ml / 100 g / min), blood
    ``volume`` (ml / 100 g), ``transit`` of labelled blood (s), uptake of agent (K^trans 1/min, v_e, v_p),
    ``kurtosis`` and anisotropy ``k``."""

    grew_in: str
    fraction: float | None = None
    flow: float | None = None
    volume: float | None = None
    transit: float | None = None
    uptake: tuple[float, float, float] | None = None
    kurtosis: float | None = None
    k: float | None = None


#: A meningioma is fed by dural arteries and has no barrier, so it takes up most; pus and old blood take up nothing.
LESIONS = {
    "meningioma": Late("white_matter", 0.12, 120.0, 11.0, 1.3, (0.35, 0.4, 0.08), 0.7),
    "abscess_rim": Late("white_matter", 0.05, 30.0, 3.0, 1.6, (0.15, 0.25, 0.03), 0.6),
    "abscess_core": Late("white_matter", 0.0, 0.0, 0.0, 2.5, (0.0, 0.1, 0.0), 0.9),
    "metastasis": Late("white_matter", 0.08, 60.0, 5.0, 1.5, (0.2, 0.3, 0.04), 0.6),
    "cavernoma": Late("white_matter", 0.01, 5.0, 3.0, 3.0, (0.002, 0.2, 0.03)),
    "cavernoma_rim": Late("white_matter", 0.0, 2.0, 0.5, 3.0, (0.0, 0.1, 0.005)),
    "hippocampal_sclerosis": Late("deep_grey", 0.04, 35.0, 3.0, 1.5, (0.0, 0.2, 0.03), 0.5, 0.05),
}


def column(name: str) -> dict:
    """``{label: value}`` of one field of :class:`Late`, without the lesions that have none."""
    return {k: v for k, row in LESIONS.items() if (v := getattr(row, name)) is not None}
