"""Measured values in the place of assumptions of the patient twin, when asked for. SIMULATED data.

The tables of ``patient_twin``, ``tissue_flow`` and ``tissue_micro`` hold assumptions where no source had been read. This module holds what was
found since, each number read in the abstract or the text of its DOI. Nothing uses it by itself, so that every default keeps its bits:

* :func:`with_published` changes T1, T2, density and ADC of a rendered patient at 3 T;
* :data:`PERFUSION`, :data:`CBF`, :data:`PERMEABILITY` and :data:`ANISOTROPY` go where those tables are used: ``ivim(fraction=)``,
  ``asl_pair(cbf=)``, ``uptake(permeability=)``, ``diffusion_tensor(anisotropy=)``. A tissue without a measurement keeps the assumption there;
  :data:`FOUND` says which ones have one;
* :func:`brain_t1_scale` gives a brain at 3 T the T1 of :data:`BRAIN_T1`: ``PatientSpec(tissue_scale=brain_t1_scale())``.

What was looked for and not found is listed in ``docs/patient-twin.md``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io import tissue_flow, tissue_micro
from spectramr_io.patient_twin import tissue_table
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import MAP_NAMES, stack, tissue_mask

__all__ = [
    "ANISOTROPY", "BRAIN_T1", "CBF", "FIELD_T", "FOUND", "PERFUSION", "PERMEABILITY", "TISSUE", "Published", "brain_t1_scale",
    "with_published",
]  # fmt: skip

FIELD_T = 3.0
_FIELDS = {"t1": "t1_ms", "t2": "t2_ms", "pd": "pd", "adc": "adc"}


@dataclass(frozen=True)
class Published:
    """``value`` of ``quantity`` (``t1`` and ``t2`` in ms, ``pd``, ``adc`` in mm^2/s) of a tissue, or, with ``host``, its ratio to that tissue. ``row`` is the
    name in ``tissue_table`` whose value it replaces, for one ``stage`` of the disease or for all. ``status``: ``source`` or ``derived`` from it."""

    tissue: str
    quantity: str
    value: float
    doi: str
    note: str
    status: str = "source"
    host: str | None = None
    row: str | None = None
    stage: str | None = None


_BAZELAIRE = "10.1148/radiol.2303021331"
_PANDA = "10.1148/radiol.2019181705"
_OROS = "10.3389/fneur.2019.01333"
_CHEN = "10.1148/radiol.2016152037"
_UGANDER = "10.1016/j.jcmg.2012.01.016"
_DASTIDAR = "10.1007/s10554-018-1467-1"
_KIDNEY = "10.1002/mrm.30396"
_FETAL = "10.1038/s41598-024-73902-x"
_ONE = "one patient; water content over that of the other side"

TISSUE = (
    Published("spleen", "t1", 1328.0, _BAZELAIRE, "six volunteers, SD 31; the value held before, now read"),
    Published("spleen", "t2", 61.0, _BAZELAIRE, "SD 9; the value held before, now read"),
    Published("lung", "t1", 1002.0, "10.1002/jmri.25487", "nine volunteers, SD 82"),
    Published("prostate_transition", "t1", 1800.0, _PANDA, "67 men, fingerprinting, SD 150"),
    Published("prostate_transition", "t2", 65.0, _PANDA, "67 men, fingerprinting, SD 22"),
    Published("prostate_transition", "adc", 1.13e-3, _PANDA, "67 men, b up to 1400 s/mm^2, SD 0.19e-3"),
    Published("spleen", "adc", 0.83e-3, "10.1148/radiol.13130819", "middle of six scanners, 0.775 to 0.888e-3", "derived"),
    Published("liver", "adc", 1.32e-3, "10.1002/jmri.23519", "78 people without fat, b = 0 and 1000 s/mm^2, SD 0.23e-3"),
    Published("renal_cortex", "adc", 2.38e-3, _KIDNEY, "16 volunteers, median at a diffusion time of 24 ms; flow included"),
    Published("renal_medulla", "adc", 2.28e-3, _KIDNEY, "16 volunteers, median at a diffusion time of 24 ms; flow included"),
    Published("marrow", "adc", 0.60e-3, "10.1016/j.mri.2014.07.009", "first lumbar vertebra, fat suppressed, SD 0.09e-3"),
    Published("placenta", "adc", 1.94e-3, _FETAL, "103 pregnancies of 20 to 38 weeks, b up to 700 s/mm^2, SD 0.11e-3"),
    Published("fetal_white_matter", "adc", 1.64e-3, _FETAL, "the same, frontal, SD 0.08e-3"),
    Published("tumour_rim", "pd", 80.3 / 69.8, _OROS, f"active tumour, {_ONE}", "derived", "white_matter"),
    Published("oedema", "pd", 77.2 / 69.8, _OROS, _ONE, "derived", "white_matter"),
    Published("stroke", "pd", 89.5 / 82.5, _OROS, f"cortex at 4.5 days, {_ONE}", "derived", "the host", "stroke_subacute", "subacute"),
    Published("liver_lesion", "t1", 1673 / 840, _CHEN, "metastases of adenocarcinoma, among six patients with focal lesions", "derived", "liver"),
    Published("liver_lesion", "t2", 43 / 28, _CHEN, "metastases of adenocarcinoma, among six patients with focal lesions", "derived", "liver"),
    Published("infarct", "t1", 1168 / 1054, _DASTIDAR, "30 patients on day 2, 1.5 T, not viable", "derived", "myocardium", "infarct_acute", "acute"),
    Published("infarct", "t1", 1206 / 1031, _DASTIDAR, "30 patients after a year, 1.5 T, not viable", "derived", "myocardium", "infarct_chronic", "chronic"),
    Published("infarct", "t2", 56.7 / 43.4, "10.1161/circimaging.112.973222", "62 patients at 48 h, 1.5 T", "derived", "myocardium", "infarct_acute", "acute"),
    Published("infarct_oedema", "t1", 1133 / 915, _UGANDER, "nine dogs, area at risk after 4 h", "derived", "myocardium"),
    Published("infarct_oedema", "t2", 71 / 49, _UGANDER, "nine dogs, area at risk after 4 h", "derived", "myocardium"),
)  # fmt: skip

_WRIGHT = "10.1007/s10334-008-0104-8"
#: T1 of the brain at 3 T by one method, inversion-prepared gradient echoes, of the study that the twin has its values at 1.5 and
#: 7 T from. The twin holds saturation recovery at 3 T, whose grey matter relaxes faster. The cerebellum was not measured.
BRAIN_T1 = (
    Published("white_matter", "t1", 838.0, _WRIGHT, "SD 50"),
    Published("cortical_grey", "t1", 1607.0, _WRIGHT, "SD 112"),
    Published("deep_grey", "t1", (1332.0 + 1395.0) / 2, _WRIGHT, "mean of putamen (SD 68) and head of the caudate (SD 49)", "derived"),
)  # fmt: skip


def _k(fa: float) -> float:
    """The anisotropy of ``diffusion_tensor``, whose axes hold ``1 + 2 k``, ``1 - k`` and ``1 - k``, for a fractional anisotropy."""
    return fa / math.sqrt(3 - 2 * fa * fa)


#: ``{table: {tissue: (value, DOI, note)}}`` of the measured ones.
FOUND: dict[str, dict[str, tuple[Any, str, str]]] = {
    "PERFUSION": {
        "tumour_rim": (0.127, "10.3174/ajnr.a3686", "16 high-grade gliomas, where it is largest; 0.061 on the other side"),
        "marrow": (0.14, "10.1016/j.mri.2014.07.009", "seven volunteers; its D* is 0.028 mm^2/s"),
        "renal_cortex": (0.21, _KIDNEY, "median at a diffusion time of 24 ms"),
        "renal_medulla": (0.15, _KIDNEY, "median at a diffusion time of 24 ms"),
    },
    "CBF": {
        "cortical_grey": (50.0, "10.1002/jmri.26773", "twelve volunteers, PET scaled by phase contrast, SD 7"),
        "white_matter": (23.0, "10.1002/jmri.26773", "the same, SD 3"),
        "ms_enhancing": (22.9, "10.1097/rli.0b013e31823bfc97", "19 patients, per 100 ml, SD 22.7"),
    },
    "PERMEABILITY": {
        "tumour_rim": ((0.072, 0.3, 0.05), "10.3171/2014.5.jns132279",
                       "K^trans the mean of two group medians, 0.053 and 0.091 1/min, of 43 glioblastomas; v_e and v_p assumed"),
        "ms_enhancing": ((0.0098, 0.2, 0.0118), "10.1097/rli.0b013e31823bfc97",
                         "permeability times surface, and the blood volume for v_p; v_e assumed"),
        "muscle": ((0.06, 0.32, 0.03), "10.1016/j.mri.2020.01.010", "neck, medians with a population input; v_p assumed"),
    },
    "ANISOTROPY": {
        "myocardium": (_k(0.36), "10.1148/radiol.2021203208", "fractional anisotropy 0.36, remote, 30 patients"),
        "infarct": (_k(0.25), "10.1148/radiol.2021203208", "fractional anisotropy 0.25, day 5"),
    },
}  # fmt: skip


def _merged(name: str, assumed: Mapping[str, Any]) -> dict[str, Any]:
    return {**assumed, **{tissue: row[0] for tissue, row in FOUND[name].items()}}


PERFUSION: dict[str, float] = _merged("PERFUSION", tissue_flow.PERFUSION)
CBF: dict[str, float] = _merged("CBF", tissue_flow.CBF)
PERMEABILITY: dict[str, tuple[float, float, float]] = _merged("PERMEABILITY", tissue_micro.PERMEABILITY)  # fmt: skip
ANISOTROPY: dict[str, float] = _merged("ANISOTROPY", tissue_micro.ANISOTROPY)


def _default(p: Published, table: list[dict]) -> float:
    """What the twin holds; the middle of the range where a lesion draws from one."""
    want = (f"{p.quantity}_ratio", f"{p.quantity}_ratio_low", f"{p.quantity}_ratio_high")
    names = (p.quantity,) if p.host is None else want
    held = [
        float(r["value"]) for r in table
        if r["name"] == (p.row or p.tissue) and r["quantity"] in names and r["field_t"] == FIELD_T
    ]  # fmt: skip
    # The table counts ADC in 1e-3 mm^2/s.
    unit = 1e-3 if p.host is None and p.quantity == "adc" else 1.0
    return unit * sum(held) / len(held)


def brain_t1_scale(
    field_t: float = FIELD_T,
) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    """The ``tissue_scale`` of ``PatientSpec`` that brings the T1 of a brain to :data:`BRAIN_T1`. The patient's own deviation stays,
    and a lesion follows its host. A field other than 3 T is refused: the twin holds that study there already, or no source."""
    if field_t != FIELD_T:
        raise ValueError(
            f"brain_t1_scale: the values are those of {FIELD_T:g} T, not {field_t:g} T"
        )
    table = tissue_table()
    return tuple((p.tissue, (p.value / _default(p, table), 1.0, 1.0, 1.0)) for p in BRAIN_T1)


def with_published(maps: Any) -> Any:
    """A rendered patient (a slice, a Slab or the slices of a volume) with the values of :data:`TISSUE`. Each cell is scaled by published
    over held value, so the patient's own deviation stays, and a lesion follows its host. ``record["published"]`` lists what changed."""
    import torch

    volume, restore = stack(maps, "with_published")
    record = volume.record
    if "pathology" not in record or "pools" in record:
        raise ValueError(
            "with_published: needs the maps of render_patient or render_volume, as they come"
        )
    if "published" in record:
        raise ValueError("with_published: these maps hold the published values already")
    if float(volume.field_t) != FIELD_T:
        raise ValueError(
            f"with_published: the values are those of {FIELD_T:g} T, not {volume.field_t:g} T"
        )
    fields = {n: getattr(volume, n) for n in MAP_NAMES}
    note, factors, table = [], {}, tissue_table()
    # Tissues before lesions, which take the factor of their host along.
    for p in sorted(TISSUE, key=lambda p: p.host is not None):
        at = tissue_mask(volume, p.tissue)
        if (p.stage not in (None, record.get("stage"))) or not bool(at.any()):
            continue
        if p.quantity == "adc" and not volume.adc_known:
            continue
        factor = factors[p.tissue, p.quantity] = p.value / _default(p, table)
        note.append(asdict(p))
        name = _FIELDS[p.quantity]
        fields[name] = torch.where(at, fields[name] * factor, fields[name])
    if ("liver", "adc") in factors:
        lesion = tissue_mask(volume, "liver_lesion")
        fields["adc"] = torch.where(lesion, fields["adc"] * factors["liver", "adc"], fields["adc"])
    out: TissueMaps = replace(volume, **fields)
    return restore(out, lambda r: {**r, "published": note})
