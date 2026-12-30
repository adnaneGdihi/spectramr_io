"""The patient twin: seeded virtual patients as tissue maps, independent of any scanner.

Every patient is SIMULATED and supports no diagnostic claim. Values and their status are listed by
:func:`tissue_table`; ``docs/patient-twin.md`` gives the references and limits. A CPU device runs
the host sampler, a CUDA device the kernel; nothing is copied between them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.blood_products import HAEMOSIDERIN, STAGES
from spectramr_io.demographics import Demographics, options_of
from spectramr_io.disease_interaction import check_interaction
from spectramr_io.heart_function import HeartFunction
from spectramr_io.late_lesions import DISEASES
from spectramr_io.lung_breath import LungBreath, check_lungs
from spectramr_io.tissue_maps import TissueMaps, slab

__all__ = [
    "HEAD_HEIGHT_CV",
    "Disease",
    "HeartFunction",
    "LungBreath",
    "PatientSpec",
    "TissueMaps",
    "disease_masks",
    "list_details",
    "list_patients",
    "render_patient",
    "render_phases",
    "tissue_table",
]

#: The op's row in ``coverage.TENSOR_OPS``.
RENDER = "patient_twin:render"
#: The standard deviation of the height of a brain over its mean, from MRI of 35 young men in each of two
#: cohorts (110.7 +- 4.5 mm and 106.3 +- 6.1 mm), pooled: Tang et al. 2010,
#: doi:10.1016/j.neuroimage.2010.01.111.
HEAD_HEIGHT_CV = 0.05
#: The labels of the lesion of each pathology.
LESION_LABELS = {
    "multiple_sclerosis": ("ms_lesion", "ms_enhancing"),
    "stroke": ("stroke",),
    "tumour": ("tumour_rim", "tumour_core", "oedema"),
    "cartilage_damage": ("cartilage_damage",),
    "infarct": ("infarct", "infarct_oedema"),
    "liver_lesion": ("liver_lesion",),
    "fatty_liver": ("fatty_liver",),
    "cancer": ("prostate_cancer",),
    # A change of the whole organ marks no cells.
    "dementia": (),
    "hypertrophic_cardiomyopathy": (),
    "dilated_cardiomyopathy": (),
    "ligament_tear": ("ligament_tear",),
    "meniscus_tear": ("meniscus_tear",),
    "breast_cancer": ("breast_cancer",),
    "disc_degeneration": ("disc_degenerated",),
    "disc_herniation": ("disc_herniation",),
    "cuff_tear": ("cuff_tear",),
    "white_matter_disease": ("white_matter_disease",),
    "haemorrhage": (*(name for _, name in STAGES), HAEMOSIDERIN, "oedema"),
    "renal_cyst": ("renal_cyst",),
    "renal_cancer": ("renal_cancer",),
    "hydronephrosis": ("hydronephrosis",),
    "polycystic_kidneys": ("renal_cyst",),
    "cirrhosis": ("cirrhotic_liver", "ascites"),
    "gallstones": ("gallstone",),
    "pancreatic_cancer": ("pancreatic_cancer", "dilated_duct"),
    "liver_metastases": ("liver_metastasis",),
    "haemangioma": ("haemangioma",),
    "splenomegaly": (),
    "benign_hyperplasia": ("prostate_hyperplasia",),
    "fibroid": ("fibroid",),
    "ovarian_cyst": ("ovarian_cyst",),
    "endometrial_cancer": ("endometrial_cancer",),
    "lung_nodule": ("lung_nodule",),
    "pleural_effusion": ("pleural_effusion",),
    "pneumonia": ("lung_consolidation",),
    "emphysema": ("lung_emphysema",),
    "lung_fibrosis": ("lung_fibrosis",),
    "pulmonary_embolism": ("pulmonary_embolus",),
    "pericardial_effusion": ("pericardial_effusion",),
    **DISEASES,
}


@dataclass(frozen=True)
class Disease:
    """A further disease of a :class:`PatientSpec`, with the options of its own pathology."""

    pathology: str
    stage: str | None = None
    severity: float | None = None
    hours: float | None = None
    territory: str | None = None
    contrast_agent: bool = False


@dataclass(frozen=True)
class PatientSpec:
    """One patient. ``None`` fields are drawn from ``seed``."""

    anatomy: str
    pathology: str
    seed: int
    stage: str | None = None
    severity: float | None = None
    hours: float | None = None
    territory: str | None = None
    contrast_agent: bool = False
    #: Give a knee its ADC map (assumed values); without it a knee has none.
    knee_adc: bool = False
    #: Between-patient coefficient of variation of the tissue values, one number for T1, T2, PD
    #: and ADC or ``(t1, t2, pd, adc)``; None is 0.04 for all four.
    tissue_cv: float | tuple[float, float, float, float] | None = None
    #: Further diseases of the same patient, as :class:`Disease`.
    also: tuple[Disease, ...] = ()
    #: How a heart works (ejection fraction, wall motion of an infarct); None is a healthy one whose
    #: infarct moves like the rest.
    heart: HeartFunction | None = None
    #: Between-patient coefficient of variation of the height of a head, such as
    #: :data:`HEAD_HEIGHT_CV`; None gives every head the same height.
    head_height_cv: float | None = None
    #: Structures to draw beyond the plain anatomy, of :func:`list_details`; a disease that lies in one
    #: brings it along.
    details: tuple[str, ...] = ()
    #: Age and sex of a brain, a heart or a prostate (``demographics.Demographics``); None is the adult drawn before.
    demographics: Demographics | None = None
    #: How several diseases act on each other, a rule of ``disease_interaction.INTERACTIONS``; None lets the
    #: later one hide the earlier.
    interaction: str | None = None
    #: Lungs beside a heart that thin out as they fill (``lung_breath.LungBreath``); None holds their density.
    lungs: LungBreath | None = None
    #: Your own factors on tissue values, ``((name, (t1, t2, pd, adc)), ...)`` with names of :func:`tissue_table`; they
    #: multiply those of age and breath.
    tissue_scale: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()


def list_patients() -> list[tuple[str, str, str | None]]:
    """Every valid ``(anatomy, pathology, stage)``."""
    return _native.patient_list()


def list_details() -> list[tuple[str, str]]:
    """Every ``(detail, anatomy)`` that ``PatientSpec.details`` may name."""
    return _native.patient_details()


def tissue_table(field_t: float | None = None) -> list[dict]:
    """Every tissue value and lesion ratio with its status. With ``field_t``, the T1 and T2 of the
    brain at that field: ``source`` where measured, ``derived`` between two measured fields,
    ``extrapolated`` outside them; lesion ratios are those of 3 T, an ``assumption`` elsewhere."""
    keys = ("name", "field_t", "quantity", "value", "unit", "status", "reference")
    return [dict(zip(keys, row, strict=True)) for row in _native.patient_tissue_table(field_t)]


def _pair(value: Any, kind: type) -> tuple:
    if isinstance(value, (tuple, list)):
        y, x = value
        return kind(y), kind(x)
    return kind(value), kind(value)


def _spread(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    four = tuple(value) if isinstance(value, (tuple, list)) else (value,) * 4
    if len(four) != 4:
        raise ValueError(f"patient_twin: tissue_cv is a number or (t1, t2, pd, adc), got {value!r}")
    return tuple(float(v) for v in four)


def disease_masks(maps: TissueMaps) -> dict[str, Any]:
    """For each disease of the patient ``maps`` the cells that show its lesion, on the maps'
    device; empty where the slice misses it. A cell belongs to one disease at most."""
    record = maps.record
    listed = record.get("diseases", [record])
    out = {}
    for name in (d["pathology"] for d in listed):
        if name != "healthy":
            mask = maps.labels != maps.labels
            for label in LESION_LABELS[name]:
                if label in maps.label_names:
                    mask = mask | (maps.labels == maps.label_names.index(label))
            out[name] = mask
    return out


def _details(names: Any) -> list[str]:
    if isinstance(names, str):
        raise TypeError(f"patient_twin: details is a tuple of names, got {names!r}")
    return list(names)


def _scales(given: Any) -> list[tuple[str, list[float]]]:
    out = []
    for one in given:
        if len(one) != 2 or isinstance(one, str) or len(one[1]) != 4:
            raise ValueError(
                f"patient_twin: tissue_scale holds (name, (t1, t2, pd, adc)) entries, got {one!r}"
            )
        out.append((str(one[0]), [float(v) for v in one[1]]))
    return out


def _further(also: Any) -> list[tuple]:
    if any(not isinstance(d, Disease) for d in also):
        raise TypeError(f"patient_twin: also holds Disease entries, got {also!r}")
    return [astuple(d) for d in also]


def render_patient(
    spec: PatientSpec,
    *,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    field_t: float,
    slice_index: int = 0,
    oversample: int = 2,
    device: Any = "cpu",
    phase: tuple[float, float] = (0.0, 0.0),
) -> TissueMaps:
    """The maps of slice ``slice_index`` of the patient ``spec`` on ``device``.

    Slices are 5 mm (brain, abdomen), 3 mm (knee, prostate, shoulder), 4 mm (breast, lumbar spine,
    neck, fetus, female pelvis) or 8 mm (heart, thorax) from the reference slice, in -2 to 2, or as far as a volume with a detail that lies
    outside them (the record gives its height, such as ``hippocampus_centre_mm``). ``matrix`` and ``fov_mm`` are a number or ``(y, x)``. ``phase`` is
    ``(breath, beat)``: 0 to 1 from end-expiration to end-inspiration, and from end-diastole to
    end-systole. A fatty liver is a ``Slab`` of its water and its fat, which ``scan`` adds.
    """
    return render_slice(
        spec, matrix, fov_mm, field_t, oversample, device,
        op="patient_twin.render_patient", slice_index=slice_index, phase=phase,
    )  # fmt: skip


def render_phases(
    spec: PatientSpec, phases: Sequence[tuple[float, float]], *, matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float], field_t: float, slice_index: int = 0, oversample: int = 2,
    device: Any = "cpu",
) -> list[TissueMaps]:  # fmt: skip
    """``render_patient`` at each of ``phases``, sampled together."""
    return render_slices(
        spec, matrix, fov_mm, field_t, oversample, device,
        [{"slice_index": slice_index, "phase": p} for p in phases],
        op="patient_twin.render_phases",
    )  # fmt: skip


def render_slice(
    spec: PatientSpec,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    field_t: float,
    oversample: int,
    device: Any,
    *,
    op: str,
    slice_index: int = 0,
    z_mm: float | None = None,
    phase: tuple[float, float] = (0.0, 0.0),
) -> TissueMaps:
    """One slice: at ``slice_index``, or, as a slice of a volume, at ``z_mm``."""
    return render_slices(
        spec, matrix, fov_mm, field_t, oversample, device,
        [{"slice_index": slice_index, "z_mm": z_mm, "phase": phase}], op=op,
    )[0]  # fmt: skip


def render_slices(
    spec: PatientSpec,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    field_t: float,
    oversample: int,
    device: Any,
    slices: Sequence[Mapping[str, Any]],
    *,
    op: str,
) -> list[TissueMaps]:
    """The slices of one patient that ``slices`` list by ``slice_index`` or ``z_mm``, and ``phase``,
    sampled in one launch."""
    dev = dispatch.device_of(device=device, op=op)
    fov = _pair(fov_mm, float)
    built, rule = build_slices(spec, matrix, fov, field_t, oversample, slices, op=op)
    whole = _sampled(built, fov, field_t, oversample, dev, rule)
    if "fat_table" not in built[0]:
        return whole
    fat = [{**b, "table": b["fat_table"]} for b in built]
    pools = [
        slab(pair) for pair in zip(whole, _sampled(fat, fov, field_t, oversample, dev), strict=True)
    ]
    # ``pools`` tells ``tissue_ops.stack`` that the layers are not z slices.
    return [replace(p, record={**p.record, "pools": "water_fat"}) for p in pools]


def build_slices(
    spec: PatientSpec, matrix: int | tuple[int, int], fov: tuple[float, float], field_t: float,
    oversample: int, slices: Sequence[Mapping[str, Any]], *, op: str,
) -> tuple[list[dict], Any]:  # fmt: skip
    """The scenes, tables and records of ``slices`` before they are sampled, and the rule by which their diseases act on each other."""
    ny, nx = _pair(matrix, int)
    if spec.heart is not None and not isinstance(spec.heart, HeartFunction):
        raise TypeError(f"patient_twin: heart is a HeartFunction, got {spec.heart!r}")
    rule = None
    if spec.interaction is not None:
        named = (spec.pathology, *(d[0] for d in _further(spec.also)))
        # A name that is not known is refused with the rest of the spec.
        rule = check_interaction(spec.interaction, spec.anatomy, {n: LESION_LABELS.get(n, (n,)) for n in named})
    by_age = options_of(spec)
    aged = _scales(by_age.pop("tissue_scale", {}).items())
    if spec.lungs is not None:
        check_lungs(spec.lungs, spec.anatomy)
    heart = by_age.pop("heart", None if spec.heart is None else spec.heart.native())
    built = []
    for one in slices:
        phase, z_mm = one.get("phase", (0.0, 0.0)), one.get("z_mm")
        scale = aged + _scales(spec.tissue_scale)
        if spec.lungs is not None:
            scale.append(("lung", [1.0, 1.0, spec.lungs.density(float(phase[0])), 1.0]))
        built.append(_native.patient_build(
            spec.anatomy, spec.pathology, spec.seed, spec.stage, spec.severity, spec.hours,
            spec.territory, spec.contrast_agent, (ny, nx), fov, float(field_t),
            one.get("slice_index", 0), oversample, z_mm, spec.knee_adc,
            phase=(float(phase[0]), float(phase[1])), tissue_cv=_spread(spec.tissue_cv),
            also=_further(spec.also), heart=heart,
            head_height_cv=spec.head_height_cv, details=_details(spec.details),
            tissue_scale=scale, **by_age,
        ))  # fmt: skip
        if spec.demographics is not None:
            built[-1]["record"]["demographics"] = spec.demographics.record(spec.anatomy)
        if spec.lungs is not None:
            built[-1]["record"]["lungs"] = spec.lungs.record(float(phase[0]))
        if spec.tissue_scale:
            built[-1]["record"]["tissue_scale"] = [[n, v] for n, v in _scales(spec.tissue_scale)]
        if z_mm is not None and "fat_table" in built[-1]:
            raise ValueError(
                f"{op}: a slice of a fatty liver is two pools already; it has no volume"
            )
    return built, rule


def launch(built: list[dict], dev: Any) -> tuple[Any, Any]:
    """The six maps ``(P, 6, h, w)`` and the labels of the ``P`` scenes ``built``."""
    import torch

    cells = built[0]["cells"]
    maps = torch.empty((len(built), 6, *cells), dtype=torch.float32, device=dev)
    labels = torch.empty((len(built), *cells), dtype=torch.uint8, device=dev)
    dispatch.op(RENDER, maps, labels, built=built)
    return maps, labels


def _sampled(
    built: list[dict], fov: tuple, field_t: float, oversample: int, dev: Any, rule: Any = None
) -> list[TissueMaps]:
    names = tuple(_native.patient_labels())
    if rule is None:
        maps, labels = launch(built, dev)
    else:
        combine, says = rule
        found = {
            d["pathology"]: LESION_LABELS[d["pathology"]] for d in built[0]["record"]["diseases"]
        }
        maps, labels = combine(built, lambda scenes: launch(scenes, dev), names, found)
        built = [{**b, "record": {**b["record"], "overlap_rule": says}} for b in built]
    return [
        _maps(b, m, marks, fov, field_t, oversample, names)
        for b, m, marks in zip(built, maps, labels, strict=True)
    ]


def _maps(
    built: dict, maps: Any, labels: Any, fov: tuple, field_t: float, oversample: int, names: tuple
) -> TissueMaps:
    t1, t2, pd, adc, ppm, lesion = maps.unbind(0)
    return TissueMaps(
        t1_ms=t1,
        t2_ms=t2,
        pd=pd,
        adc=adc,
        ppm=ppm,
        labels=labels,
        lesion=lesion,
        adc_known=built["adc_known"],
        field_t=float(field_t),
        fov_mm=fov,
        slice_mm=built["slice_mm"],
        label_names=names,
        record=built["record"],
        oversample=oversample,
    )
