"""The patient twin: seeded virtual patients as tissue maps, independent of any scanner.

Every patient is SIMULATED and supports no diagnostic claim. Values and their status are listed by
:func:`tissue_table`; ``docs/patient-twin.md`` gives the references and limits. A CPU device runs
the host sampler, a CUDA device the kernel; nothing is copied between them.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, replace
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.tissue_maps import TissueMaps, slab

__all__ = [
    "Disease",
    "PatientSpec",
    "TissueMaps",
    "disease_masks",
    "list_patients",
    "render_patient",
    "tissue_table",
]

#: The op's row in ``coverage.TENSOR_OPS``.
RENDER = "patient_twin:render"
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


def list_patients() -> list[tuple[str, str, str | None]]:
    """Every valid ``(anatomy, pathology, stage)``."""
    return _native.patient_list()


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

    Slices are 5 mm (brain, abdomen), 3 mm (knee, prostate) or 8 mm (heart) from the reference
    slice, in -2 to 2. ``matrix`` and ``fov_mm`` are a number or ``(y, x)``. ``phase`` is
    ``(breath, beat)``: 0 to 1 from end-expiration to end-inspiration, and from end-diastole to
    end-systole. A fatty liver is a ``Slab`` of its water and its fat, which ``scan`` adds.
    """
    return render_slice(
        spec, matrix, fov_mm, field_t, oversample, device,
        op="patient_twin.render_patient", slice_index=slice_index, phase=phase,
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
    dev = dispatch.device_of(device=device, op=op)
    ny, nx = _pair(matrix, int)
    fov = _pair(fov_mm, float)
    built = _native.patient_build(
        spec.anatomy, spec.pathology, spec.seed, spec.stage, spec.severity, spec.hours,
        spec.territory, spec.contrast_agent, (ny, nx), fov, float(field_t), slice_index,
        oversample, z_mm, spec.knee_adc,
        phase=(float(phase[0]), float(phase[1])), tissue_cv=_spread(spec.tissue_cv),
        also=_further(spec.also),
    )  # fmt: skip
    if (fat := built.get("fat_table")) is None:
        return _sampled(built, fov, field_t, oversample, dev)
    if z_mm is not None:
        raise ValueError(f"{op}: a slice of a fatty liver is two pools already; it has no volume")
    pools = slab(
        [_sampled(b, fov, field_t, oversample, dev) for b in (built, {**built, "table": fat})]
    )
    # ``pools`` tells ``tissue_ops.stack`` that the layers are not z slices.
    return replace(pools, record={**pools.record, "pools": "water_fat"})


def _sampled(built: dict, fov: tuple, field_t: float, oversample: int, dev: Any) -> TissueMaps:
    import torch

    cells = built["cells"]
    maps = torch.empty((6, *cells), dtype=torch.float32, device=dev)
    labels = torch.empty(cells, dtype=torch.uint8, device=dev)
    dispatch.op(RENDER, maps, labels, built=built)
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
        label_names=tuple(_native.patient_labels()),
        record=built["record"],
        oversample=oversample,
    )
