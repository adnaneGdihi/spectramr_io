"""The patient twin: seeded virtual patients as tissue maps, independent of any scanner.

Every patient is SIMULATED and supports no diagnostic claim. Values and their status are listed by
:func:`tissue_table`; ``docs/patient-twin.md`` gives the references and limits. A CPU device runs
the host sampler, a CUDA device the kernel; nothing is copied between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["PatientSpec", "TissueMaps", "list_patients", "render_patient", "tissue_table"]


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


def render_patient(
    spec: PatientSpec,
    *,
    matrix: int | tuple[int, int],
    fov_mm: float | tuple[float, float],
    field_t: float,
    slice_index: int = 0,
    oversample: int = 2,
    device: Any = "cpu",
) -> TissueMaps:
    """The maps of slice ``slice_index`` of the patient ``spec`` on ``device``.

    Slices are 5 mm (brain) or 3 mm (knee) from the reference slice, in -2 to 2. ``matrix`` and
    ``fov_mm`` are a number or ``(y, x)``.
    """
    return render_slice(
        spec, matrix, fov_mm, field_t, oversample, device,
        op="patient_twin.render_patient", slice_index=slice_index,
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
) -> TissueMaps:
    """One slice: at ``slice_index``, or, as a slice of a volume, at ``z_mm``."""
    import torch

    dev = dispatch.device_of(device=device, op=op)
    ny, nx = _pair(matrix, int)
    fov = _pair(fov_mm, float)
    built = _native.patient_build(
        spec.anatomy, spec.pathology, spec.seed, spec.stage, spec.severity, spec.hours,
        spec.territory, spec.contrast_agent, (ny, nx), fov, float(field_t), slice_index,
        oversample, z_mm, spec.knee_adc,
    )  # fmt: skip
    cells = built["cells"]
    maps = torch.empty((6, *cells), dtype=torch.float32, device=dev)
    labels = torch.empty(cells, dtype=torch.uint8, device=dev)
    _sample(built, maps, labels)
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


def _sample(built: dict, maps: Any, labels: Any) -> None:
    grid = (built["cells"], built["step"], built["origin"], built["z"])
    warp = built["warp"].tolist()
    if maps.device.type == "cpu":
        _native.patient_render_cpu(
            built["rows"], warp, built["table"], *grid,
            maps.reshape(-1).numpy(), labels.reshape(-1).numpy(),
        )  # fmt: skip
        return
    from spectramr_io import gpu

    if not gpu.available():
        raise NotImplementedError(
            "patient_twin.render_patient: a CUDA device needs a spectramr_io built with "
            "--features cuda; nothing is sampled on the host instead"
        )
    gpu.init()
    import torch

    rows = torch.from_numpy(built["rows"]).to(maps.device)
    table = torch.from_numpy(built["table"]).to(maps.device)
    _native.gpu_patient_render(*dispatch.frame(maps.device), rows, warp, table, *grid, maps, labels)
