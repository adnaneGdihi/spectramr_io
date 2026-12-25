"""Tissue maps of a measured brain: relaxometry in, a :class:`TissueMaps` the scanner twin plays out.

T1, T2 and proton density are the caller's measurement. The tissue classes come from T1, the ADC is
the class value of :func:`patient_twin.tissue_table`, and the chemical shift is 0 everywhere, so a
scan of these maps is SIMULATED. Runs on the device of its tensors.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from spectramr_io.patient_twin import tissue_table
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["LABELS", "measured_brain", "table_value"]

#: ``other`` is scalp, skull and anything outside the brain; it has ADC 0, as fat has in the twin.
LABELS = ("background", "white_matter", "cortical_grey", "csf", "other")


@lru_cache(maxsize=None)
def table_value(name: str, quantity: str, field_t: float) -> float:
    """One value of the tissue table; raises when the table has none at ``field_t``."""
    for row in tissue_table():
        if (row["name"], row["quantity"], row["field_t"]) == (name, quantity, float(field_t)):
            return float(row["value"])
    raise ValueError(f"the tissue table has no {quantity} of {name} at {field_t} T")


def measured_brain(
    t1_ms: Any,
    t2_ms: Any,
    pd: Any,
    brain: Any,
    *,
    field_t: float,
    fov_mm: tuple[float, float],
    slice_mm: float,
    oversample: int = 2,
) -> TissueMaps:
    """Maps ``(y, x)`` on the object grid; ``brain`` is a bool mask and ``pd`` 0 outside the head."""
    import torch

    shape = t1_ms.shape
    if t1_ms.ndim != 2 or not shape == t2_ms.shape == pd.shape == brain.shape:
        raise ValueError(
            f"measured_brain needs four (y, x) maps of one shape, got {tuple(shape)}, "
            f"{tuple(t2_ms.shape)}, {tuple(pd.shape)}, {tuple(brain.shape)}"
        )
    head = pd > 0
    for name, value in (("t1_ms", t1_ms), ("t2_ms", t2_ms), ("pd", pd)):
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"measured_brain: {name} holds a value that is not finite")
        if bool((value[head] <= 0).any()):
            raise ValueError(f"measured_brain: {name} must be positive wherever pd is")
    white, grey, csf = (
        table_value(n, "t1", field_t) for n in ("white_matter", "cortical_grey", "csf")
    )
    # Halfway in 1/T1 would sit inside grey matter; CSF is far enough for a geometric mean.
    bounds = torch.tensor([(white + grey) / 2, (grey * csf) ** 0.5], device=t1_ms.device)
    labels = torch.bucketize(t1_ms.contiguous(), bounds.to(t1_ms.dtype)) + 1
    labels = torch.where(brain & head, labels, torch.where(head, 4, 0)).to(torch.uint8)
    adc = torch.tensor(
        [0.0, *(table_value(n, "adc", field_t) * 1e-3 for n in LABELS[1:4]), 0.0],
        dtype=torch.float32,
        device=t1_ms.device,
    )[labels.long()]
    return TissueMaps(
        t1_ms=torch.where(head, t1_ms, 1.0).float(),
        t2_ms=torch.where(head, t2_ms, 1.0).float(),
        pd=pd.float(),
        adc=adc,
        ppm=torch.zeros_like(adc),
        labels=labels,
        lesion=torch.zeros_like(adc),
        adc_known=True,
        field_t=float(field_t),
        fov_mm=(float(fov_mm[0]), float(fov_mm[1])),
        slice_mm=float(slice_mm),
        label_names=LABELS,
        record={"source": "measured T1, T2 and PD; ADC and ppm assumed per tissue class"},
        oversample=oversample,
    )
