"""A measured image and its tissue classes as an object whose contrast follows the scanner.

The image is divided by the signal of its tissues at the original protocol and field, which leaves a
density, and each tissue gets its T1, T2 and ADC at the target field from
:func:`patient_twin.tissue_table`. The density is measured only as far as those values and the
labels are right. CPU and CUDA follow the image's device.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from spectramr_io.contrast_signal import Contrast, as_contrast, signal
from spectramr_io.lesion_insert import KINDS, lesion_ratios
from spectramr_io.measured_object import (
    MeasuredObject,
    _image,
    _oversample,
    _phase,
    _record,
    _repeat,
    _unit,
)
from spectramr_io.patient_twin import tissue_table
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.tissue_maps import TissueMaps, slab

__all__ = ["class_values", "object_from_labels"]

#: What a voxel holds where the density cannot be found.
_UNRESOLVED = ("zero", "tissue_pd")
#: Labels of the patient twin that hold several tissues of the table. The patient draws thin leaves of both there;
#: half of each is an ASSUMPTION, as for the pools of ``tissue_pools``.
_MIXED = {"cerebellum_brainstem": ("cerebellar_grey", "cerebellar_white")}


def class_values(name: str, field_t: float) -> dict[str, float | None]:
    """``t1`` and ``t2`` (ms) of tissue ``name`` at ``field_t``; ``pd`` (relative to CSF) and
    ``adc`` (mm^2/s, or None) are those of the 3 T rows, assumed to hold at every field.

    A lesion with a tissue of its own in ``lesion_insert.KINDS`` has the values of that tissue at ``field_t`` times
    its ratios of 3 T, as the patient twin draws it. A stroke or an infarct is refused: its values depend on its age."""
    if name in _MIXED:
        both = [class_values(n, field_t) for n in _MIXED[name]]
        return {q: sum(v[q] for v in both) / len(both) for q in both[0]}
    if (kind := KINDS.get(name)) is not None and kind.host is not None and kind.label == name:
        host = class_values(kind.host, field_t)
        return {q: host[q] * share for q, share in lesion_ratios(name).items()}
    out: dict[str, float | None] = {"t1": None, "t2": None, "pd": None, "adc": None}
    for rows, wanted, at in (
        (tissue_table(field_t), ("t1", "t2"), float(field_t)),
        (tissue_table(), ("pd", "adc"), 3.0),
    ):
        for row in rows:
            if row["name"] == name and row["quantity"] in wanted and row["field_t"] == at:
                out[row["quantity"]] = float(row["value"])
    if out["adc"] is not None:
        out["adc"] *= 1e-3
    if missing := [q for q in ("t1", "t2", "pd") if out[q] is None]:
        raise ValueError(f"the tissue table has no {missing} of {name!r} at {field_t} T")
    return out


def _effective(values: Mapping, tissues: list, rows: list, field_t: float, target: float) -> list:
    """``rows`` with the caller's T1 and T2 of every tissue."""
    if target != field_t:
        raise ValueError("object_from_labels: effective values hold at field_t only")
    if set(values) != set(tissues) or any(set(v) != {"t1_ms", "t2_ms"} for v in values.values()):
        raise ValueError(
            f"object_from_labels: tissue_values need t1_ms and t2_ms of exactly {tissues}"
        )
    if not all(math.isfinite(x) and x > 0 for v in values.values() for x in v.values()):
        raise ValueError("object_from_labels: tissue_values must be positive times in ms")
    return [
        row | {"t1": float(values[n]["t1_ms"]), "t2": float(values[n]["t2_ms"])}
        for n, row in zip(tissues, rows, strict=True)
    ]


def _fractions(labels: Any, names: Sequence[str], shape: Any) -> Any:
    """``(class, y, x)`` shares that sum to 1, from a uint8 label map or from probabilities."""
    import torch

    if labels.ndim == 2 and labels.dtype == torch.uint8 and labels.shape == shape:
        if not bool((labels < len(names)).all()):
            raise ValueError("object_from_labels: a label has no name in label_names")
        return torch.nn.functional.one_hot(labels.long(), len(names)).movedim(-1, 0).double()
    if labels.ndim != 3 or labels.shape != (len(names), *shape):
        raise ValueError(
            f"object_from_labels: labels must be uint8 {tuple(shape)} or probabilities "
            f"({len(names)}, *{tuple(shape)}), got {labels.dtype} {tuple(labels.shape)}"
        )
    p = labels.double()
    if not bool(((p >= 0).all(0) & ((p.sum(0) - 1.0).abs() < 1e-4)).all()):
        raise ValueError("object_from_labels: probabilities must be >= 0 and sum to 1")
    return p


def object_from_labels(
    image: Any,
    labels: Any,
    *,
    label_names: Sequence[str],
    contrast: Contrast | PulseqSequence,
    field_t: float,
    target_field_t: float,
    fov_mm: tuple[float, float],
    slice_mm: float,
    phase: Any = None,
    shading: Any = None,
    noise_std: float | None = None,
    unit: float | None = None,
    oversample: int = 1,
    min_signal: float = 0.05,
    unresolved: str = "zero",
    tissue_values: Mapping[str, Mapping[str, float]] | None = None,
) -> MeasuredObject:
    """The image ``(y, x)`` and its tissues as an object at ``target_field_t``.

    ``labels`` is a uint8 map indexing ``label_names``, or probabilities ``(class, y, x)``; the
    names are those that :func:`class_values` knows, plus ``background``. Probabilities give a
    :class:`~spectramr_io.tissue_maps.Slab` with one layer per tissue, which ``scan`` adds as a
    voxel does (``play`` refuses it). A voxel is ill-conditioned when its signal is below
    ``min_signal`` of the strongest class's, or it is half background or more; its density is then
    0 (``unresolved='zero'``) or the table's, at this image's ``unit`` (``'tissue_pd'``).
    ``unit`` defaults to the median of the measured density over the table's, which makes CSF 1.
    ``tissue_values`` replaces the table's ``t1_ms`` and ``t2_ms`` of every tissue with effective values,
    which hold at one field, so ``target_field_t`` must equal ``field_t``.
    """
    import torch

    names = tuple(label_names)
    if unresolved not in _UNRESOLVED:
        raise ValueError(f"unresolved must be one of {_UNRESOLVED}")
    if not 0 < min_signal < 1:
        raise ValueError(f"min_signal must lie in (0, 1), got {min_signal}")
    tissues = [n for n in names if n != "background"]
    if not tissues or len(set(names)) != len(names):
        raise ValueError("object_from_labels: label_names need a tissue, and no name twice")
    os = _oversample(oversample)
    values = _image("object_from_labels", image, shading)
    share = _fractions(labels, names, values.shape)
    share = torch.stack([share[names.index(n)] for n in tissues])
    protocol = as_contrast(contrast, field_t, float(slice_mm))
    old = [class_values(n, field_t) for n in tissues]
    new = [class_values(n, target_field_t) for n in tissues]
    if tissue_values is not None:
        old = new = _effective(tissue_values, tissues, old, field_t, target_field_t)
    adc_known = all(v["adc"] is not None for v in new)
    if protocol.b_value > 0 and not all(v["adc"] is not None for v in old):
        raise ValueError(f"object_from_labels: b > 0 needs an ADC for every one of {tissues}")

    def column(rows: list, key: str) -> Any:
        return values.new_tensor([0.0 if r[key] is None else r[key] for r in rows])

    per = signal(protocol, column(old, "t1"), column(old, "t2"), column(old, "adc"))
    voxel = torch.einsum("k,kyx->yx", per, share)
    head = share.sum(0)
    ill = (head <= 0.5) | (voxel < min_signal * per.max())
    safe = torch.where(ill, 1.0, voxel)
    density = torch.where(ill, 0.0, values / safe)
    table_pd = torch.einsum("k,kyx->yx", column(old, "pd"), share)
    ratio = torch.where(ill, math.nan, density / torch.where(ill, 1.0, table_pd / head))
    scale = _unit("object_from_labels", unit, lambda: ratio.flatten().nanmedian())
    pd = density / scale
    if unresolved == "tissue_pd":
        pd = torch.where(ill, torch.where(head > 0, table_pd / head, 0.0), pd)

    fov = (float(fov_mm[0]), float(fov_mm[1]))
    record = _record(image, fov, slice_mm, os, noise_std, scale, shading)
    record |= {
        "source": "density of a measured image, relaxation from tissue classes",
        "measured": ["magnitude image"] + ([] if phase is None else ["phase, as receive phase"]),
        "assumed": [
            "tissue labels",
            f"T1 and T2 of each class at {field_t} T and {target_field_t} T "
            + ("(tissue table)" if tissue_values is None else "(the caller's effective values)"),
            "PD and ADC of the 3 T rows at every field",
            f"density of ill-conditioned voxels: {unresolved}",
        ],
        "simulated": ["every later acquisition"],
        "original_contrast": protocol.__dict__.copy(),
        "original_field_t": float(field_t),
        "min_signal": float(min_signal),
        "tissue_values": None
        if tissue_values is None
        else {n: dict(v) for n, v in tissue_values.items()},
    }

    def build(share_k: Any, pd_k: Any, values_k: dict, label: Any, rec: dict) -> TissueMaps:
        def full(key: str, empty: float) -> Any:
            v = values_k[key]
            return _repeat(torch.where(share_k > 0, v, empty).float(), os)

        out_pd = _repeat(pd_k.float(), os)
        return TissueMaps(
            t1_ms=full("t1", 1.0),
            t2_ms=full("t2", 1.0),
            pd=out_pd,
            adc=full("adc", 0.0),
            ppm=torch.zeros_like(out_pd),
            labels=_repeat(label, os),
            lesion=torch.zeros_like(out_pd),
            adc_known=adc_known,
            field_t=float(target_field_t),
            fov_mm=fov,
            slice_mm=float(slice_mm),
            label_names=names,
            record=rec,
            oversample=os,
        )

    index = torch.stack([share.new_tensor(float(names.index(n))) for n in tissues])
    top = index[share.argmax(0)].to(torch.uint8)
    if "background" in names:
        top = torch.where(head <= 0.5, names.index("background"), top).to(torch.uint8)
    hard = bool(((share == 0) | (share == 1)).all())
    if hard:
        chosen = {
            key: torch.einsum("k,kyx->yx", column(new, key), share) for key in ("t1", "t2", "adc")
        }
        maps = build(head, pd * head, chosen, top, record)
    else:
        count = len(tissues)
        layers = [
            build(
                share[k],
                count * share[k] * pd,
                {
                    key: share.new_full(head.shape, column(new, key)[k])
                    for key in ("t1", "t2", "adc")
                },
                top,
                record,
            )
            for k in range(count)
        ]
        maps = replace(slab(layers), labels=_repeat(top, os), record=record)
    return MeasuredObject(
        maps=maps,
        ill_conditioned=ill,
        original_signal=voxel / torch.where(head > 0, head, 1.0),  # per unit of ``maps.pd``
        unit=scale,
        contrast=protocol,
        receive_phase=_phase("object_from_labels", phase, image.shape, os),
    )
