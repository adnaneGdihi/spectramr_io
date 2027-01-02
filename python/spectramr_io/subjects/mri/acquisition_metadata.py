"""``LoadAcquisitionMetadata``: the scan parameters of a subject, from the files beside its image."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr_io.subjects.mri.acquisition_readers import (
    ACQUISITION_SOURCES,
    MissingAcquisitionMetadata,
    coalesce,
    read_metadata,
)
from spectramr_io.subjects.transform import Transform

__all__ = ["PUBLISHED_FIELDS", "LoadAcquisitionMetadata", "acquisition_image_path"]

#: Order of ``acquisition_params``: TR, TE and TI in ms, the flip angle (rad there), B0 in T.
PUBLISHED_FIELDS: tuple[str, ...] = ("TR", "TE", "TI", "FA", "B0")

#: Field -> the subject key that holds its values, one per image, when the subject has its own.
PER_IMAGE_KEYS: dict[str, str] = {
    "b_value": "b_values",
    "PLD": "post_label_delay_ms",
    "asl_label": "asl_label",
    "offset_ppm": "offsets_ppm",
}


def acquisition_image_path(subject: Any) -> Path | None:
    """The subject's ``source_path``, else the first path among its images."""
    source_path = subject.get("source_path")
    if isinstance(source_path, str | Path):
        return Path(source_path)
    named = (subject.get(key) for key in ("input", "mri", "image", "hr", "target"))
    for img in (*named, *subject.get_images(intensity_only=False)):
        path = getattr(img, "path", None)
        if path is not None:
            return Path(path)
    return None


def _acquisition_vector(metadata: dict[str, Any], subject_id: str | None) -> torch.Tensor:
    """The five scan parameters as a ``[5]`` vector; raises on any non-finite value."""
    values = [float(metadata[k]) for k in PUBLISHED_FIELDS]
    if not all(math.isfinite(v) for v in values):
        raise MissingAcquisitionMetadata(
            f"acquisition_params for subject '{subject_id}' has a non-finite field "
            f"({dict(zip(PUBLISHED_FIELDS, values, strict=True))}); the vector needs every field. "
            "Give it in defaults."
        )
    tr, te, ti, fa_deg, b0 = values
    return torch.tensor([tr, te, ti, math.radians(fa_deg), b0], dtype=torch.float32)


class LoadAcquisitionMetadata(Transform):
    """Attach ``acquisition_metadata``, a dict of ``fields``, and ``acquisition_metadata_status``,
    which says of each whether it was measured, a default or missing (``FieldStatus``).

    ``source`` is ``bids_json``, ``dicom``, ``h5_attrs``, ``ismrmrd_header`` or ``yaml_inline`` (the
    ``defaults``, no file). Values the subject has itself (``b_values``, ...) come first. A field
    found nowhere raises with ``strict``, else it is NaN. ``publish_params`` adds the vector
    ``acquisition_params`` in the order of :data:`PUBLISHED_FIELDS`.
    """

    def __init__(
        self,
        source: str = "bids_json",
        fields: Sequence[str] = ("TE", "TR", "FA"),
        defaults: Mapping[str, Any] | None = None,
        strict: bool = True,
        *,
        publish_params: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if source not in ACQUISITION_SOURCES:
            raise ValueError(
                f"Unknown acquisition metadata source: {source}; known: {list(ACQUISITION_SOURCES)}"
            )
        self.source, self.fields = source, list(fields)
        self.defaults, self.strict = dict(defaults or {}), strict
        self.publish_params = publish_params
        missing = sorted(set(PUBLISHED_FIELDS) - set(self.fields)) if publish_params else []
        if missing:
            raise ValueError(
                f"publish_params needs fields to include {list(PUBLISHED_FIELDS)}; missing {missing}."
            )

    def apply_transform(self, subject: Any) -> Any:
        image_path = acquisition_image_path(subject)
        parsed = read_metadata(self.source, image_path, self.defaults)
        # Inline values are defaults, not measurements.
        parsed = {} if self.source == "yaml_inline" else parsed
        own = {field: subject.get(key) for field, key in PER_IMAGE_KEYS.items()}
        parsed = {**parsed, **{f: v.tolist() for f, v in own.items() if v is not None}}
        subject_id = subject.get("name") or (image_path.name if image_path is not None else None)
        status: dict[str, int] = {}
        metadata = coalesce(parsed, self.defaults, self.fields, self.strict, subject_id, status)
        subject["acquisition_metadata"] = metadata
        subject["acquisition_metadata_status"] = status
        if self.publish_params:
            subject["acquisition_params"] = _acquisition_vector(metadata, subject_id)
        return subject
