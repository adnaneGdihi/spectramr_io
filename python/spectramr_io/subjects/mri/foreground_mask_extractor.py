"""``ForegroundMaskExtractor``: the foreground mask of an image, from a file beside it or by
threshold.

The lookup reads files, so it runs here and adds a lazily read ``LabelMap``; the threshold is a
Rust stage. The stage is named per instance, not on the class, so a native chain calls this
``apply_transform`` (the file first) instead of the stage alone, and a chain on CUDA refuses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spectramr_io.subjects.image import LabelMap
from spectramr_io.subjects.subject import Subject
from spectramr_io.subjects.transform import NativeStage, Transform

_SIDECAR_SUFFIXES: tuple[str, ...] = (
    "_brain_mask.nii.gz",
    "_brain_mask.nii",
    "_brainmask.nii.gz",
    "_brainmask.nii",
    "_mask.nii.gz",
    "_mask.nii",
)


def _strip_nifti_suffix(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _find_sidecar_mask(volume_path: Path) -> Path | None:
    stem = _strip_nifti_suffix(volume_path)
    parent = volume_path.parent
    for suffix in _SIDECAR_SUFFIXES:
        candidate = parent / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


class ForegroundMaskExtractor(NativeStage, Transform):
    """Adds ``mask_name`` for ``source_image``: ``<stem>_brain_mask.nii[.gz]``, ``_brainmask`` or
    ``_mask`` beside its file, or else ``|x|`` over ``threshold`` times its 99th percentile.

    ``allow_lazy=False`` refuses an image with no such file. A mask already present stays.
    """

    def __init__(
        self,
        source_image: str = "input",
        mask_name: str = "foreground_mask",
        threshold: float = 0.05,
        allow_lazy: bool = True,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)
        self._plane_stage = "ForegroundMaskExtractor"
        self.source_image = source_image
        self.mask_name = mask_name
        self.threshold = float(threshold)
        self.allow_lazy = allow_lazy

    def apply_transform(self, subject: Subject) -> Subject:
        if self.source_image not in subject or self.mask_name in subject:
            return super().apply_transform(subject)
        image = subject[self.source_image]
        path = getattr(image, "path", None)
        if path is not None:
            sidecar = _find_sidecar_mask(Path(path))
            if sidecar is not None:
                subject.add_image(LabelMap(str(sidecar)), self.mask_name)
                return subject
        if self.allow_lazy:
            return super().apply_transform(subject)
        raise ValueError(
            f"ForegroundMaskExtractor: no sidecar mask for {getattr(image, 'path', '<in-memory>')} "
            "and the lazy fallback is disabled (allow_lazy=false); no mask can be attached."
        )
