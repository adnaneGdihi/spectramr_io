"""``LoadDWIMetadata``: the gradient table beside a diffusion series, as subject entries."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from spectramr_io.subjects.mri.acquisition_readers import sidecar_stem
from spectramr_io.subjects.mri.gradient_files import parse_bval_file, parse_bvec_file
from spectramr_io.subjects.transform import Transform

__all__ = ["LoadDWIMetadata", "dwi_image_path"]

logger = logging.getLogger(__name__)

#: Subject keys that name the file an item was built from, read after the images' own ``path``:
#: an image made with ``tensor=`` has none.
_SUBJECT_PATH_KEYS: tuple[str, ...] = (
    "source_path",
    "input_path",
    "image_path",
    "primary_path",
    "target_path",
)


def dwi_image_path(subject: Any) -> Path | None:
    """The file a subject was loaded from: an image's ``path``, else its recorded path keys."""
    for key in ("input", "mri", "image", "hr", "target"):
        img = subject.get(key)
        if img is None:
            continue
        path = getattr(img, "path", None)
        if path is not None:
            return Path(path)
    for key in _SUBJECT_PATH_KEYS:
        recorded = subject.get(key)
        if isinstance(recorded, str | Path) and str(recorded):
            return Path(recorded)
    return None


def _find_dwi_sidecars(image_path: Path) -> tuple[Path | None, Path | None]:
    """The (.bval, .bvec) sibling paths of a NIfTI file, None for one that is missing."""
    stem = sidecar_stem(image_path.name, (".nii.gz", ".nii"))
    bval = image_path.with_name(f"{stem}.bval")
    bvec = image_path.with_name(f"{stem}.bvec")
    return (bval if bval.exists() else None, bvec if bvec.exists() else None)


class LoadDWIMetadata(Transform):
    """Attach ``b_values (N,)``, ``b_vectors (N, 3)`` and ``n_directions`` from the ``.bval`` and
    ``.bvec`` files beside the subject's image.

    ``strict`` raises where a file is missing or the two disagree, else a warning is logged and
    nothing attached. A subject that already has ``b_values`` keeps them; ``needs_vectors`` says
    that is not enough.
    """

    def __init__(self, strict: bool = False, needs_vectors: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.strict = strict
        self.needs_vectors = needs_vectors

    def _refuse(self, message: str, error: type[Exception] = ValueError) -> None:
        if self.strict:
            raise error(message)
        logger.warning(message)

    def apply_transform(self, subject: Any) -> Any:
        if "b_values" in subject:
            if self.needs_vectors:
                self._refuse(
                    "LoadDWIMetadata: b-vectors are declared, but this record carries only its own "
                    "b_values; that route reads no .bvec file, so b_vectors are absent."
                )
            return subject
        image_path = dwi_image_path(subject)
        if image_path is None:
            self._refuse(
                "LoadDWIMetadata: no source file recorded on this Subject, so .bval/.bvec siblings "
                "cannot be located. The images were built with tensor= (Image.path is set only "
                f"when it reads the file itself) and none of {list(_SUBJECT_PATH_KEYS)} is set. "
                "b_values/b_vectors will be absent, and any consumer of them will fail or silently "
                "degrade."
            )
            return subject
        bval_path, bvec_path = _find_dwi_sidecars(image_path)
        if bval_path is None or bvec_path is None:
            missing = [n for n, p in (("bval", bval_path), ("bvec", bvec_path)) if p is None]
            self._refuse(
                f"DWI sidecars not found for {image_path}: missing {missing}. Expected sibling "
                ".bval and .bvec files.",
                FileNotFoundError,
            )
            return subject
        b_values, b_vectors = parse_bval_file(bval_path), parse_bvec_file(bvec_path)
        if len(b_values) != len(b_vectors):
            self._refuse(
                f"DWI sidecars inconsistent for {image_path}: {len(b_values)} b-values but "
                f"{len(b_vectors)} bvecs."
            )
            return subject
        # Tensors, which the collate stacks to (B, N) and (B, N, 3); lists would stay lists.
        subject["b_values"] = torch.as_tensor(b_values, dtype=torch.float32)
        subject["b_vectors"] = torch.as_tensor(b_vectors, dtype=torch.float32)
        subject["n_directions"] = len(b_values)
        return subject
