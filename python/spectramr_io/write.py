"""Writers: ``write_nifti`` (``pair=True`` writes a ``.hdr``/``.img`` pair), ``rewrite_h5`` (h5py's
copy-through rewrite), ``append_h5`` (h5py mode ``"a"``) and ``write_image`` (PNG and WebP, with
Pillow's ``thumbnail``), and ``write_dicom`` (a series of MR images), all in the compiled core.

``DICOM_IDENTITY`` holds the keywords of the elements ``write_dicom`` copies from its ``source``."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from spectramr_io._native import (
    DICOM_IDENTITY,
    append_h5,
    dicom_xyz_affine,
    rewrite_h5,
    thumbnail_u8,
    write_dicom,
    write_nifti,
    write_png,
    write_webp,
)

__all__ = [
    "DICOM_IDENTITY",
    "append_h5",
    "rewrite_h5",
    "string_dtype",
    "to_dicom_axes",
    "vlen_dtype",
    "write_dicom",
    "write_image",
    "write_nifti",
]


def to_dicom_axes(array: Any, affine: Any) -> tuple[Any, Any]:
    """An ``(x, y, z)`` array and its RAS affine, as NIfTI readers return them, in the convention
    of the DICOM reader and writer: a ``(slice, row, column)`` view, and the affine that maps
    ``(row, column, slice)`` to LPS millimetres. No voxel is resampled or copied.
    """
    import numpy as np

    x, a = np.asarray(array), np.asarray(affine, dtype=np.float64)
    if x.ndim != 3 or a.shape != (4, 4):
        raise ValueError(f"expected a 3-D array and a 4x4 affine, got {x.shape} and {a.shape}")
    return x.transpose(2, 1, 0), dicom_xyz_affine(a)


def vlen_dtype(base: Any) -> Any:
    """h5py's ``vlen_dtype``: an object dtype whose items are variable-length ``base`` values
    (``str``, ``bytes`` or a numeric dtype); ``write_h5`` stores arrays of it as HDF5 vlen."""
    import numpy as np

    return np.dtype("O", metadata={"vlen": base})


def string_dtype(encoding: str = "utf-8") -> Any:
    """h5py's ``string_dtype``: variable-length UTF-8 (``"utf-8"``) or ASCII (``"ascii"``) strings."""
    if encoding not in ("utf-8", "ascii"):
        raise ValueError(f"encoding must be 'utf-8' or 'ascii', got {encoding!r}")
    return vlen_dtype(str if encoding == "utf-8" else bytes)


_SUFFIXES = {".png": "png", ".webp": "webp"}
_PNG_DEFAULTS = {"compression": "fast", "filter": "adaptive"}


def _format_of(path: str, fmt: str | None) -> str:
    known = _SUFFIXES.get(os.path.splitext(path)[1].lower())
    if fmt is None:
        if known is None:
            raise ValueError(
                f"cannot infer an image format from {path!r}; pass format='png' or 'webp'"
            )
        return known
    fmt = fmt.lower()
    if fmt not in _SUFFIXES.values():
        raise ValueError(f"format must be 'png' or 'webp', got {fmt!r}")
    if known is not None and known != fmt:
        raise ValueError(f"format={fmt!r} contradicts the suffix of {path!r}")
    return fmt


def write_image(
    path: str | os.PathLike[str],
    array: Any,
    *,
    format: str | None = None,
    quality: float | None = None,
    lossless: bool = False,
    method: int | None = None,
    thumbnail: Sequence[int] | None = None,
    compression: str = "fast",
    filter: str = "adaptive",
) -> None:
    """Write a uint8 ``(H, W)`` or ``(H, W, 1|3|4)`` array (PNG also takes uint16) as PNG or WebP.

    ``format`` defaults to the suffix (``.png``, ``.webp``); any other format raises.
    WebP is lossy unless ``lossless=True`` (pixel-exact): lossy ``quality`` is 0..100 (default 80)
    and ``method`` 0..6 (default 4), as Pillow's; both raise with ``lossless=True`` and with PNG.
    ``thumbnail=(w, h)`` shrinks first with Pillow's ``Image.thumbnail`` (aspect kept, never
    enlarges, BICUBIC, ``reducing_gap=2.0``). ``compression`` and ``filter`` are PNG's only.
    """
    path = os.fspath(path)
    fmt = _format_of(path, format)
    if thumbnail is not None:
        size = tuple(thumbnail)
        if len(size) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in size):
            raise ValueError(
                f"thumbnail must be two ints (max_width, max_height), got {thumbnail!r}"
            )
        array = thumbnail_u8(array, *size)
    if fmt == "png":
        if lossless or quality is not None or method is not None:
            raise ValueError("PNG is always lossless: lossless, quality and method do not apply")
        write_png(path, array, compression, filter)
        return
    if (compression, filter) != tuple(_PNG_DEFAULTS.values()):
        raise ValueError("compression and filter apply to PNG only")
    write_webp(path, array, lossless, quality, method)
