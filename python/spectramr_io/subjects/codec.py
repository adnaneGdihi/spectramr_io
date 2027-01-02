"""The default NIfTI reader and writer of :class:`~spectramr_io.subjects.image.Image`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spectramr_io import _native

__all__ = ["read_nifti", "read_nifti_geometry", "to_channels_first", "write_nifti"]


def to_channels_first(data: np.ndarray) -> np.ndarray:
    if data.ndim == 2:
        return data[None, ..., None]
    if data.ndim == 3:
        return data[None]
    if data.ndim == 4:  # (X, Y, Z, C)
        return data.transpose(3, 0, 1, 2)
    if data.ndim == 5 and data.shape[-2] == 1:  # (X, Y, Z, 1, C)
        return data[..., 0, :].transpose(3, 0, 1, 2)
    raise ValueError(f"cannot read a {data.ndim}-D array with shape {data.shape} as (C,X,Y,Z)")


def read_nifti(path: str | Path) -> tuple[torch.Tensor, np.ndarray]:
    """Read a NIfTI file as a ``(C, X, Y, Z)`` tensor in its stored dtype plus a float64 affine."""
    from spectramr_io.api import load
    from spectramr_io.reorient import c_contiguous

    data, attrs = load(path, format="nifti")
    if data.dtype == np.uint16:
        data = data.astype(np.int32)
    elif data.dtype == np.uint32:
        data = data.astype(np.int64)
    tensor = torch.as_tensor(c_contiguous(to_channels_first(data)))
    return tensor, np.asarray(attrs["affine"], dtype=np.float64)


def write_nifti(tensor: torch.Tensor, affine: np.ndarray, path: str | Path) -> None:
    """Write a ``(C, X, Y, Z)`` tensor as torchio does (multi-channel as vector)."""
    from spectramr_io.api import save

    low = str(path).lower()
    if not low.endswith((".nii", ".nii.gz", ".hdr", ".img")):
        raise ValueError(
            f"an image is saved as NIfTI (.nii, .nii.gz, .hdr, .img), not {str(path)!r}"
        )

    array = tensor.detach().cpu().numpy()
    channels = array.shape[0]
    data = array[0] if channels == 1 else np.transpose(array[np.newaxis], (2, 3, 4, 0, 1))
    save(
        path,
        np.ascontiguousarray(data),
        format="nifti",
        affine=affine,
        recipe="scanner",
        vector=channels > 1,
        pair=str(path).lower().endswith((".hdr", ".img")),
    )


def read_nifti_geometry(path: str | Path) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """``(C, X, Y, Z)`` shape and affine from the header alone, without reading the voxels."""
    attrs = _native.read_nifti_header(str(path))
    s = tuple(int(n) for n in attrs["shape_on_disk"])
    if len(s) == 2:
        shape = (1, s[0], s[1], 1)
    elif len(s) == 3:
        shape = (1, *s)
    elif len(s) == 4:
        shape = (s[3], *s[:3])
    elif len(s) == 5 and s[3] == 1:
        shape = (s[4], *s[:3])
    else:
        raise ValueError(f"cannot read shape {s} as (C,X,Y,Z)")
    return shape, np.asarray(attrs["affine"], dtype=np.float64)
