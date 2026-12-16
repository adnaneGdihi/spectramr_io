"""``NiftiProxy``: nibabel's ``ArrayProxy`` over the compiled core, host-side file I/O only.

Construction reads the header (``read_nifti_header``: 544 bytes of a ``.nii``, the inflated header of
a ``.nii.gz``) and no voxel. ``proxy[sel]`` is ``read_nifti(path, sel, dtype)``, so it takes the same
selector as nibabel's ``dataobj[sel]``. A ``.nii`` selection reads only its
bytes. A cold ``.nii.gz`` selection inflates the whole stream once (gzip has no random access) and the
reader cache serves later slices from it; measured, a slice of a 30 MiB ``.nii.gz`` reads 1-2x the file.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from spectramr_io._native import read_nifti, read_nifti_header

__all__ = ["NiftiProxy"]

_FLOATS = {"float32", "float64"}


def _float_name(dtype: Any) -> str | None:
    """None, or the float the caller asked for; anything but float32/float64 raises."""
    if dtype is None:
        return None
    name = np.dtype(dtype).name
    if name not in _FLOATS:
        raise ValueError(f"dtype must be None, float32 or float64, got {name!r}")
    return name


class NiftiProxy:
    """Shape, dtype and header of a ``.nii``/``.nii.gz`` without its data; indexing reads the region.

    ``dtype`` is what ``proxy[sel]`` returns: None (float32 when the header scales, else the stored
    dtype, as ``read_nifti``) or float32/float64 (nibabel's ``get_fdata(dtype=...)``).
    """

    __slots__ = ("_attrs", "_dtype", "path")

    def __init__(self, path: str | os.PathLike[str], dtype: Any = None) -> None:
        self.path = os.fspath(path)
        self._dtype = _float_name(dtype)
        self._attrs = read_nifti_header(self.path)

    @property
    def header(self) -> dict[str, Any]:
        """Every header attribute ``read_nifti`` returns (affine, spacing, scl_*, form codes, extensions...)."""
        return dict(self._attrs)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self._attrs["shape_on_disk"])

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        """The stored dtype with the file's byte order, as nibabel's ``get_data_dtype``."""
        return np.dtype(self._attrs["disk_dtype"])

    @property
    def affine(self) -> np.ndarray:
        return self._attrs["affine"]

    @property
    def zooms(self) -> tuple[float, ...]:
        return tuple(self._attrs["spacing"])

    @property
    def scl_slope(self) -> float:
        return self._attrs["scl_slope"]

    @property
    def scl_inter(self) -> float:
        return self._attrs["scl_inter"]

    def __getitem__(self, selector: Any) -> np.ndarray:
        return read_nifti(self.path, selector, self._dtype)[0]

    def get_fdata(self, dtype: Any = np.float64) -> np.ndarray:
        """The whole volume as float, nibabel's ``get_fdata`` (float64 by default)."""
        name = _float_name(dtype)
        if name is None:
            raise ValueError("get_fdata needs float32 or float64")
        return read_nifti(self.path, None, name)[0]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        out = read_nifti(self.path, None, self._dtype)[0]
        return out if dtype is None else out.astype(dtype, copy=False)

    def __repr__(self) -> str:
        return f"NiftiProxy({self.path!r}, shape={self.shape}, dtype={self.dtype})"
