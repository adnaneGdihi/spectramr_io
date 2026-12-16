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


def _name(dtype: Any) -> str | None:
    """The dtype as the name ``read_nifti`` takes; it alone validates which names are floats."""
    return None if dtype is None else np.dtype(dtype).name


def _frozen(v: Any) -> Any:
    """A read-only view of an ndarray (a copy of a list), so a caller cannot edit the proxy's cached header."""
    if isinstance(v, np.ndarray):
        v = v.view()
        v.flags.writeable = False
    return list(v) if isinstance(v, list) else v


class NiftiProxy:
    """Shape, dtype and header of a ``.nii``/``.nii.gz`` without its data; indexing reads the region.

    ``dtype`` is what ``proxy[sel]`` returns: None (float32 when the header scales, else the stored
    dtype, as ``read_nifti``) or float32/float64 (nibabel's ``get_fdata(dtype=...)``).
    """

    __slots__ = ("_attrs", "_dtype", "path")

    def __init__(self, path: str | os.PathLike[str], dtype: Any = None) -> None:
        self.path = os.fspath(path)
        self._dtype = _name(dtype)
        self._attrs = read_nifti_header(self.path)

    @property
    def header(self) -> dict[str, Any]:
        """Every header attribute ``read_nifti`` returns (affine, spacing, scl_*, form codes, extensions...)."""
        return {k: _frozen(v) for k, v in self._attrs.items()}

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
        return _frozen(self._attrs["affine"])

    @property
    def zooms(self) -> tuple[float, ...]:
        return tuple(self._attrs["spacing"])

    @property
    def scl_slope(self) -> float:
        return self._attrs["scl_slope"]

    @property
    def scl_inter(self) -> float:
        return self._attrs["scl_inter"]

    def _read(self, selector: Any, dtype: str | None) -> np.ndarray:
        return read_nifti(self.path, selector, dtype)[0]

    def __getitem__(self, selector: Any) -> np.ndarray:
        return self._read(selector, self._dtype)

    def get_fdata(self, dtype: Any = np.float64) -> np.ndarray:
        """The whole volume as float, nibabel's ``get_fdata`` (float64 by default)."""
        return self._read(None, _name(dtype))

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        out = self._read(None, self._dtype)
        if dtype is not None and np.dtype(dtype) != out.dtype:
            if copy is False:
                raise ValueError(f"converting {out.dtype} to {np.dtype(dtype)} needs a copy")
            return out.astype(dtype)
        return out  # a fresh read is already a private array, so copy=True holds

    def __repr__(self) -> str:
        return f"NiftiProxy({self.path!r}, shape={self.shape}, dtype={self.dtype})"
