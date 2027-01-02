"""Coil maps from a file: ``coil_sensitivity.load_csm_from_file`` of the owner, on the core's readers.

``.pt``/``.pth`` (the root tensor, ``read_pt``), ``.npy`` (``read_npy``) and ``.nii``/``.nii.gz``
(``read_nifti``, as float64 like nibabel's ``get_fdata``); any other suffix raises ``ValueError``
naming it. A real array becomes complex as the owner's ``torch.view_as_complex`` (a trailing axis
of 2) or ``torch.complex(x, 0)`` would: float32 to complex64, float64 to complex128, any other
real dtype raises ``TypeError`` as torch does. The owner's ``expected_shape`` check has no caller
on this path and is not offered.
"""

from __future__ import annotations

import numpy as np

from spectramr_io import _native
from spectramr_io.reorient import c_contiguous

__all__ = ["read_maps"]

_COMPLEX = {np.dtype(np.float32): np.complex64, np.dtype(np.float64): np.complex128}


def _read(path: str) -> np.ndarray:
    if path.endswith((".pt", ".pth")):
        return np.asarray(_native.read_pt(path)[0])
    if path.endswith(".npy"):
        return np.asarray(_native.read_npy(path)[0])
    if path.endswith((".nii", ".nii.gz")):
        return c_contiguous(np.asarray(_native.read_nifti(path)[0], dtype=np.float64))
    raise ValueError(f"Unsupported file format: {path}")


def read_maps(path: str) -> np.ndarray:
    """The complex, C-contiguous maps stored at ``path``."""
    maps = _read(path)
    if np.iscomplexobj(maps):
        return np.ascontiguousarray(maps)
    kind = _COMPLEX.get(maps.dtype)
    if kind is None:
        raise TypeError(f"maps in {path!r} are {maps.dtype}; complex maps need float32 or float64")
    if maps.shape[-1:] == (2,):
        return np.ascontiguousarray(maps[..., 0] + 1j * maps[..., 1]).astype(kind)
    return np.ascontiguousarray(maps).astype(kind)
