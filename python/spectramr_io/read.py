"""Readers: the compiled core's ``read_nifti`` (a path or an in-memory buffer), ``list_mat``,
``read_morph_data`` and the surface readers ``read_gifti`` and ``read_cifti`` (float32 arrays)."""

from __future__ import annotations

from spectramr_io._native import list_mat, read_cifti, read_gifti, read_morph_data, read_nifti

__all__ = ["list_mat", "read_cifti", "read_gifti", "read_morph_data", "read_nifti"]
