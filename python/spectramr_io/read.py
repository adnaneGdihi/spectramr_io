"""Readers: the compiled core's ``read_nifti`` and ``read_dicom`` (each a path or an in-memory
buffer), ``list_mat`` and ``read_morph_data``."""

from __future__ import annotations

from spectramr_io._native import list_mat, read_dicom, read_morph_data, read_nifti

__all__ = ["list_mat", "read_dicom", "read_morph_data", "read_nifti"]
