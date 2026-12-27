"""Readers: the compiled core's ``read_nifti`` and ``read_dicom`` (each a path or an in-memory
buffer), ``list_dicom`` and ``read_dicom_volumes`` for folders of several volumes, ``dicom_files``
(what a read of a folder opens), ``list_mat``, ``read_morph_data`` and the surface readers ``read_gifti`` and
``read_cifti`` (float32 arrays)."""

from __future__ import annotations

from spectramr_io._native import (
    dicom_files,
    list_dicom,
    list_mat,
    read_cifti,
    read_dicom,
    read_dicom_volumes,
    read_gifti,
    read_jpeg,
    read_morph_data,
    read_nifti,
)

__all__ = [
    "dicom_files",
    "list_dicom",
    "list_mat",
    "read_cifti",
    "read_dicom",
    "read_dicom_volumes",
    "read_gifti",
    "read_jpeg",
    "read_morph_data",
    "read_nifti",
]
