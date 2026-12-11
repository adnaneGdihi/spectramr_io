"""Writers: the compiled core's ``write_nifti`` (``pair=True`` writes a ``.hdr``/``.img`` pair)."""

from __future__ import annotations

from spectramr_io._native import write_nifti

__all__ = ["write_nifti"]
