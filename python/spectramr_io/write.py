"""Writers: ``write_nifti`` (``pair=True`` writes a ``.hdr``/``.img`` pair), ``rewrite_h5`` (h5py's
copy-through rewrite) and ``append_h5`` (h5py mode ``"a"``), all in the compiled core."""

from __future__ import annotations

from spectramr_io._native import append_h5, rewrite_h5, write_nifti

__all__ = ["append_h5", "rewrite_h5", "write_nifti"]
