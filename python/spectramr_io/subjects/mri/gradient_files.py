"""The ``.bval`` and ``.bvec`` files of a diffusion series."""

from __future__ import annotations

from pathlib import Path

__all__ = ["parse_bval_file", "parse_bvec_file"]


def parse_bval_file(path: Path) -> list[float]:
    """The b-values (s/mm^2) of a BIDS ``.bval`` file, on one line or on several."""
    return [float(t) for t in path.read_text().split()]


def parse_bvec_file(path: Path) -> list[list[float]]:
    """The ``[x, y, z]`` of each direction of a BIDS ``.bvec`` file (3 rows, one column each)."""
    lines = path.read_text().split("\n")
    rows = [[float(t) for t in line.split()] for line in lines if line.strip()]
    if len(rows) != 3:
        raise ValueError(
            f"Expected 3 rows in .bvec file {path}; got {len(rows)}. "
            "BIDS spec: rows = (x, y, z), columns = N gradient directions."
        )
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(
            f".bvec file {path} has inconsistent column counts across rows: "
            f"{[len(r) for r in rows]}."
        )
    return [list(v) for v in zip(*rows, strict=True)]
