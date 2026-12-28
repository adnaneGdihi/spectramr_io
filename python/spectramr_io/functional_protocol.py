"""The acquisition of a functional series: how the volumes and slices follow each other. SIMULATED data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io.sequence_library import parsed_sequence, write_sequence

__all__ = ["FunctionalProtocol"]

_FAMILIES = ("echo_planar", "gradient_echo", "spin_echo_planar")


@dataclass(frozen=True)
class FunctionalProtocol:
    """``volumes`` volumes of the slices. ``echo_planar``: one excitation per slice and volume, a
    volume every ``tr_s``. ``spin_echo_planar``: the same with a 180 at half the echo time, which sees the fall of R2
    alone at its centre. ``gradient_echo`` (slow): one line per ``line_tr_ms``, slices one after
    the other. ``slice_order`` is ``interleaved`` (even slices first) or ``sequential``."""

    volumes: int
    matrix: tuple[int, int] = (64, 64)
    fov_mm: tuple[float, float] = (224.0, 224.0)
    family: str = "echo_planar"
    te_ms: float = 35.0
    tr_s: float | None = None
    line_tr_ms: float | None = None
    flip_deg: float = 77.0
    slice_order: str = "interleaved"
    dwell_us: float = 4.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILIES:
            raise ValueError(f"unknown family {self.family!r}; known: {list(_FAMILIES)}")
        if self.slice_order not in ("interleaved", "sequential"):
            raise ValueError(f"unknown slice_order {self.slice_order!r}")
        if not isinstance(self.volumes, int) or self.volumes < 1:
            raise ValueError(f"volumes must be a positive int, got {self.volumes!r}")
        epi = self.family != "gradient_echo"
        if epi and (self.tr_s is None or self.line_tr_ms is not None):
            raise ValueError(f"{self.family} takes tr_s and no line_tr_ms")
        if not epi and (self.line_tr_ms is None or self.tr_s is not None):
            raise ValueError("gradient_echo takes line_tr_ms and no tr_s")

    @property
    def refocused(self) -> bool:
        return self.family == "spin_echo_planar"

    def volume_s(self, slices: int) -> float:
        if self.tr_s is not None:
            return float(self.tr_s)
        return slices * self.matrix[0] * float(self.line_tr_ms or 0.0) * 1e-3

    def options(self, slice_mm: float) -> dict:
        return {
            "matrix": self.matrix, "fov_mm": self.fov_mm, "slice_mm": slice_mm,
            "dwell_us": self.dwell_us, "te_ms": self.te_ms, "flip_deg": self.flip_deg,
            "tr_ms": self.line_tr_ms if self.tr_s is None else self.tr_s * 1e3,
        }  # fmt: skip

    def sequence(self, slice_mm: float) -> Any:
        return parsed_sequence(self.family, **self.options(slice_mm))

    def text(self, slice_mm: float) -> str:
        """The Pulseq file of :meth:`sequence`."""
        return write_sequence(self.family, **self.options(slice_mm))
