"""Phosphorus-31 spectra of a brain, for the acquisitions of ``spectroscopy``. SIMULATED.

:data:`LINES` is the table of Ren et al. 2015 (doi:10.1002/nbm.3384): shift, linewidth, T1 and concentration of twelve signals of the human
brain at 7 T, one set for all of its tissue. Every amount is relative to gamma-ATP at 3.0 mM, which that paper assumes. A scan at
another field is refused: linewidths and T1 depend on it.

A line stands for a multiplet: the couplings of ATP are in its width, so an echo would refocus too much, and only a pulse and its readout
(:class:`PulseAcquire`) are served. Not modelled: exchange between PCr and ATP, membranes, and the difference between grey and white matter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from spectramr_io.nuclei import PHOSPHORUS, Nucleus
from spectramr_io.spectroscopy_engine import Pool, Readout
from spectramr_io.tissue_ops import NUCLEI

__all__ = ["BRAIN", "DOI", "FIELD_T", "LINES", "Line", "PulseAcquire"]

DOI = "10.1002/nbm.3384"
FIELD_T = 7.0


class Line(NamedTuple):
    """``ppm`` from phosphocreatine, the full width at half maximum in Hz, T1 in s and the concentration in mM."""

    ppm: float
    width_hz: float
    t1_s: float
    mm: float


LINES = {
    "PE": Line(6.76, 71.1, 6.33, 2.27),
    "PC": Line(6.24, 62.7, 4.31, 0.30),
    "Pi-ex": Line(5.24, 97.1, 5.80, 0.30),
    "Pi-in": Line(4.82, 66.1, 3.70, 0.85),
    "GPE": Line(3.50, 60.0, 6.79, 0.80),
    "GPC": Line(2.95, 62.7, 5.82, 1.32),
    "PCr": Line(0.0, 48.4, 3.39, 4.37),
    "ATP-gamma": Line(-2.52, 122.6, 1.70, 3.0),
    "ATP-alpha": Line(-7.56, 101.4, 1.35, 3.09),
    "ATP-beta": Line(-16.15, 182.6, 1.13, 2.82),
    "NAD": Line(-8.21, 127.2, 2.07, 0.28),
    "UDPG": Line(-9.72, 101.7, 2.95, 0.08),
}
#: Tissue that holds them, all alike; lesions are left out by :data:`_NONE` or refused.
BRAIN = ("cortical_grey", "deep_grey", *NUCLEI, "white_matter", "cerebellum_brainstem")
#: Tissues whose phosphorus is left out. ASSUMPTION.
_NONE = ("background", "gas", "bone", "fat", "marrow", "csf", "ventricle")


@dataclass(frozen=True)
class PulseAcquire(Readout):
    """One pulse of ``flip_deg`` every ``tr_ms`` and the decay from ``delay_ms`` after it. The published widths hold the field of
    that study's voxel, so give maps and scanner a flat field, or lines come out wider. ``bandwidth_hz`` holds the spectrum at 7 T, whose
    ATP-beta lies 1949 Hz from PCr."""

    bandwidth_hz: float = 6000.0
    flip_deg: float = 90.0
    delay_ms: float = 0.5
    nucleus: Nucleus = field(default=PHOSPHORUS, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (0 < self.flip_deg <= 180 and 0 <= self.delay_ms < self.tr_ms):
            raise ValueError("phosphorus: flip_deg must be in (0, 180] and delay_ms in [0, tr_ms)")

    @property
    def te_ms(self) -> float:
        return self.delay_ms

    def left(self, t1_ms: float) -> float:
        """Ernst's steady state, without what the pulse makes of it."""
        e1 = math.exp(-self.tr_ms / t1_ms)
        return (1 - e1) / (1 - e1 * math.cos(math.radians(self.flip_deg)))

    def flip(self, b1: Any) -> Any:
        return (math.radians(self.flip_deg) * b1).sin()

    def pools(self, tissue: str, f0_mhz: float, concentrations: Mapping | None) -> list[Pool]:
        amounts = _amounts(tissue, concentrations)
        if amounts and not math.isclose(f0_mhz, self.nucleus.gamma_mhz_t * FIELD_T, rel_tol=1e-6):
            raise ValueError(
                f"phosphorus: the lines were measured at {FIELD_T} T and hold only there"
            )
        return [
            Pool(name, mm, 1e3 * LINES[name].t1_s, 1e3 / (math.pi * LINES[name].width_hz),
                 ([LINES[name].ppm * f0_mhz], [1.0]))
            for name, mm in amounts.items()
        ]  # fmt: skip

    def note(self, tissue: str, concentrations: Mapping | None) -> dict:
        return {
            name: {**LINES[name]._asdict(), "mm": mm, "doi": DOI if mm == LINES[name].mm else None}
            for name, mm in _amounts(tissue, concentrations).items()
        }


def _amounts(tissue: str, concentrations: Mapping | None) -> dict[str, float]:
    own = (concentrations or {}).get(tissue)
    if own is None and tissue not in BRAIN and tissue not in _NONE:
        raise ValueError(
            f"phosphorus: nothing is held for {tissue!r}; give {{{tissue!r}: {{name: mM}}}} with concentrations="
        )
    out = {k: v.mm for k, v in LINES.items()} if tissue in BRAIN else {}
    for name, mm in (own or {}).items():
        if name not in LINES:
            raise ValueError(f"phosphorus: unknown signal {name!r}; known: {list(LINES)}")
        if not (math.isfinite(mm) and mm >= 0):
            raise ValueError(f"phosphorus: {name} in {tissue} must be at least 0 mM, got {mm}")
        out[name] = float(mm)
    return out
