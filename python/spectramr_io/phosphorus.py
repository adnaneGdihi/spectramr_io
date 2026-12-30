"""Phosphorus-31 spectra of a brain, a muscle, a liver and a heart, for the acquisitions of ``spectroscopy``. SIMULATED.

:data:`LINES` is the table of Ren et al. 2015 (doi:10.1002/nbm.3384): shift, linewidth, T1 and concentration of twelve signals of the human
brain at 7 T, one set for all of its tissue. Every amount is relative to gamma-ATP at 3.0 mM, which that paper assumes. A scan at
another field is refused for a brain: linewidths and T1 depend on it.

:data:`BODY` holds muscle, liver and heart at 7 T under the same names, where PE and GPC stand for all phosphomonoesters and
phosphodiesters of a muscle. Read were the T1 of calf muscle and the width of its PCr (doi:10.1002/mrm.22057) and the amounts of a liver
(doi:10.1002/jmri.26225) and the ratio of PCr to ATP of a heart (doi:10.64898/2026.09.04.26362251, a preprint). The amounts of muscle, with
8.2 mM of ATP as its usual reference, and all other widths and T1 are ASSUMPTIONS, and their ``doi`` in the record is None.
:data:`BODY_3T` holds them at 3 T, with the same amounts, and the field of the maps chooses. Read were the T1 of PCr, Pi and ATP in calf
muscle (doi:10.1002/mrm.10426) and those of PCr and ATP-gamma in a heart (doi:10.1002/mrm.21867). The T1 of the rest and of a liver are ASSUMPTIONS
near those at 7 T, and so are the widths: those of 7 T times 3/7, or 35 Hz where the couplings of ATP make the width.

A line stands for a multiplet: the couplings of ATP are in its width, so an echo would refocus too much, and only a pulse and its readout
(:class:`PulseAcquire`) are served. Not modelled: exchange between PCr and ATP, membranes, blood in a heart, and the difference between grey and white matter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from spectramr_io.nuclei import PHOSPHORUS, Nucleus
from spectramr_io.spectroscopy_engine import Pool, Readout
from spectramr_io.tissue_ops import NUCLEI, checked_amounts

__all__ = ["BODY", "BODY_3T", "BRAIN", "DOI", "FIELD_T", "LINES", "Line", "PulseAcquire"]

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
_MUSCLE_DOI, _LIVER_DOI = "10.1002/mrm.22057", "10.1002/jmri.26225"


def _lines(widths: float, rows: Mapping[str, tuple[float, float]], **own: float) -> dict[str, Line]:
    """``{name: (T1 s, mM)}`` at the shifts of :data:`LINES`, ``widths`` wide but for those of ``own``."""
    return {k: Line(LINES[k].ppm, own.get(k, widths), t1, mm) for k, (t1, mm) in rows.items()}


#: ``{tissue: (lines, DOI of the T1, DOI of the amounts)}``.
BODY: dict[str, tuple[dict[str, Line], str | None, str | None]] = {
    "muscle": (_lines(40.0, {
        "PE": (3.1, 0.5), "Pi-in": (6.3, 4.0), "GPC": (6.0, 3.0), "PCr": (4.0, 33.0), "ATP-gamma": (3.3, 8.2),
        "ATP-alpha": (1.8, 8.2), "ATP-beta": (1.8, 8.2),
    }, PCr=11.2), _MUSCLE_DOI, None),
    "liver": (_lines(70.0, {
        "PE": (4.0, 1.61), "PC": (4.0, 1.47), "Pi-in": (3.0, 1.42), "GPE": (6.0, 3.38), "GPC": (6.0, 3.31), "ATP-gamma": (0.5, 2.56),
        "ATP-alpha": (0.5, 2.42), "ATP-beta": (0.5, 2.42), "NAD": (2.0, 1.21), "UDPG": (2.0, 0.74),
    }), None, _LIVER_DOI),
    "myocardium": (_lines(50.0, {
        "PCr": (4.0, 1.78 * 5.0), "ATP-gamma": (3.0, 5.0), "ATP-alpha": (1.8, 5.0), "ATP-beta": (1.8, 5.0),
    }), None, None),
}  # fmt: skip
_CALF_DOI, _HEART_DOI = "10.1002/mrm.10426", "10.1002/mrm.21867"
_ATP = {"ATP-gamma": 35.0, "ATP-alpha": 35.0, "ATP-beta": 35.0}


def _at_3t(tissue: str, t1_doi: str | None, **t1_s: float) -> tuple[dict[str, Line], str | None, str | None]:
    """The row of ``tissue`` at 3 T: its amounts, ``t1_s`` where it is another one, and narrower lines."""
    lines, _, amounts = BODY[tissue]
    held = {
        k: x._replace(width_hz=_ATP.get(k, x.width_hz * 3 / 7), t1_s=t1_s.get(k.replace("-", "_"), x.t1_s))
        for k, x in lines.items()
    }  # fmt: skip
    return held, t1_doi, amounts


#: :data:`BODY` at 3 T.
BODY_3T = {
    "muscle": _at_3t("muscle", _CALF_DOI, PCr=6.4, Pi_in=5.2, ATP_gamma=4.5, ATP_alpha=2.6, ATP_beta=3.5),
    "liver": _at_3t("liver", None),
    "myocardium": _at_3t("myocardium", _HEART_DOI, PCr=5.8, ATP_gamma=3.1, ATP_alpha=2.5, ATP_beta=2.5),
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
        field_t = _field(tissue, f0_mhz)
        lines = _with(tissue, concentrations, field_t)
        if lines and not math.isclose(f0_mhz, self.nucleus.gamma_mhz_t * field_t, rel_tol=1e-6):
            fields = f"{FIELD_T} T" + (" and 3.0 T" if tissue in BODY else "")
            raise ValueError(
                f"phosphorus: the lines of {tissue!r} were measured at {fields} and hold only there"
            )
        return [
            Pool(name, line.mm, 1e3 * line.t1_s, 1e3 / (math.pi * line.width_hz), ([line.ppm * f0_mhz], [1.0]))
            for name, line in lines.items()
        ]  # fmt: skip

    def note(self, tissue: str, f0_mhz: float, concentrations: Mapping | None) -> dict:
        field_t = _field(tissue, f0_mhz)
        held, t1, amounts = _table(tissue, field_t)
        own = {"t1_doi": t1} if tissue in BODY else {}
        return {
            name: {**line._asdict(), "doi": amounts if held.get(name) == line else None, **own}
            for name, line in _with(tissue, concentrations, field_t).items()
        }


def _field(tissue: str, f0_mhz: float) -> float:
    """The field, T, whose lines ``tissue`` takes at ``f0_mhz``."""
    low = math.isclose(f0_mhz, PHOSPHORUS.gamma_mhz_t * 3.0, rel_tol=1e-6)
    return 3.0 if low and tissue in BODY_3T else FIELD_T


def _table(tissue: str, field_t: float) -> tuple[dict[str, Line], str | None, str | None]:
    """The lines of ``tissue`` and the DOIs of their T1 and amounts, as a row of :data:`BODY`; none where nothing is held."""
    return (BODY_3T if field_t == 3.0 else BODY).get(tissue, (LINES if tissue in BRAIN else {}, DOI, DOI))


def _with(tissue: str, concentrations: Mapping | None, field_t: float) -> dict[str, Line]:
    """The lines of ``tissue`` with the amounts of ``concentrations``; a signal that it does not hold is that of the brain,
    and unknown at 3 T. None of such a signal, 0 mM, is no line at any field."""
    out = dict(_table(tissue, field_t)[0])
    held, own = bool(out) or tissue in _NONE, set(out)
    for name, mm in checked_amounts(tissue, concentrations, LINES, "phosphorus", held=held).items():
        if name not in own:
            if mm == 0:
                continue
            if field_t != FIELD_T:
                raise ValueError(
                    f"phosphorus: unknown metabolite {name!r} of {tissue!r} at {field_t:g} T, where its T1 and width are not held; "
                    f"known: {sorted(own)}"
                )
        out[name] = out.get(name, LINES[name])._replace(mm=mm)
    return out
