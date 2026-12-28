"""Concentration, T1 and T2 of the metabolites that proton spectroscopy sees in a brain, its lesions and, from ``body_metabolites``, other tissue. SIMULATED.

:func:`tissue_metabolites` gives the table of one tissue. Every number has a status: ``source`` (read in the paper of its
DOI), ``derived`` (computed from one: a ratio, or the value of another tissue of the same paper) or ``assumption``. The relaxation times are used at every
field; they were measured at 3 T unless their note says otherwise.

Concentrations are mmol per litre of tissue. Papers count per litre or kilogram, of tissue or of its water, and differ by a fifth
between them; the numbers here are taken as printed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

from spectramr_io.body_metabolites import BODY, BODY_EMPTY
from spectramr_io.spin_systems import SPINS
from spectramr_io.tissue_ops import with_nuclei

__all__ = ["BRAIN", "EMPTY", "GABA_MM", "TISSUES", "Metabolite", "tissue_metabolites"]


@dataclass(frozen=True)
class Metabolite:
    """One metabolite in one tissue. ``status`` is that of the concentration, ``relaxation_status`` that of T1 and T2, whichever is weaker."""

    mm: float
    t1_ms: float
    t2_ms: float
    status: str
    doi: str | None
    relaxation_status: str
    relaxation_doi: tuple[str, ...]
    note: str = ""


_GASPAROVIC = "10.1002/mrm.20901"
_LI = "10.1002/jmri.21453"
_MARJANSKA = "10.1002/nbm.1754"
_GANJI = "10.1002/nbm.1767"
_AN = "10.1002/mrm.26612"
_AN_MI = "10.1002/jmri.27259"
_LANDHEER = "10.1002/nbm.3580"
_MADAN = "10.1002/mrm.25352"
_DAVIE = "10.1136/jnnp.63.6.736"
_DUIJN = "10.1148/radiology.183.3.1584925"
_SAPPEY = "10.1002/mrm.1910260211"
_PUTS, _EDDEN = "10.1002/jmri.23817", "10.1002/jmri.22865"

#: ``name: (T1 ms, T2 ms, status, DOIs)`` of white and of grey matter. T2: left (mostly white) and medial (mostly grey) occipital cortex.
#: T1 of NAA, Cr and Cho: white matter, taken for grey matter too; of mI, Glu and Gln: 7 T, grey matter, so assumptions here.
_WHITE_TIMES = {
    "NAA": (1380.0, 309.0, "source", (_LI, _GANJI)),
    "Cr": (1380.0, 156.0, "source", (_LI, _GANJI)),
    "Cho": (1060.0, 224.0, "source", (_LI, _GANJI)),
    "mI": (1290.0, 196.0, "assumption", (_AN_MI, _GANJI)),
    "Glu": (1270.0, 180.0, "assumption", (_AN, _GANJI)),
    "Gln": (1040.0, 180.0, "assumption", (_AN, _GANJI)),
    "Lac": (2000.0, 240.0, "assumption", (_LANDHEER, _MADAN)),
    "GABA": (1310.0, 88.0, "source", (_PUTS, _EDDEN)),
}
_GREY_T2 = {"NAA": 258.0, "Cr": 147.0, "Cho": 241.0, "mI": 197.0, "Glu": 181.0, "Gln": 181.0, "Lac": 240.0, "GABA": 88.0}  # fmt: skip


def _tissue(times: dict, **amounts: tuple) -> dict[str, Metabolite]:
    """``name=(mM, status, DOI, note)`` with the relaxation of ``times``."""
    out = {}
    for name, (mm, status, doi, *note) in amounts.items():
        t1, t2, known, dois = times[name]
        out[name] = Metabolite(mm, t1, t2, status, doi, known, dois, *note)
    return out


def _scaled(base: dict[str, Metabolite], **change: tuple) -> dict[str, Metabolite]:
    """``base`` with ``name=(factor, status, DOI)``; what is not named keeps its value as an assumption."""
    out = {
        k: replace(m, status="assumption", doi=None, note="as the host") for k, m in base.items()
    }
    for name, (factor, status, doi) in change.items():
        m = base[name]
        out[name] = replace(
            m, mm=m.mm * factor, status=status, doi=doi, note=f"{factor} of the host"
        )
    return out


_GREY_TIMES = {
    k: (t1, _GREY_T2[k], "assumption", dois) for k, (t1, _, _, dois) in _WHITE_TIMES.items()
}
_WHITE = _tissue(
    _WHITE_TIMES,
    NAA=(14.26, "source", _GASPAROVIC), Cr=(7.10, "source", _GASPAROVIC), Cho=(2.65, "source", _GASPAROVIC),
    mI=(5.9, "source", _LI), Glu=(6.3, "source", _LI), Gln=(2.2, "source", _LI), Lac=(0.6, "source", _SAPPEY),
)  # fmt: skip
_GREY = _tissue(
    _GREY_TIMES,
    NAA=(17.16, "source", _GASPAROVIC), Cr=(13.98, "source", _GASPAROVIC), Cho=(3.27, "source", _GASPAROVIC),
    mI=(6.4, "source", _MARJANSKA), Glu=(9.6, "source", _MARJANSKA), Gln=(1.5, "source", _MARJANSKA),
    Lac=(0.8, "source", _MARJANSKA, "with threonine"),
)  # fmt: skip
_DEEP = _tissue(
    _GREY_TIMES,
    NAA=(7.8, "source", _MARJANSKA), Cr=(8.0, "source", _MARJANSKA), Cho=(1.5, "source", _MARJANSKA),
    mI=(5.1, "source", _MARJANSKA), Glu=(6.7, "source", _MARJANSKA), Gln=(1.6, "source", _MARJANSKA),
    Lac=(0.6, "source", _MARJANSKA, "with threonine"),
)  # fmt: skip
#: Gliomas of grade 4 (T1 and T2 were measured in tumours for NAA, Cr and Cho; those of white matter are close and are kept).
_TUMOUR = _tissue(
    {k: (t1, t2, "assumption", d) for k, (t1, t2, _, d) in _WHITE_TIMES.items()},
    NAA=(6.3, "source", _LI), Cr=(6.0, "source", _LI), Cho=(1.9, "source", _LI), mI=(6.4, "source", _LI),
    Glu=(5.4, "source", _LI), Gln=(1.5, "source", _LI), Lac=(7.0, "source", _MADAN, "high-grade gliomas"),
)  # fmt: skip
#: NAA 8.73 in relapsing-remitting patients over 11.97 mM in volunteers.
_MS = _scaled(_WHITE, NAA=(0.729, "derived", _DAVIE))
#: Losses of 77, 63 and 54 percent; lactate was seen, its amount here is an ASSUMPTION.
_STROKE = {
    **_scaled(_WHITE, NAA=(0.23, "derived", _DUIJN), Cr=(0.37, "derived", _DUIJN), Cho=(0.46, "derived", _DUIJN)),
    "Lac": replace(_WHITE["Lac"], mm=10.0, status="assumption", doi=None, note="seen in infarcts, amount assumed"),
}  # fmt: skip
#: A necrotic core holds lactate and nothing else: an ASSUMPTION, with the amount of the tumour.
_CORE = {
    "Lac": replace(_TUMOUR["Lac"], status="assumption", doi=None, note="as the rest of the tumour")
}

_BRAIN: dict[str, dict[str, Metabolite]] = with_nuclei(
    {
        "cortical_grey": _GREY,
        "deep_grey": _DEEP,
        "white_matter": _WHITE,
        "cerebellum_brainstem": _scaled(_WHITE),
        "ms_lesion": _MS,
        "stroke": _STROKE,
        "tumour_rim": _TUMOUR,
        "tumour_core": _CORE,
        "oedema": _scaled(_WHITE),
    }
)
#: The tissue of a brain and its lesions.
BRAIN = tuple(_BRAIN)
#: White matter holds what no other tissue has a relaxation for.
_RELAXED = {**_tissue(_WHITE_TIMES, GABA=(0.0, "assumption", None)), **_WHITE}


def _elsewhere(amounts: Mapping[str, tuple], own: Mapping[str, tuple]) -> dict[str, Metabolite]:
    guessed = {k: (t1, t2, "assumption", d) for k, (t1, t2, _, d) in _WHITE_TIMES.items()}
    return _tissue({**guessed, **own}, **amounts)


TISSUES: dict[str, dict[str, Metabolite]] = {
    **_BRAIN, **{tissue: _elsewhere(*rows) for tissue, rows in BODY.items()},
}  # fmt: skip
#: GABA, mmol per litre, which only an edited spectrum holds (``edited_spectra``): occipital cortex, basal ganglia and cerebellum at
#: 7 T (doi:10.1002/nbm.1754). White matter is an ASSUMPTION; a lesion holds none.
GABA_MM = with_nuclei(
    {"cortical_grey": 1.5, "deep_grey": 1.7, "white_matter": 0.6, "cerebellum_brainstem": 1.5}
)
#: Tissues without metabolites here. ASSUMPTION: fluid holds a little lactate and glutamine, muscle creatine.
EMPTY = ("background", "gas", "bone", "fat", "marrow", "csf", "ventricle", "blood", "fluid", *BODY_EMPTY)


def tissue_metabolites(
    tissue: str, concentrations: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, Metabolite]:
    """The metabolites of ``tissue``. ``concentrations`` ``{tissue: {metabolite: mM}}`` replaces or adds amounts (status ``given``), with the
    relaxation of the tissue, or of white matter where it has none. A tissue that is in no list is refused by name."""
    own = (concentrations or {}).get(tissue)
    if own is None and tissue not in TISSUES and tissue not in EMPTY:
        raise ValueError(
            f"spectroscopy: no metabolites are held for {tissue!r}; give {{{tissue!r}: {{name: mM}}}} "
            "with concentrations="
        )
    out = dict(TISSUES.get(tissue, {}))
    for name, mm in (own or {}).items():
        if name not in SPINS:
            raise ValueError(f"spectroscopy: unknown metabolite {name!r}; known: {sorted(SPINS)}")
        if not (math.isfinite(mm) and mm >= 0):
            raise ValueError(f"spectroscopy: {name} in {tissue} must be at least 0 mM, got {mm}")
        base = out.get(name, _RELAXED[name])
        out[name] = replace(base, mm=float(mm), status="given", doi=None, note="")
    return out
