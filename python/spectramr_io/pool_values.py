"""The numbers of :mod:`tissue_pools`: the solutes, and the pools of the brain with their status and
reference. ``pool_values_organs`` has those of the other tissues. SIMULATED data."""

from __future__ import annotations

from dataclasses import dataclass

from spectramr_io.pool_values_organs import organ_rows

__all__ = ["BOUND", "FIELDS_T", "POOLS", "SOLUTES", "Solute"]

_STANISZ = "Stanisz et al. 2005, doi:10.1002/mrm.20605, in vitro, as the pulseq-cest library has it"
_VANZIJL = "van Zijl et al. 2018, doi:10.1016/j.neuroimage.2017.04.045, Table 1"
_HUA = "Hua et al. 2007, doi:10.1002/mrm.21387: 2.34 (0.17) ppm upfield, white matter at 3 T"
_GLIOMA = (
    "Tozer et al. 2011, doi:10.1002/nbm.1614: bound fraction 6.0 % to 1.7 %, seven gliomas of grade "
    "II and one of grade III"
)
_AROUND = "as the 2.2 % of normal-appearing peritumoral tissue in Tozer et al. 2011"
_CHRONIC = "size assumed; lower in lesions: Davies et al. 2004, doi:10.1191/1352458504ms1105oa"
_ACUTE = "size assumed; most abnormal when enhancing: Levesque et al. 2010, doi:10.1002/mrm.22244"
_RAT = "rat 9L tumour at 9.4 T, fitted fraction {}: doi:10.1002/mrm.29675, Table 1"
_ACID = "pH fall of 0.4 assumed, rate as 10^pH; slower in ischaemia: Zhou et al. 2003, doi:10.1038/nm907"

#: Protons of pure water, mM.
_WATER_MM = 111e3
#: Fields the values are used at, T. The bound pool's were alike at 1.5 and 3 T (Stanisz 2005), and
#: van Zijl 2018 keeps one set from 1.5 to 7 T and above; positions are in ppm at any field.
FIELDS_T = (1.5, 7.0)


@dataclass(frozen=True)
class Solute:
    """The line of a dissolved pool: ``ppm`` from water, positive downfield; T1 and T2 in ms. A pool of
    several ``lines`` shares its protons equally among them, and ``ppm`` is their mean."""

    ppm: float
    t1_ms: float
    t2_ms: float
    lines: tuple[float, ...] = ()

    @property
    def positions(self) -> tuple[float, ...]:
        return self.lines or (self.ppm,)


#: Positions and T2 of van Zijl 2018, Table 1; ``hydroxyl`` is its myo-inositol and, outside the brain,
#: glycosaminoglycan or glycogen. Phosphocreatine is at 2.6 ppm (doi:10.1002/mrm.29907), with the T2 of
#: creatine there. The T1 of 1.3 s is an assumption, that of the pulseq-cest library.
SOLUTES = {
    "amide": Solute(3.5, 1300.0, 100.0),
    "guanidinium": Solute(2.0, 1300.0, 170.0),
    "amine": Solute(3.0, 1300.0, 200.0),
    "hydroxyl": Solute(0.9, 1300.0, 55.0),
    "phosphocreatine": Solute(2.6, 1300.0, 55.0),
    "noe": Solute(-2.75, 1300.0, 5.0, (-1.75, -2.25, -2.75, -3.25, -3.75)),
}
#: Protons in mM (of all lines) and rate in 1/s of grey matter.
_IN_GREY = {
    "amide": (72.0, 30.0),
    "guanidinium": (20.0, 1100.0),
    "amine": (20.0, 5500.0),
    "hydroxyl": (45.0, 2000.0),
    "noe": (500.0, 16.0),
}
_PHOSPHOCREATINE = {
    "phosphocreatine_ratio": (0.0, "assumption", "not known, none taken"),
    "phosphocreatine_rate": (
        200.0,
        "assumption",
        "where the fit of doi:10.1016/j.jocmr.2026.102739 starts",
    ),
}

_Value = tuple[float, str, str]
BOUND = ("bound_ratio", "bound_rate", "bound_t2_us", "bound_ppm")


def _bound(ratio: float, rate: float, t2_us: float, ref: str) -> dict[str, _Value]:
    values = zip(BOUND, (ratio, rate, t2_us), strict=False)
    shift = {"bound_ppm": (-2.34, "assumption", "as white matter")}
    return {n: (v, "source", ref) for n, v in values} | shift


def _solutes(status: str, ref: str) -> dict[str, _Value]:
    out = {}
    for name, (mm, rate) in _IN_GREY.items():
        out[f"{name}_ratio"] = (mm / _WATER_MM, status, ref)
        out[f"{name}_rate"] = (rate, status, ref)
    return out | _PHOSPHOCREATINE


def _scaled(row: dict[str, _Value], name: str, by: float, status: str, ref: str) -> dict:
    return {**row, name: (row[name][0] * by, status, ref)}


def _table() -> dict[str, dict[str, _Value]]:
    guess = "assumption"
    grey = _bound(5.5e3 / _WATER_MM, 40.0, 9.0, _VANZIJL) | _solutes("source", _VANZIJL)
    white = _bound(0.139, 23.0, 10.0, _STANISZ) | _solutes(guess, "as grey matter")
    white["bound_ppm"] = (-2.34, "source", _HUA)
    mean = {
        n: ((v[0] + white[n][0]) / 2, guess, "mean of grey and white matter")
        for n, v in grey.items()
    }
    none = dict.fromkeys(grey, (0.0, guess, "no exchanging pool"))
    none["bound_t2_us"] = (10.0, guess, "unused: the pool is empty")
    lesion = {n: (v[0], guess, "as white matter") for n, v in white.items()}
    # Fractions to ratios: f / (1 - f).
    solid = (0.017 / 0.983) / (0.060 / 0.940)
    around = (0.022 / 0.978) / (0.060 / 0.940)
    tumour = _scaled(lesion, "bound_ratio", solid, "derived", _GLIOMA)
    tumour = _scaled(tumour, "amide_ratio", 0.13 / 0.10, "derived", _RAT.format("0.13 to 0.10 %"))
    tumour = _scaled(tumour, "noe_ratio", 0.95 / 1.53, "derived", _RAT.format("0.95 to 1.53 %"))
    return organ_rows(grey, none) | {
        "cortical_grey": grey,
        "deep_grey": {n: (v[0], guess, "as cortical grey") for n, v in grey.items()},
        "white_matter": white,
        "cerebellum_brainstem": mean,
        "csf": none,
        "ventricle": none,
        "fat": none,
        "ms_lesion": _scaled(lesion, "bound_ratio", 0.65, guess, _CHRONIC),
        "ms_enhancing": _scaled(lesion, "bound_ratio", 0.4, guess, _ACUTE),
        "stroke": _scaled(mean, "amide_rate", 10**-0.4, guess, _ACID),
        "tumour_rim": tumour,
        "tumour_core": tumour,
        "oedema": _scaled(lesion, "bound_ratio", around, guess, _AROUND),
    }


#: Label to quantity to ``(value, status, reference)``.
POOLS = _table()
