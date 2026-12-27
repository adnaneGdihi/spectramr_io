"""Published sizes of a functional experiment by field strength, each with its source.

:data:`TABLE` holds what was measured: field, voxel, echo time, subjects, DOI. :func:`value` gives a
quantity at a field: ``measured`` at a tabulated one, ``interpolated`` between two (linear in the
field), ``extrapolated`` beyond the fields it was measured at (the nearest value, a relaxation rate
along its line), never
outside :data:`FIELDS_T`, where nothing was measured and the call raises. An entry whose ``doi`` is None is an ASSUMPTION
and says so. The numbers were read in the abstract, table or conference report named in ``note``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

__all__ = [
    "FIELDS_T", "NOISE_SHARES", "TABLE", "TISSUE_NOISE", "Entry", "Value", "published_table",
    "temporal_snr", "value",
]  # fmt: skip

#: Fields at which any of this was measured, T.
FIELDS_T = (0.5, 7.0)

_ZWAAG = "10.1016/j.neuroimage.2009.05.015"
_PETERS = "10.1016/j.mri.2007.02.014"
_KRUGER = "10.1002/mrm.1240"
_HUTTON = "10.1016/j.neuroimage.2011.04.018"
_CAMPBELL = "10.1148/radiol.2019190452"
_GATI = "10.1002/mrm.1910380220"
_GONZALEZ = "10.1016/j.neuroimage.2010.11.020"


@dataclass(frozen=True)
class Entry:
    """One measured value. ``spread`` is the published +- in the unit of ``value`` (0: none given)."""

    quantity: str
    field_t: float
    value: float
    spread: float
    unit: str
    doi: str | None
    note: str
    te_ms: tuple[float, ...] = ()
    voxel_mm: tuple[float, ...] = ()


@dataclass(frozen=True)
class Value:
    """A quantity at one field: ``status`` is ``measured``, ``interpolated``, ``extrapolated`` or
    ``assumption``; ``doi`` the sources it rests on."""

    value: float
    status: str
    doi: tuple[str, ...]


def _t2_star(tissue: str, rows: tuple, voxel: tuple = (2.1, 2.1, 8.0)) -> tuple[Entry, ...]:
    note = "six subjects, corrected for through-slice dephasing; conference report 926, ISMRM 2006"
    return tuple(
        Entry(f"t2_star_{tissue}", f, v, 0.0, "ms", _PETERS, note, (), voxel) for f, v in rows
    )


def _low_t2_star(tissue: str, value: float, spread: float) -> Entry:
    note = "quoted by 10.3390/s23208428, which found 86 (grey) and 78 ms (white) at 0.5 T"
    return Entry(f"t2_star_{tissue}", 0.55, value, spread, "ms", _CAMPBELL, note)


#: Everything measured, by quantity and field.
TABLE: tuple[Entry, ...] = (
    Entry("bold_r2_star", 0.55, 0.26, 0.025, "1/s", "10.1002/mrm.28657",
          "visual, 2.1 +- 0.2 % of the activated voxels over TE; conference report 3866, ISMRM 2020",
          (80.0,), (3.3, 3.3, 3.0)),
    Entry("bold_r2_star", 1.5, 0.51, 0.06, "1/s", _ZWAAG, "motor, six subjects; abstract",
          (30.0, 80.0), (1.0, 1.0, 3.0)),
    Entry("bold_r2_star", 3.0, 0.98, 0.08, "1/s", _ZWAAG, "motor, six subjects; abstract",
          (22.0, 65.0), (1.0, 1.0, 3.0)),
    Entry("bold_r2_star", 7.0, 2.55, 0.22, "1/s", _ZWAAG, "motor, six subjects; abstract",
          (18.0, 43.0), (1.0, 1.0, 3.0)),
    _low_t2_star("cortical_grey", 86.0, 9.0),
    *_t2_star("cortical_grey", ((1.5, 89.3), (3.0, 59.7), (7.0, 32.7)), (2.1, 2.1, 3.0)),
    _low_t2_star("white_matter", 72.0, 12.0),
    *_t2_star("white_matter", ((1.5, 71.7), (3.0, 54.6), (7.0, 28.6))),
    # The mean of the rates of the caudate nucleus and the putamen, left and right.
    *_t2_star("deep_grey", ((1.5, 58.5), (3.0, 45.6), (7.0, 23.3))),
    Entry("noise_ratio", 3.0, 1 / 88.5, 0.0, "1", _KRUGER,
          "grey matter, 1 to 75 mm^3, field strengths 1.5 to 7 T on one curve "
          "(10.1016/j.neuroimage.2005.01.007); as tabulated by " + _HUTTON),
    Entry("noise_ratio", 7.0, 1 / 90.1, 0.0, "1", "10.1016/j.neuroimage.2005.01.007",
          "grey matter, 1 to 75 mm^3; as tabulated by " + _HUTTON, (20.0,)),
    Entry("vein_ratio", 0.5, 13.3 / 1.4, 0.0, "1", _GATI, "visual, vessels over tissue; abstract"),
    Entry("vein_ratio", 1.5, 18.4 / 1.9, 0.0, "1", _GATI, "visual, vessels over tissue; abstract"),
    Entry("vein_ratio", 4.0, 15.1 / 3.3, 0.0, "1", _GATI, "visual, vessels over tissue; abstract"),
)  # fmt: skip

#: Physiological noise over signal in each tissue, relative to grey matter: 0.0053, 0.0067 and
#: 0.0095 at 3 T (``_GONZALEZ``, table 1); deep grey matter and brainstem as cortex, an ASSUMPTION.
TISSUE_NOISE = {
    "cortical_grey": 1.0, "deep_grey": 1.0, "cerebellum_brainstem": 1.0, "white_matter": 0.79,
    "csf": 1.42, "ventricle": 1.42,
}  # fmt: skip
#: Named ratios of physiological noise to the signal of grey matter, ``(field_t, ratio, doi)``. The two
#: measurements at 3 T disagree by a factor of 1.7; the first is that of :data:`TABLE`, the default.
NOISE_RATIOS = {
    "kruger_2001": (3.0, 1 / 88.5, _KRUGER),
    "gonzalez_castillo_2011": (3.0, 0.0067, _GONZALEZ),
}
#: Shares of the variance of the physiological noise. An ASSUMPTION between two measurements at 7 T
#: that disagree: the cycles of breath and heart carry 3 % (10.1016/j.mri.2009.02.004, 1.25 mm) or
#: 43 % (``_HUTTON``, 3 mm, motion set aside); slow fluctuations carry the rest.
NOISE_SHARES = {"low_frequency": 0.7, "respiratory": 0.15, "cardiac": 0.15}
#: Quantities that rest on rates (linear in the field) while the table holds times.
_AS_RATE = ("t2_star_",)


def published_table(quantity: str | None = None) -> list[dict]:
    """The rows of :data:`TABLE`, all or those of ``quantity``."""
    return [asdict(e) for e in TABLE if quantity in (None, e.quantity)]


def value(quantity: str, field_t: float) -> Value:
    """``quantity`` at ``field_t``; relaxation times are interpolated as rates."""
    rows = sorted((e for e in TABLE if e.quantity == quantity), key=lambda e: e.field_t)
    if not rows:
        known = sorted({e.quantity for e in TABLE})
        raise ValueError(f"no published value of {quantity!r}; known: {known}")
    field = float(field_t)
    # A nominal 3 T magnet runs at 2.89 T, and 7 T at 6.98.
    for e in rows:
        if abs(field - e.field_t) <= 0.05 * e.field_t:
            return Value(e.value, "measured", (e.doi,))
    if not FIELDS_T[0] <= field <= FIELDS_T[1]:
        raise ValueError(
            f"{quantity}: nothing was measured at {field} T, only from {FIELDS_T[0]} to "
            f"{FIELDS_T[1]} T; give the size yourself"
        )
    rate = quantity.startswith(_AS_RATE)
    size = lambda e: 1.0 / e.value if rate else e.value  # noqa: E731
    low = max((e for e in rows if e.field_t < field), key=lambda e: e.field_t, default=None)
    high = min((e for e in rows if e.field_t > field), key=lambda e: e.field_t, default=None)
    if low is None or high is None:
        end = low or high
        if not rate or len(rows) < 2:
            return Value(end.value, "extrapolated", (end.doi,))
        # A rate goes on along the line of the two nearest fields.
        low, high = rows[:2] if low is None else rows[-2:]
    share = (field - low.field_t) / (high.field_t - low.field_t)
    out = (1 - share) * size(low) + share * size(high)
    doi = tuple(dict.fromkeys((low.doi, high.doi)))
    status = "interpolated" if 0 <= share <= 1 else "extrapolated"
    return Value(1.0 / out if rate else out, status, doi)


def temporal_snr(snr0: float, noise_ratio: float) -> float:
    """``SNR0 / sqrt(1 + (lambda SNR0)^2)``: the temporal SNR of images of SNR ``snr0`` when the
    physiological noise is ``noise_ratio`` times the signal (Krueger and Glover 2001)."""
    return snr0 / math.sqrt(1.0 + (noise_ratio * snr0) ** 2)
