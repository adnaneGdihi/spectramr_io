"""Reversible dephasing R2' as a property of the patient's tissue, for every gradient echo it is
scanned with. SIMULATED data.

``TissueMaps`` holds T2 and no R2', so a gradient echo decays with T2 and the field it is given alone.
:func:`with_r2_prime` gives the maps a rate per tissue (``TissueMaps.r2_prime``), which ``play``,
``play_volume``, ``scan``, ``scan_volume`` and ``functional_series`` then take unless they are handed a
``t2_prime_ms``: that wins, and the two never add. The rates come from :data:`T2_STAR`, what was
measured: ``R2' = 1 / T2* - 1 / T2`` with the T2 of the tissue in the maps, at least 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io.blood_products import MAGNETIC, R2_PER_PPM, r2_prime_per_s
from spectramr_io.functional_values import FIELDS_T, Value, value
from spectramr_io.late_lesions import column
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = [
    "LESIONS", "OTHER_3T", "R2_PRIME_3T", "SOURCES", "T2_STAR", "Lesion", "t2_star", "tissue_rates",
    "with_r2_prime",
]  # fmt: skip

#: R2' in 1/s at 3 T, linear in the field, of tissue without a measured T2*; one not listed has
#: :data:`OTHER_3T`. ASSUMPTIONS.
R2_PRIME_3T = {
    "cortical_grey": 4.0,
    "deep_grey": 7.0,
    "cerebellum_brainstem": 4.0,
    "white_matter": 3.0,
    "csf": 0.2,
    "fluid": 0.2,
    "urine": 0.2,
    "amniotic_fluid": 0.2,
}
OTHER_3T = 3.0

SOURCES = ("published", "measured")

_STOREY = "10.1002/jmri.20816"
_KIDNEY = "10.1097/rli.0b013e31828b9830"
_LUNG = "10.1002/mrm.22829"
_PROSTATE = "10.1259/bjr.20210461"

#: ``{tissue: {field in T: (T2* in ms, DOI)}}`` outside the brain, whose values ``functional_values``
#: holds. Means of healthy tissue; where a rate was published, its inverse.
#: Heart and liver: 20 people at both fields, 23.4 and 30.0, 39.2 and 69.1 1/s; medians of 20 others are
#: shorter in the heart, 32 and 21 ms, and alike in the liver, 26 and 17 ms (10.1186/s12968-016-0259-9).
#: Kidney: 17 people, smallest voxel, 13.04 and 19.22, 16.47 and 28.27 1/s. Spleen: 7 people. Muscle: the
#: calf, mean of three muscles of 22 people. Cartilage: patella, 18 people. Prostate: benign tissue of 145
#: patients, 27.83 and 21.66 1/s, and their cancers, 25.95 1/s. Liver lesion: 79 hepatocellular
#: carcinomas, 23.32 1/s.
T2_STAR = {
    "myocardium": {1.5: (42.7, _STOREY), 3.0: (33.3, _STOREY)},
    "liver": {1.5: (25.5, _STOREY), 3.0: (14.5, _STOREY)},
    "renal_cortex": {1.5: (76.7, _KIDNEY), 3.0: (52.0, _KIDNEY)},
    "renal_medulla": {1.5: (60.7, _KIDNEY), 3.0: (35.4, _KIDNEY)},
    "lung": {1.5: (2.11, _LUNG), 3.0: (0.74, _LUNG)},
    "spleen": {1.5: (63.5, "10.1016/j.mri.2008.08.004")},
    "muscle": {3.0: (24.4, "10.1371/journal.pone.0049337")},
    "cartilage": {3.0: (26.7, "10.1038/s41598-020-72299-7")},
    "prostate_peripheral": {3.0: (35.9, _PROSTATE)},
    "prostate_transition": {3.0: (46.2, _PROSTATE)},
    "prostate_cancer": {3.0: (38.5, _PROSTATE)},
    "liver_lesion": {1.5: (42.9, "10.1371/journal.pone.0091751")},
}
_BRAIN = ("cortical_grey", "deep_grey", "white_matter")
#: Of no matter to an echo: they hold no water, or it is gone in a millisecond.
_DARK = ("background", "gas", "bone")


@dataclass(frozen=True)
class Lesion:
    """R2' of a lesion: ``share`` of that of the tissue it ``grew_in``; an ASSUMPTION without ``doi``."""

    grew_in: str
    share: float = 1.0
    doi: str | None = None


_MS = Lesion("white_matter", 0.85, "10.1136/jnnp-2012-302541")
#: Lesions without a measured T2* of their own. Multiple sclerosis: R2' of 8.5 and 7.7 1/s in lesions
#: that are isointense and dark at T1, 9.5 1/s in the white matter around. The infarct keeps the R2' of
#: the myocardium: without bleeding its T2* did not differ from it (PMC3559768). Blood, calcium and iron are
#: rows of ``blood_products.MAGNETIC``, whose R2' follows from their susceptibility.
LESIONS = {
    "ms_lesion": _MS,
    "ms_enhancing": _MS,
    "stroke": Lesion("white_matter"),
    "tumour_rim": Lesion("white_matter"),
    "tumour_core": Lesion("white_matter"),
    "oedema": Lesion("white_matter"),
    "infarct": Lesion("myocardium"),
    "infarct_oedema": Lesion("myocardium"),
    "liver_lesion": Lesion("liver"),
    "fatty_liver": Lesion("liver"),
    **dict.fromkeys(("cirrhotic_liver", "liver_metastasis", "haemangioma"), Lesion("liver")),
    "renal_cancer": Lesion("renal_cortex"),
    "prostate_hyperplasia": Lesion("prostate_transition"),
    "cartilage_damage": Lesion("cartilage"),
    "breast_cancer": Lesion("fibroglandular"),
    "disc_degenerated": Lesion("nucleus_pulposus"),
    "disc_herniation": Lesion("nucleus_pulposus"),
    "cuff_tear": Lesion("fluid"),
    "white_matter_disease": Lesion("white_matter"),
    # Air spaces that are full or gone dephase less than those of the lung around.
    "lung_nodule": Lesion("muscle"),
    "lung_consolidation": Lesion("muscle"),
    "lung_emphysema": Lesion("lung", 1.3),
    "lung_fibrosis": Lesion("lung", 0.7),
    "pleural_effusion": Lesion("fluid"),
    "pericardial_effusion": Lesion("fluid"),
    **{name: Lesion(host) for name, host in column("grew_in").items()},
}


def t2_star(tissue: str, field_t: float) -> Value | None:
    """The measured T2* (ms) of ``tissue``, None where there is none: outside the brain only at the
    fields it was measured at and, along the line of the rates, between them."""
    field = float(field_t)
    if tissue in _BRAIN:
        inside = FIELDS_T[0] <= field <= FIELDS_T[1]
        return value(f"t2_star_{tissue}", field) if inside else None
    rows = sorted(T2_STAR.get(tissue, {}).items())
    for f, (ms, doi) in rows:
        if abs(field - f) <= 0.05 * f:
            return Value(ms, "measured", (doi,))
    if len(rows) < 2 or not rows[0][0] < field < rows[-1][0]:
        return None
    (low, (a, doi)), (high, (b, _)) = rows
    share = (field - low) / (high - low)
    return Value(1.0 / ((1 - share) / a + share / b), "interpolated", (doi,))


def with_r2_prime(maps: Any, source: str | None = "published") -> Any:
    """``maps`` (``TissueMaps``, a ``Slab`` or a sequence of slices of one patient) with the R2' of
    each tissue, from the T2 it has in all of them. ``"published"`` takes the measured T2*, the rules of
    :data:`LESIONS` and, where neither holds, the ASSUMPTION of :data:`R2_PRIME_3T`;
    ``"measured"`` refuses maps that need an assumption; None takes R2' off. ``record["r2_prime"]`` lists the
    rate of every tissue and what it rests on. A change of T2 afterwards (contrast agent) leaves R2'."""
    if source is not None and source not in SOURCES:
        raise ValueError(f"with_r2_prime: source is one of {SOURCES} or None, got {source!r}")
    alone = isinstance(maps, TissueMaps)
    stack = [maps] if alone else list(maps)
    cells = [m for one in stack for m in (one.layers if isinstance(one, Slab) else (one,))]
    rates = note = None
    if source is not None:
        rates, note = tissue_rates(cells, source)

    def tagged(m: Any) -> Any:
        record = {k: v for k, v in m.record.items() if k != "r2_prime"}
        if note is not None:
            record["r2_prime"] = {"source": source, "tissues": note}
        more = {"layers": tuple(map(tagged, m.layers))} if isinstance(m, Slab) else {}
        return replace(m, r2_prime=rates, record=record, **more)

    out = [tagged(m) for m in stack]
    return out[0] if alone else out


def tissue_rates(maps: list[Any], source: str) -> tuple[dict[str, float], dict[str, dict]]:
    """``({tissue: 1/s}, {tissue: what it rests on})`` of the tissues in ``maps``, of one field."""
    import torch

    first = maps[0]
    if len({str(m.record.get("susceptibility_ppm")) for m in maps}) > 1:
        raise ValueError("with_r2_prime: the slices differ in record['susceptibility_ppm']")
    if len({(float(m.field_t), m.label_names) for m in maps}) > 1:
        raise ValueError("with_r2_prime: the slices differ in field_t or label_names")
    field = float(first.field_t)
    names, scale = first.label_names, field / 3.0
    labels = torch.cat([m.labels.flatten() for m in maps])
    t2_ms = torch.cat([m.t2_ms.flatten() for m in maps])
    found = [names[i] for i in torch.unique(labels).tolist()]
    rates: dict[str, float] = {}
    note: dict[str, dict] = {}

    def measured(name: str) -> tuple[float, dict] | None:
        star = t2_star(name, field)
        held = t2_ms[labels == names.index(name)] if name in found else t2_ms[:0]
        if star is None or not len(held):
            return None
        rate = 1e3 / star.value - 1e3 / float(torch.median(held))
        return max(rate, 0.0), {**asdict(star), "clipped": rate < 0}

    def assumed(name: str) -> float:
        return R2_PRIME_3T.get(name, OTHER_3T) * scale

    for name in found:
        rule = LESIONS.get(name)
        if name in _DARK:
            rates[name], note[name] = assumed(name), {"status": "unseen"}
        elif name in MAGNETIC:
            # The slope was measured in deep grey matter; for blood and calcium it is assumed.
            own_slope = MAGNETIC[name].t1 is None and "susceptibility_ppm" not in first.record
            rates[name] = r2_prime_per_s(name, first.record, field)
            note[name] = {"per_ppm_3t": R2_PER_PPM, "doi": "10.1002/mrm.70034",
                          "status": "derived" if own_slope else "assumption"}  # fmt: skip
        elif (own := measured(name)) is not None:
            rates[name], note[name] = own
        elif rule is not None:
            host = measured(rule.grew_in)
            status = "assumption" if rule.doi is None or host is None else "rule"
            rates[name] = rule.share * (assumed(rule.grew_in) if host is None else host[0])
            note[name] = {**asdict(rule), "status": status}
        else:
            rates[name], note[name] = assumed(name), {"status": "assumption"}
        note[name]["r2_prime_per_s"] = rates[name]
    guessed = sorted(n for n, v in note.items() if v["status"] == "assumption")
    if source == "measured" and guessed:
        raise ValueError(
            f"with_r2_prime: no T2* was measured at {field} T for {', '.join(guessed)}; "
            "source='published' takes marked assumptions for them"
        )
    return rates, note
