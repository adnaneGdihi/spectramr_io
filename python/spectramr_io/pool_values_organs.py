"""The exchanging pools of tissues outside the brain, as ``pool_values`` holds them. SIMULATED data.

Each value names its paper, field and model. In vivo is body temperature. Bound fractions of different
models are not interchangeable: all here are of two pools with a super-Lorentzian line unless said
otherwise. What was not measured is an ``assumption``, never a silent copy of a brain value.
"""

from __future__ import annotations

__all__ = ["organ_rows"]

Value = tuple[float, str, str]
Row = dict[str, Value]

_WATER_MM = 111e3
_CARTILAGE = (
    "Sritanyaratana et al. 2014, doi:10.1016/j.joca.2014.06.004: patellar cartilage of {}, in vivo, 3 T, two "
    "pools with a super-Lorentzian line; bound fraction {} %, rate from water {} 1/s"
)
_HEALTHY = _CARTILAGE.format("20 people", 12.46, 7.22)
_ARTHRITIS = _CARTILAGE.format("11 people with osteoarthritis", "12.80", 6.13)
_MENISCUS = (
    "Athertya et al. 2022, doi:10.3390/s22197459: fractions 12.7 and 10.2 % of the anterior and "
    "posterior lateral meniscus of 20 people, in vivo, 3 T, ultrashort echo time, two pools"
)
_MUSCLE = (
    "Sinclair et al. 2010, doi:10.1002/mrm.22562: calf of 10 people, in vivo, 3 T, two pools with a "
    "super-Lorentzian line; bound fraction 8 %"
)
_LIVER = (
    "Yarnykh et al. 2015, doi:10.1002/nbm.3437, Table 1: one healthy liver, in vivo, 3 T, two pools with a "
    "super-Lorentzian line; bound fraction 5.7 %"
)
_SPLEEN = "Yarnykh et al. 2015, doi:10.1002/nbm.3437: fractions 3.8 and 3.9 % in two patients, rate and T2 set to those of liver"
_KIDNEY = (
    "Jiang et al. 2022, doi:10.1097/RLI.0000000000000843: normal kidneys of 10 PIGS, in vivo, 3 T, two "
    "pools with a super-Lorentzian line; bound fraction {} %"
)
_HEART = "Lopez et al. 2021, doi:10.1002/mrm.28577: pool size ratio 4.30 % of 10 healthy people, in vivo; abstract only read"
_SCAR = "Lopez et al. 2021, doi:10.1002/mrm.28577: 3.12 % in fibrotic, 4.68 % in remote myocardium of patients; abstract only read"
_BLOOD = (
    "Shah et al. 2018, doi:10.1016/j.neuroimage.2017.10.053, Table 5: human blood ex vivo, 7 T, six pools "
    "with Lorentzian lines, bound T2 93 us, wide ranges"
)
_PROSTATE = (
    "the ratio that gives the transfer ratio of {} % measured in vivo at 3 T by Barrett et al. 2018, "
    "doi:10.1007/s00330-017-5169-1, with its pulse, the T1 and T2 of the twin, rate and bound T2 of liver"
)
_CREATINE = (
    "10 mM creatine with four protons and 39.6 mM phosphocreatine with {} of human calf: Ju et al. 2024, "
    "doi:10.1002/mrm.29907"
)
_HENRIET = (
    "Henriet et al. 2026, doi:10.1002/nbm.70352: human leg, in vivo, 3 T, after background correction; "
    "1161 1/s without, and 151 1/s in mice in doi:10.1002/mrm.29907"
)
_CARDIAC = (
    "28 umol/g creatine in all (doi:10.1016/s0140-6736(97)06402-7), 12 of it phosphocreatine as in dogs, taken "
    "as mM"
)
_DEPLETED = "creatine 10 umol/g in infarcted, 26 in other myocardium: Bottomley and Weiss 1998, doi:10.1016/s0140-6736(97)06402-7"
_GAG = (
    "0.27 % at 1000 1/s, with which Brinkhof et al. 2018, doi:10.1007/s00330-017-5277-y, simulate glycosaminoglycan "
    "at 7 T; Clark et al. 2016, doi:10.1002/mrm.25987, take 2 % at 1500 1/s"
)
_GAG_LOST = (
    "size assumed from the CEST effect of damaged cartilage at 7 T, 1.3 to 5.1 % against 2.6 to 12.4 % in "
    "healthy: Brinkhof et al. 2018, doi:10.1007/s00330-017-5277-y"
)
_GLYCOGEN = "three hydroxyls of {} mM glucosyl units, the content that Clark et al. 2016 cite; not measured by CEST"
_JIA = (
    "size assumed; the amide contrast of cancer is higher: Jia et al. 2011, doi:10.1002/jmri.22480"
)
_GUESS = "assumption"


def _ratio(fraction: float) -> float:
    return fraction / (1.0 - fraction)


def organ_rows(brain: Row, empty: Row) -> dict[str, Row]:
    """Label to values. ``brain`` is grey matter, whose solutes stand in, marked, where none were measured;
    ``empty`` the row of a tissue without pools."""
    plain = {
        name: (value, _GUESS, "not measured in this tissue; the number of grey matter")
        for name, (value, _, _) in brain.items()
        if not name.startswith(("bound_", "hydroxyl_", "phosphocreatine_"))
    }
    line = (-2.34, _GUESS, "as white matter")
    for name in ("hydroxyl", "phosphocreatine"):
        plain[f"{name}_ratio"] = (0.0, _GUESS, "not known, none taken")
        plain[f"{name}_rate"] = (brain[f"{name}_rate"][0], _GUESS, "unused: empty pool")

    def row(ratio: Value, rate: Value, t2_us: Value, **solutes: Value) -> Row:
        return {
            "bound_ratio": ratio, "bound_rate": rate, "bound_t2_us": t2_us, "bound_ppm": line,
            **plain, **solutes,
        }  # fmt: skip

    def like(source: Row, ref: str, **changed: Value) -> Row:
        return {n: (v, _GUESS, ref) for n, (v, _, _) in source.items()} | changed

    size = _ratio(0.1246)
    cartilage = row(
        (size, "derived", _HEALTHY), (7.22 / size, "derived", _HEALTHY), (6.49, "source", _HEALTHY),
        hydroxyl_ratio=(0.0027, _GUESS, _GAG), hydroxyl_rate=(1000.0, _GUESS, _GAG),
    )  # fmt: skip
    worn = _ratio(0.1280)
    damaged = like(
        cartilage, "as cartilage",
        bound_ratio=(worn, "derived", _ARTHRITIS), bound_rate=(6.13 / worn, "derived", _ARTHRITIS),
        bound_t2_us=(6.80, "source", _ARTHRITIS), hydroxyl_ratio=(0.0027 * 0.43, _GUESS, _GAG_LOST),
    )  # fmt: skip
    meniscus = like(
        cartilage, "as cartilage", bound_ratio=(_ratio(0.1145), "derived", _MENISCUS),
        hydroxyl_ratio=(0.0027 * 1.5 / 5.5, _GUESS,
                        "glycosaminoglycan 1 to 2 % against 5 to 6 % in cartilage: Lee et al. 2013, doi:10.1038/srep01707"),
    )  # fmt: skip
    muscle = row(
        (_ratio(0.08), "derived", _MUSCLE), (50.9, "source", _MUSCLE), (5.9, "source", _MUSCLE),
        guanidinium_ratio=((4 * 10 + 39.6) / _WATER_MM, "derived", _CREATINE.format("one at 2.0 ppm")),
        guanidinium_rate=(648.0, "source", _HENRIET),
        phosphocreatine_ratio=(2 * 39.6 / _WATER_MM, "derived", _CREATINE.format("two at 2.6 ppm")),
        hydroxyl_ratio=(3 * 100 / _WATER_MM, _GUESS, _GLYCOGEN.format(100)),
        hydroxyl_rate=(1500.0, _GUESS, "as glycosaminoglycan in Clark et al. 2016"),
    )  # fmt: skip
    liver = row(
        (_ratio(0.057), "derived", _LIVER), (55.0, "source", _LIVER), (8.3, "source", _LIVER),
        hydroxyl_ratio=(3 * 200 / _WATER_MM, _GUESS, _GLYCOGEN.format(200)),
        hydroxyl_rate=(1500.0, _GUESS, "as glycosaminoglycan in Clark et al. 2016"),
    )  # fmt: skip
    of_liver = [(55.0, _GUESS, "as liver"), (8.3, _GUESS, "as liver")]
    spleen = row((_ratio(0.0385), "derived", _SPLEEN), *of_liver)
    cortex, medulla = (
        row((_ratio(f / 100), "derived", _KIDNEY.format(f)), of_liver[0], (t2, "source", _KIDNEY.format(f)))
        for f, t2 in ((6.4, 10.7), (4.7, 10.5))
    )  # fmt: skip
    wall = [(50.9, _GUESS, "as skeletal muscle"), (5.9, _GUESS, "as skeletal muscle")]
    myocardium = row(
        (0.043, "source", _HEART), *wall,
        guanidinium_ratio=((4 * 16 + 12) / _WATER_MM, _GUESS, _CARDIAC),
        guanidinium_rate=(648.0, _GUESS, "as skeletal muscle"),
        phosphocreatine_ratio=(2 * 12 / _WATER_MM, _GUESS, _CARDIAC),
    )  # fmt: skip
    kept = {
        n: (myocardium[n][0] * 10 / 26, "derived", _DEPLETED)
        for n in ("guanidinium_ratio", "phosphocreatine_ratio")
    }
    scar = like(
        myocardium, "as myocardium", bound_ratio=(0.043 * 3.12 / 4.68, "derived", _SCAR), **kept
    )
    blood = row(
        (0.0105, "source", _BLOOD), (10.3, "source", _BLOOD), (93.0, "source", _BLOOD),
        amide_ratio=(0.0078, "source", _BLOOD), amide_rate=(33.1, "source", _BLOOD),
        guanidinium_ratio=(0.0039, "source", _BLOOD), guanidinium_rate=(338.7, "source", _BLOOD),
        noe_ratio=(0.0324, "derived", _BLOOD), noe_rate=(5.7, "derived", _BLOOD),
    )  # fmt: skip
    peripheral, transition, cancer = (
        row((q, "derived", _PROSTATE.format(mtr)), *of_liver)
        for mtr, q in (("20.0", 0.030), ("26.9", 0.057), ("25.0", 0.051))
    )
    cancer["amide_ratio"] = (1.3 * brain["amide_ratio"][0], _GUESS, _JIA)
    focal = "size assumed: a focal lesion holds more water than liver"
    return {
        "cartilage": cartilage,
        "cartilage_damage": damaged,
        "meniscus": meniscus,
        "muscle": muscle,
        "liver": liver,
        "fatty_liver": like(liver, "the water of the liver, as liver"),
        "liver_lesion": like(
            liver, "as liver", bound_ratio=(0.6 * liver["bound_ratio"][0], _GUESS, focal),
            hydroxyl_ratio=(0.0, _GUESS, "no glycogen taken"),
        ),
        "spleen": spleen,
        "renal_cortex": cortex,
        "renal_medulla": medulla,
        "myocardium": myocardium,
        "infarct": scar,
        "infarct_oedema": like(
            myocardium, "as myocardium",
            bound_ratio=(0.8 * 0.043, _GUESS, "size assumed: diluted by water"),
        ),
        "blood": blood,
        "lung": row((0.03, _GUESS, "not known"), *wall),
        "bowel": row((0.04, _GUESS, "not known; a wall of smooth muscle and its contents"), *wall),
        "prostate_peripheral": peripheral,
        "prostate_transition": transition,
        "prostate_cancer": cancer,
        **dict.fromkeys(("marrow", "fluid", "urine"), empty),
    }  # fmt: skip
