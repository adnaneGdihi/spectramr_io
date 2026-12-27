"""The exchanging pools of tissues outside the brain: values and where they are from, what rests on an
assumption, cells of a lesion that are not its tissue, scans against a reference and against papers."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import _native, dispatch, gpu
from spectramr_io import patient_twin as pt
from spectramr_io.pool_spread import QUANTITIES
from spectramr_io.saturation_check import check_saturation
from spectramr_io.saturation_entries import PREPARE
from spectramr_io.saturation_scan import (
    Readout,
    SaturationTrain,
    acquire_cest,
    acquire_mt,
    prepared,
)
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import SOLUTES, pool_table, tissue_pools
from test_saturation_prepare import reference

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
#: Anatomy, disease, matrix, field of view in mm.
PATIENTS = [
    ("knee", "healthy", 64, 160.0), ("knee", "cartilage_damage", 240, 160.0),
    ("heart", "healthy", 64, 300.0), ("heart", "infarct", 96, 300.0),
    ("abdomen", "healthy", 64, 360.0), ("abdomen", "liver_lesion", 64, 360.0),
    ("prostate", "healthy", 64, 300.0), ("prostate", "cancer", 96, 300.0),
]  # fmt: skip
VALUES = {(r["name"], r["quantity"]): r for r in pool_table()}
NEW = ("cartilage", "cartilage_damage", "meniscus", "muscle", "liver", "fatty_liver", "liver_lesion",
       "spleen", "renal_cortex", "renal_medulla", "myocardium", "infarct", "infarct_oedema", "blood", "lung",
       "bowel", "prostate_peripheral", "prostate_transition", "prostate_cancer")  # fmt: skip


def patient(anatomy, disease, matrix, fov, device="cpu", field_t=3.0):
    spec = pt.PatientSpec(anatomy, disease, 5, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=matrix, fov_mm=fov, field_t=field_t, device=device)


def of(maps, name):
    here = (maps.labels == maps.label_names.index(name)) & (maps.pd > 0)
    assert bool(here.any()), name
    return here


@pytest.mark.parametrize("anatomy, disease, matrix, fov", PATIENTS)
def test_every_anatomy_has_pools(anatomy, disease, matrix, fov):
    maps = patient(anatomy, disease, matrix, fov)
    pools = tissue_pools(maps, solutes=tuple(SOLUTES), pool_cv="table", pool_spatial_cv="table")
    assert bool(torch.isfinite(pools.values).all()) and float(pools.values[0].min()) >= 0
    # Fat does not exchange with the water of the cell: it has none.
    assert float(tissue_pools(maps).values[0][maps.ppm < -1].abs().max()) == 0.0
    still = tissue_pools(maps)
    for name in set(maps.label_names) & set(NEW) - {"cartilage_damage"}:
        here = (maps.labels == maps.label_names.index(name)) & (maps.pd > 0)
        want = torch.tensor(VALUES[name, "bound_ratio"]["value"], dtype=torch.float32)
        assert bool((still.values[0][here] == want).all())
    assert set(still.record["assumptions"]) <= set(maps.label_names)


def test_no_organ_has_a_brain_value_that_is_not_marked():
    grey = {q: r["value"] for (n, q), r in VALUES.items() if n == "cortical_grey"}
    white = {q: r["value"] for (n, q), r in VALUES.items() if n == "white_matter"}
    for name in NEW:
        for q in ("bound_ratio", "bound_rate", "bound_t2_us", "bound_ppm", *QUANTITIES):
            row = VALUES[name, q]
            if row["value"] in (grey[q], white[q]):
                assert row["status"] == "assumption", (name, q)
            if row["status"] != "assumption":
                assert "doi:" in row["reference"], (name, q)
        assert (name, "bound_ratio_cv") in VALUES and (name, "bound_ratio_spatial_cv") in VALUES


def test_published_fractions_and_changes():
    fraction = lambda n: (r := VALUES[n, "bound_ratio"]["value"]) / (1 + r)  # noqa: E731
    for name, percent in [("cartilage", 12.46), ("cartilage_damage", 12.80), ("muscle", 8.0),
                          ("liver", 5.7), ("renal_cortex", 6.4), ("renal_medulla", 4.7)]:  # fmt: skip
        assert 100 * fraction(name) == pytest.approx(percent), name
    # The papers' rate is from water to the pool in cartilage.
    for name, forth in (("cartilage", 7.22), ("cartilage_damage", 6.13)):
        rate = VALUES[name, "bound_rate"]["value"] * VALUES[name, "bound_ratio"]["value"]
        assert rate == pytest.approx(forth)
    scar = VALUES["infarct", "bound_ratio"]["value"] / VALUES["myocardium", "bound_ratio"]["value"]
    assert scar == pytest.approx(3.12 / 4.68)


def test_assumptions_are_named_and_can_be_refused():
    maps = patient(*PATIENTS[4])
    pools = tissue_pools(maps, measured=("bound_ratio",), values={"bowel": {"bound_ratio": 0.05}})
    assert pools.record["measured"] == ["bound_ratio"]
    assert "bound_ratio" not in pools.record["assumptions"]["bowel"]
    assert "bound_rate" in pools.record["assumptions"]["spleen"]
    assert "bound_rate" not in pools.record["assumptions"]["liver"]
    with pytest.raises(ValueError, match="not measured but assumed: .*'bowel': .'bound_ratio'"):
        tissue_pools(maps, measured=("bound_ratio",))
    with pytest.raises(ValueError, match="measured holds quantities"):
        tissue_pools(maps, measured=("size",))
    with pytest.raises(ValueError, match="measured holds quantities"):
        tissue_pools(maps, measured="bound_ratio")
    config = {
        "train": SaturationTrain(b1_ut=5.0, pulse_ms=10.0), "offset_hz": 2000.0, "field_t": 3.0,
        "readout": Readout("gradient_echo", (32, 32), 40.0, 8.0, 8.0), "fov_mm": (360.0, 360.0),
        "scanner": ScannerCondition(3.0, 2, coil_seed=1), "slice_mm": 5.0,
        "patient": pt.PatientSpec("abdomen", "liver_lesion", 0),
    }  # fmt: skip
    check_saturation(**config)
    with pytest.raises(ValueError, match="'liver_lesion': .'bound_ratio'"):
        check_saturation(**config, measured=("bound_ratio",))


@pytest.mark.parametrize("device", DEVICES)
def test_fluid_in_a_defect_and_fat_in_the_liver_have_no_pools(device):
    maps = patient(*PATIENTS[1], device=device)
    here = of(maps, "cartilage_damage")
    lost = here & (maps.t2_ms > 200)
    worn = here & ~lost
    assert bool(lost.any()) and bool(worn.any())
    bound = tissue_pools(maps).values[0]
    assert float(bound[lost].max()) == 0.0 and float(bound[worn].min()) > 0.1
    liver = patient("abdomen", "fatty_liver", 48, 360.0, device=device)
    water, fat = sorted(liver.layers, key=lambda m: float(m.ppm[of(m, "fatty_liver")].max()))[::-1]
    held = [float(tissue_pools(m).values[0][of(m, "fatty_liver")].max()) for m in (water, fat)]
    assert held[0] == pytest.approx(0.0604, abs=1e-4) and held[1] == 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("anatomy, disease, matrix, fov", [PATIENTS[i] for i in (1, 3, 5, 7)])
def test_organs_agree_with_the_reference(device, anatomy, disease, matrix, fov):
    maps = patient(anatomy, disease, matrix, fov, device)
    solutes = ("amide", "guanidinium", "hydroxyl", "noe")
    pools = tissue_pools(maps, solutes=solutes)
    names = [
        n
        for n in maps.label_names
        if bool(((maps.labels == maps.label_names.index(n)) & (maps.pd > 0)).any())
    ]
    at = torch.stack([of(maps, n).flatten().nonzero()[0, 0] for n in names])
    flat = [t.flatten()[at] for t in (maps.t1_ms, maps.t2_ms, maps.pd, maps.ppm)]
    zero = torch.zeros_like(flat[0])
    cells = [*flat, zero, zero + 1.0, pools.by_line().flatten(1)[:, at]]
    given = {
        "field_t": 3.0, "bound_t1_s": 1.0, "lineshape": "super_lorentzian",
        "solutes": [[p, s.t1_ms * 1e-3, s.t2_ms * 1e-3] for s in pools.solutes.values() for p in s.positions],
        "pulse": [0.4, 1.3, 1.3, 0.4], "step_s": 0.005, "pulses": 4, "gap_s": 0.01, "delay_s": 0.0,
        "tr_s": 0.5, "flip_deg": 20.0, "steady": True, "images": [[1.0, 2.0], [-3.5, 1.0], [15.0, 6.0]],
    }  # fmt: skip
    got = dispatch.op(PREPARE, *cells, spec=_native.SaturationSpec(**given)).cpu()
    host = [c.cpu() for c in cells]
    for i, name in enumerate(names):
        want = torch.tensor(reference(host, i, given), dtype=torch.float32)
        assert float((got[:, i] - want).abs().max()) < 1e-6, (name, got[:, i], want)


@pytest.mark.parametrize("name, percent", [
    ("prostate_peripheral", 20.0), ("prostate_transition", 26.9), ("prostate_cancer", 25.0),
])  # fmt: skip
def test_the_transfer_ratio_of_the_prostate_is_the_measured_one(name, percent):
    # Barrett 2018 at 3 T: 400 degrees in 10 ms at 2.5 kHz, TR 24 ms, 5 degrees; medians, quartiles 3 off.
    maps = patient(*PATIENTS[7])
    train = SaturationTrain(b1_ut=2.76, pulse_ms=10.0, shape="gaussian")
    w = prepared(maps, tissue_pools(maps, solutes=()), ScannerCondition(3.0, 2, coil_seed=1), train,
                 [(2500 / (42.577 * 3), a) for a in (0.0, 2.76)], tr_ms=24.0, flip_deg=5.0, steady=True)  # fmt: skip
    unsaturated, saturated = w[:, of(maps, name)].double().mean(1)
    assert float(100 * (1 - saturated / unsaturated)) == pytest.approx(percent, abs=1.0)


def test_the_glycosaminoglycan_effect_at_7_t_is_in_the_measured_range():
    # Brinkhof 2018: 20 pulses of 25 ms, duty cycle 70 %, 2 uT at the peak; 2.6 to 12.4 % in healthy cartilage.
    # The twin has no knee of 7 T; T1 and T2 of cartilage are near those of 3 T (doi:10.1002/nbm.70321).
    maps = replace(patient("knee", "healthy", 64, 160.0), field_t=7.0)
    train = SaturationTrain(b1_ut=1.3, pulse_ms=25.0, pulses=20, gap_ms=10.7, shape="gaussian")
    signal = []
    for values in ({}, {"cartilage": {"hydroxyl_ratio": 0.0}}):
        pools = tissue_pools(maps, solutes=("hydroxyl",), values=values)
        w = prepared(maps, pools, ScannerCondition(7.0, 2, coil_seed=1), train,
                     [(-300.0, 1.3), (0.9, 1.3)], tr_ms=3500.0, flip_deg=90.0, steady=True)  # fmt: skip
        far, near = w[:, of(maps, "cartilage")].double().mean(1)
        signal.append(float(near / far))
    assert 2.6 < 100 * (signal[1] - signal[0]) < 12.4


@pytest.mark.parametrize("device", DEVICES)
def test_a_knee_is_scanned(device):
    maps = patient("knee", "healthy", 48, 160.0, device=device)
    scanner = ScannerCondition(3.0, 2, coil_seed=1)
    pools = tissue_pools(maps, solutes=("amide", "hydroxyl"))
    mt = acquire_mt(maps, pools, scanner, offset_hz=2000.0, noise_seed=1,
                    train=SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian"),
                    readout=Readout("gradient_echo", (48, 48), 40.0, 8.0, 8.0, sequence={"dummies": 60}))  # fmt: skip
    pure = lambda name: of(maps, name).unflatten(0, (48, 2)).unflatten(2, (48, 2)).all((1, 3))  # noqa: E731
    ratio = 100 * (1 - mt.weight[1] / mt.weight[0])
    # Cartilage and muscle transfer; fat hardly.
    assert float(ratio[pure("cartilage")].mean()) > 25
    assert float(ratio[pure("muscle")].mean()) > 25
    assert float(ratio[pure("fat")].mean()) < 6
    cest = acquire_cest(maps, pools, scanner, offsets_ppm=[-300.0, 0.9, -0.9], noise_seed=1,
                        train=SaturationTrain(b1_ut=1.0, pulse_ms=50.0, pulses=10),
                        readout=Readout("echo_planar", (48, 48), 5000.0, 40.0, 90.0))  # fmt: skip
    at = cest.weight[:, pure("cartilage")].mean(1)
    assert float(at[2] - at[1]) > 0.01
    assert cest.record["pools"]["assumptions"]["cartilage"]


def test_too_many_lines_are_refused():
    maps = patient("knee", "healthy", 32, 160.0)
    pools = tissue_pools(
        maps, solutes=("amide", "guanidinium", "hydroxyl", "phosphocreatine", "noe")
    )
    scanner = ScannerCondition(3.0, 2, coil_seed=1)
    with pytest.raises(ValueError, match="8"):
        prepared(maps, pools, scanner, SaturationTrain(b1_ut=1.0, pulse_ms=50.0), [(1.0, 1.0)],
                 tr_ms=1000.0, flip_deg=90.0, steady=True)  # fmt: skip


def test_the_table_of_values_is_chosen_by_name_and_recorded():
    plain, liu = (
        {(r["name"], r["quantity"]): r["value"] for r in pool_table(t)}
        for t in ("standard", "noe_liu_2013")
    )
    moved = {k for k in plain if plain[k] != liu[k]}
    assert moved == {
        (n, "noe_ratio")
        for n in ("white_matter", "cerebellum_brainstem", "ms_lesion", "ms_enhancing", "stroke")
    }
    white = ("white_matter", "noe_ratio")
    assert liu[white] / plain[white] == pytest.approx(2.39 / 1.18)
    maps = patient("brain", "multiple_sclerosis", 112, 220.0)
    here = tissue_pools(maps, table="noe_liu_2013")
    assert (
        here.record["table"] == "noe_liu_2013" and tissue_pools(maps).record["table"] == "standard"
    )
    at = of(maps, "white_matter")
    assert torch.allclose(here.ratio("noe")[at], torch.tensor(liu[white], dtype=torch.float32))
    with pytest.raises(ValueError, match="unknown table 'liu'"):
        tissue_pools(maps, table="liu")
    with pytest.raises(ValueError, match="unknown table 'liu'"):
        pool_table("liu")


def test_deep_grey_has_the_bound_pool_that_was_fitted_there():
    deep, cortex = (
        {q: r for (n, q), r in VALUES.items() if n == m} for m in ("deep_grey", "cortical_grey")
    )
    ratio = deep["bound_ratio"]["value"]
    assert ratio / (1 + ratio) == pytest.approx((0.0600 + 0.0553 + 0.0579 + 0.0602) / 4, abs=1e-4)
    assert deep["bound_ratio"]["status"] == "source"
    moved = {q for q in cortex if deep[q]["value"] != cortex[q]["value"]}
    assert moved == {"bound_ratio", "bound_ratio_cv"}
