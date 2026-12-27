"""Exchanging pools that differ between patients and within a tissue: the spread that comes out, what it
depends on, the same on every device, and what is refused."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.pool_spread import QUANTITIES, patient_factors
from spectramr_io.saturation_scan import Readout, SaturationTrain, acquire_mt, check_saturation
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import pool_table, tissue_pools

N = 32
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def patient(seed=5, disease="healthy", device="cpu", matrix=N, fov=220.0, **kw):
    spec = pt.PatientSpec("brain", disease, seed)
    return pt.render_patient(spec, matrix=matrix, fov_mm=fov, field_t=3.0, device=device, **kw)


def pure(maps, name):
    """Cells of ``name`` whose neighbours are all of it."""
    here = (maps.labels == maps.label_names.index(name)).float()[None, None]
    return -torch.nn.functional.max_pool2d(-here, 3, 1, 1)[0, 0] == 1


def test_no_spread_and_a_spread_of_zero_are_the_table():
    maps = patient()
    plain = tissue_pools(maps)
    zero = tissue_pools(maps, pool_cv=0.0, pool_spatial_cv=0.0)
    assert torch.equal(plain.values, zero.values) and "spread" not in plain.record
    at = {(r["name"], r["quantity"]): r["value"] for r in pool_table()}
    white = plain.values[0][pure(maps, "white_matter")]
    assert bool((white == torch.tensor(at["white_matter", "bound_ratio"])).all())


def test_the_spread_between_patients_is_the_one_asked_for():
    names, wanted = ("white_matter", "ms_lesion"), ("bound_ratio", "bound_rate", "amide_ratio")
    drawn = torch.tensor([patient_factors(0.12, names, wanted, seed) for seed in range(3000)])
    assert (drawn.mean(0) - 1).abs().max() < 0.008
    assert (drawn.std(0) / 0.12 - 1).abs().max() < 0.05
    # Tissues and quantities are drawn apart, and nothing passes two deviations of the normal.
    alike = torch.corrcoef(drawn.flatten(1).T) - torch.eye(6)
    assert alike.abs().max() < 0.08
    assert (drawn - 1).abs().max() < 0.12 * 2.1


def test_the_spread_within_a_tissue_is_the_one_asked_for():
    maps = patient(matrix=16)
    here = maps.labels == maps.label_names.index("white_matter")
    base = tissue_pools(maps, solutes=[]).values[0][here]
    kw = {"solutes": [], "pool_spatial_cv": {"white_matter": {"bound_ratio": 0.1}}}
    share = torch.stack(
        [tissue_pools(maps, seed=s, **kw).values[0][here] / base for s in range(400)]
    )
    assert abs(float(share.std(0).mean()) / 0.1 - 1) < 0.05
    assert abs(float(share.mean()) - 1) < 0.01


def test_the_field_is_smooth_over_its_length():
    maps = patient(matrix=110)
    kw = {"solutes": [], "pool_spatial_cv": 0.1, "pool_length_mm": 10.0}
    here = maps.labels == maps.label_names.index("white_matter")
    whole = replace(
        maps, labels=torch.full_like(maps.labels, maps.label_names.index("white_matter"))
    )
    assert int(here.sum()) > 0
    near = far = every = 0.0
    for seed in range(60):
        z = tissue_pools(whole, seed=seed, **kw).values[0] / 0.139 - 1
        every += float(z.square().mean())
        # Cells are 1 mm wide.
        near += float((z[:, 20:] * z[:, :-20]).mean())
        far += float((z[:, 60:] * z[:, :-60]).mean())
    assert near / every == pytest.approx(math.exp(-1), abs=0.06)
    assert abs(far / every) < 0.06


def test_patients_differ_inside_pure_white_matter():
    a, b = patient(5), patient(6)
    kw = {"pool_cv": 0.1, "pool_spatial_cv": 0.05}
    share = [tissue_pools(m, **kw).bound_fraction[pure(m, "white_matter")] for m in (a, b)]
    assert abs(float(share[0].mean() - share[1].mean())) > 0.002
    assert all(float(s.std() / s.mean()) > 0.01 for s in share)
    still = [tissue_pools(m).bound_fraction[pure(m, "white_matter")] for m in (a, b)]
    assert float(still[0].max()) == float(still[1].min())


def test_a_patient_has_one_set_of_pools():
    maps = patient(7, "tumour", matrix=64)
    kw = {"pool_cv": 0.1, "pool_spatial_cv": 0.05}
    pools = tissue_pools(maps, **kw)
    assert torch.equal(pools.values, tissue_pools(maps, **kw).values)
    assert torch.equal(pools.values, tissue_pools(maps, seed=7, **kw).values)
    assert not torch.equal(pools.values, tissue_pools(maps, seed=8, **kw).values)
    # Neither the solutes asked for nor the grid or the field of view change it.
    bound = tissue_pools(maps, solutes=["noe"], **kw)
    assert torch.equal(bound.values[:4], pools.values[:4])
    assert torch.equal(bound.ratio("noe"), pools.ratio("noe"))
    here = pure(maps, "white_matter")
    wide = patient(7, "tumour", matrix=80, fov=275.0)
    shift = slice(16, 144)
    other = tissue_pools(wide, **kw).values[:, shift, shift]
    both = here & pure(wide, "white_matter")[shift, shift]
    # The corner of the larger grid lies 16 cells further out.
    assert int(both.sum()) > 500
    assert float((other - pools.values)[:, both].abs().max()) < 2e-5 * float(pools.values.max())


def test_neighbouring_slices_hold_the_same_field():
    kw = {"solutes": [], "pool_spatial_cv": 0.1}
    alike = []
    for step in (1, 2):
        pairs = [(patient(s, slice_index=0), patient(s, slice_index=step)) for s in range(12)]
        both = []
        for low, high in pairs:
            here = pure(low, "white_matter") & pure(high, "white_matter")
            both.append(torch.stack([tissue_pools(m, **kw).values[0][here] for m in (low, high)]))
        alike.append(float(torch.corrcoef(torch.cat(both, 1))[0, 1]))
    # exp(-d^2 / (4 L^2)) at 5 and 10 mm with L = 15 mm: 0.97 and 0.89.
    assert 0.94 < alike[0] < 0.995 and 0.8 < alike[1] < alike[0]


def test_lesions_vary_and_the_record_says_what_was_drawn():
    seen = []
    for seed in (1, 2):
        maps = patient(seed, "tumour", matrix=64)
        pools = tissue_pools(maps, pool_cv="table", pool_spatial_cv="table")
        spread = pools.record["spread"]
        assert spread["seed"] == seed and spread["pool_cv"] == "table"
        assert spread["pool_length_mm"] == 15.0 and spread["relation_to_t1"] == "independent"
        rim = maps.labels == maps.label_names.index("tumour_rim")
        value = spread["patient_values"]["tumour_rim"]["bound_ratio"]
        assert abs(float(pools.values[0][rim].mean()) / value - 1) < 0.3
        assert float(pools.values[0][rim].std()) > 0
        seen.append(value)
    assert seen[0] != seen[1]
    only = tissue_pools(maps, pool_cv=0.1)
    white = only.record["spread"]["patient_values"]["white_matter"]["bound_ratio"]
    assert bool((only.values[0][pure(maps, "white_matter")] == torch.tensor(white)).all())


def test_values_stay_physical_and_t2_and_positions_do_not_vary():
    maps = patient(3, "multiple_sclerosis", matrix=112)
    plain = tissue_pools(maps)
    for seed in range(20):
        pools = tissue_pools(maps, pool_cv=0.3, pool_spatial_cv=0.3, seed=seed)
        share = pools.values[:, maps.pd > 0] / plain.values[:, maps.pd > 0].clamp(min=1e-9)
        varying = [0, 1, *range(4, len(pools.values))]
        full = plain.values[:, maps.pd > 0] > 0
        low, high = (f(share[varying][full[varying]]) for f in (torch.min, torch.max))
        assert float(low) > 0.1 and float(high) < 2.7
        assert torch.equal(pools.values[2:4], plain.values[2:4])


@pytest.mark.parametrize("device", DEVICES)
def test_a_scan_shows_the_spread_and_devices_agree(device):
    kw = {"pool_cv": 0.1, "pool_spatial_cv": 0.05}
    host, there = patient(5), patient(5, device=device)
    pools = tissue_pools(there, **kw)
    assert pools.values.device.type == device
    want = tissue_pools(replace(there, **{n: getattr(there, n).cpu() for n in (
        "t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")}), **kw).values  # fmt: skip
    assert float((pools.values.cpu() - want).abs().max()) <= 2e-6 * float(want.max())
    row = (pools.values.cpu() / want.clamp(min=1e-12) - 1)[want > 0]
    assert float(row.abs().max()) < 2e-6
    scan = acquire_mt(
        there, pools, ScannerCondition(3.0, 2, coil_seed=1), offset_hz=2000.0, noise_seed=None,
        train=SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian"),
        readout=Readout("gradient_echo", (N, N), 40.0, 8.0, 8.0, sequence={"dummies": 60}),
    )  # fmt: skip
    assert scan.record["pools"]["spread"]["seed"] == 5
    assert float(scan.bound_fraction.max()) != float(tissue_pools(host).bound_fraction.max())


def test_the_table_says_where_each_spread_is_from():
    rows = {(r["name"], r["quantity"]): r for r in pool_table()}
    white = rows["white_matter", "bound_ratio_cv"]
    assert white["status"] == "derived" and white["value"] == pytest.approx(0.0314, abs=1e-4)
    assert rows["cortical_grey", "bound_ratio_cv"]["value"] == pytest.approx(0.0186, abs=1e-4)
    spreads = [r for (_, q), r in rows.items() if q.endswith("_cv")]
    assert {r["status"] for r in spreads} == {"derived", "assumption"}
    assert all("doi:" in r["reference"] for r in spreads if r["status"] == "derived")
    assert {q for _, q in rows if q.endswith("_spatial_cv")} == {
        f"{q}_spatial_cv" for q in QUANTITIES
    }
    assert rows["all", "spatial_length"]["status"] == "assumption"


@pytest.mark.parametrize("kw, says", [
    ({"pool_cv": -0.1}, "at least 0"), ({"pool_cv": float("nan")}, "at least 0"),
    ({"pool_cv": 0.45}, "too near zero"), ({"pool_cv": 0.35, "pool_spatial_cv": 0.35}, "too near"),
    ({"pool_cv": "published"}, "known: .'table'"), ({"pool_cv": True}, "is a number"),
    ({"pool_cv": {"moon": {}}}, "unknown labels"),
    ({"pool_spatial_cv": {"white_matter": {"bound_ppm": 0.1}}}, "do not vary or are unknown"),
    ({"pool_length_mm": 10.0}, "which is not given"),
    ({"pool_spatial_cv": 0.1, "pool_length_mm": 2.0}, "pool_length_mm must be in"),
])  # fmt: skip
def test_a_spread_that_cannot_be_drawn_is_refused(kw, says):
    config = {
        "train": SaturationTrain(b1_ut=5.0, pulse_ms=10.0), "offset_hz": 2000.0, "field_t": 3.0,
        "readout": Readout("gradient_echo", (N, N), 40.0, 8.0, 8.0), "fov_mm": (220.0, 220.0),
        "scanner": ScannerCondition(3.0, 2, coil_seed=1), "slice_mm": 5.0,
    }  # fmt: skip
    check_saturation(**config, pool_cv="table", pool_spatial_cv=0.05, pool_length_mm=20.0)
    for run in (lambda: tissue_pools(patient(), **kw), lambda: check_saturation(**config, **kw)):
        with pytest.raises((ValueError, TypeError), match=says):
            run()


def test_maps_without_a_seed_and_too_wide_a_view_are_refused():
    maps = patient()
    nameless = replace(maps, record={})
    assert tissue_pools(nameless).values.shape == tissue_pools(maps).values.shape
    with pytest.raises(ValueError, match="hold no patient seed"):
        tissue_pools(nameless, pool_cv=0.1)
    with pytest.raises(ValueError, match="seed must be an int"):
        tissue_pools(maps, pool_cv=0.1, seed=-1)
    with pytest.raises(ValueError, match="less than the field of view"):
        tissue_pools(patient(fov=420.0), pool_spatial_cv=0.1)
