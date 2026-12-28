"""Deuterium spectra and labelled cells in fluorine images, each back to the amount that was put in."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import deuterium as de
from spectramr_io import fluorine as fl
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io import spectroscopy as sp
from spectramr_io.nuclei import DEUTERIUM, FLUORINE, WATER_PROTONS_MM
from spectramr_io.scanner_twin import ScannerCondition
from test_spectroscopy import BOX, DEVICES, box, uniform

HIGH = ScannerCondition(7.0, 1, coil_seed=None)
N = 64


def seven(tissue, device="cpu"):
    return replace(uniform(tissue, device), field_t=7.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tissue", ["cortical_grey", "tumour_rim"])
def test_the_label_comes_back(device, tissue):
    seq = de.DeuteriumPulse(linewidth_hz=5.0)
    clean = sp.single_voxel(seven(tissue, device), HIGH, seq, **BOX)
    got = de.fit_deuterium(clean, seq)
    for name, m in de.TISSUES[tissue].items():
        assert got[name] == pytest.approx(m.mm, rel=0.01), name
        assert clean.truth[name] == pytest.approx(m.mm, rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_noise_spreads_the_fit_about_the_truth(device):
    seq = de.DeuteriumPulse(linewidth_hz=5.0)
    maps, count = seven("cortical_grey", device), 40
    scans = [sp.single_voxel(maps, HIGH, seq, **box(noise_seed=s)) for s in range(count)]
    got = torch.tensor([list(de.fit_deuterium(s, seq).values()) for s in scans])
    want = torch.tensor([m.mm for m in de.TISSUES["cortical_grey"].values()])
    error = got.std(0) / math.sqrt(count)
    assert bool(((got.mean(0) - want).abs() < 4 * error).all())
    assert 3 < float(got[:, 0].std()) < 9
    again = sp.single_voxel(maps, HIGH, seq, **box(noise_seed=2))
    assert torch.equal(again.signal, scans[2].signal)


def test_water_in_closed_form_for_a_spin_of_one():
    seq = de.DeuteriumPulse(minutes=0.0, flip_deg=90.0, delay_ms=0.0)
    out = sp.single_voxel(seven("white_matter"), HIGH, seq, **BOX)
    want = 10.12 / WATER_PROTONS_MM * (1 - math.exp(-300 / 450)) * DEUTERIUM.ratio * 8 / 3
    assert out.signal[0, 0].real.item() == pytest.approx(want, rel=1e-4)
    assert out.truth["Glc"] == 0
    assert out.record["tissues"]["white_matter"]["HDO"]["doi"] == "10.1126/sciadv.aat7314"


def test_the_label_grows_to_the_table_in_an_hour():
    early, late = (de.DeuteriumPulse(minutes=m).held("white_matter", None) for m in (20.0, 60.0))
    assert late["Glx"].mm == pytest.approx(1.5)
    assert 0 < early["Glx"].mm / late["Glx"].mm < early["Glc"].mm / late["Glc"].mm < 1


def cells(device="cpu", averages=64, noise_seed: int | None = 1, hours=0.0):
    spec = pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=N, fov_mm=256.0, field_t=3.0, device=device)
    maps = replace(maps, slice_mm=10.0)
    limits: dict[str, Any] = dict(FLUORINE.limits())
    seq = sl.parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(256.0, 256.0), slice_mm=10.0, tr_ms=100.0, te_ms=5.0,
                             flip_deg=40.0, dwell_us=40.0, dummies=20, **limits)  # fmt: skip
    depots = [fl.CellDepot((30.0, 0.0), 12.0, 2e7, hours=hours)]
    tube = fl.ReferenceTube((110.0, 100.0), 10.0, 300.0)
    scanner = ScannerCondition(3.0, 4, coil_seed=1)
    return fl.acquire_fluorine(seq, maps, scanner, depots, tube, matrix=(N, N), noise_seed=noise_seed, averages=averages)  # fmt: skip


def discs(device):
    """Regions four voxels wider than the depot and three wider than the tube."""
    at = (torch.arange(N, device=device) - N // 2) * 4.0
    y, x = torch.meshgrid(at, at, indexing="ij")
    return torch.hypot(x - 30, y) < 28, torch.hypot(x - 110, y - 100) < 22


@pytest.mark.parametrize("device", DEVICES)
def test_the_number_of_cells_comes_back(device):
    clean, noisy = cells(device, noise_seed=None), cells(device)
    region, tube = discs(device)
    known: dict[str, Any] = {"tube_mm": float(clean.fluorine_mm[tube].mean()), "spins_per_cell": 5e12}  # fmt: skip
    got = fl.count_cells(clean, region, tube, **known)
    want = math.pi * 12**2 * 10 * 1e-3 * 2e7
    assert clean.cells[0] == pytest.approx(want, rel=0.05)
    assert got["cells"] == pytest.approx(clean.cells[0], rel=0.03)
    seen = fl.count_cells(noisy, region, tube, **known)
    assert abs(seen["cells"] - clean.cells[0]) < 4 * seen["error"]
    assert seen["error"] < 0.3 * clean.cells[0]
    assert torch.equal(cells(device).kspace, noisy.kspace)


def test_the_label_halves_in_a_day():
    region, tube = discs("cpu")
    old = cells(noise_seed=None, hours=24.0)
    known: dict[str, Any] = {"tube_mm": float(old.fluorine_mm[tube].mean()), "spins_per_cell": 5e12}
    for hours, share in ((24.0, 1.0), (0.0, 0.5)):
        got = fl.count_cells(old, region, tube, hours=hours, **known)
        assert got["cells"] == pytest.approx(share * old.cells[0], rel=0.03)


def test_refusals():
    seq = de.DeuteriumPulse()
    low = replace(HIGH, field_t=3.0)
    for make, match in (
        (lambda: sp.single_voxel(seven("muscle"), HIGH, seq, **BOX), "no metabolites are held for 'muscle'"),
        (lambda: sp.single_voxel(uniform(), low, seq, **BOX), "measured at 7.0 T"),
        (lambda: sp.single_voxel(seven("liver"), HIGH, seq, concentrations={"liver": {"ATP": 1.0}}, **BOX), "unknown metabolite"),
        (lambda: de.DeuteriumPulse(minutes=-1.0), "minutes"),
        (lambda: fl.CellDepot((0.0, 0.0), 5.0, 0.0), "a depot needs"),
        (lambda: fl.ReferenceTube((0.0, 0.0), 0.0, 1.0), "a tube needs"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
    maps = replace(uniform(), slice_mm=5.0)
    inside = fl.ReferenceTube((0.0, 0.0), 10.0, 300.0)
    with pytest.raises(ValueError, match="lies in the patient"):
        fl.acquire_fluorine(None, maps, low, [], inside, matrix=(32, 32), noise_seed=None)
