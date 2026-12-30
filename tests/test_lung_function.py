"""Lungs: gas exchange from one-point Dixon images of xenon, and ventilation from protons, against the truth put in."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import lung_ventilation as lv
from spectramr_io import lung_xenon as lx
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io.digitiser import Digitiser
from spectramr_io.image_grid import centred_image
from spectramr_io.interference import Interference, InterferenceLine
from spectramr_io.lung_breath import LungBreath
from spectramr_io.lung_regions import LungRegion
from spectramr_io.nuclei import XENON
from spectramr_io.scanner_twin import ScannerCondition, play
from test_spectroscopy import DEVICES

SCANNER = ScannerCondition(1.5, 4, coil_seed=1)
FOV = (400.0, 400.0)
ILL = (LungRegion((-90.0, 0.0), 35.0, ventilation=0.0), LungRegion((95.0, 30.0), 35.0, membrane=1.6, blood=0.5))  # fmt: skip


def chest(device="cpu", field_t=1.5):
    spec = pt.PatientSpec("heart", "healthy", 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=32, fov_mm=FOV, field_t=field_t, device=device)
    return replace(maps, slice_mm=150.0)


def pool(t):
    return torch.nn.functional.avg_pool2d(t[None, None], 2)[0, 0]


def test_the_echo_time_sets_the_red_cells_across_the_barrier():
    for field in (1.5, 3.0):
        te = lx.dixon_te_ms(field)
        turns = lx.BLOOD_PPM * XENON.gamma_mhz_t * field * te * 1e-3
        assert te >= 1.6
        assert abs(math.sin(2 * math.pi * turns)) > 0.99


@pytest.mark.parametrize("device", DEVICES)
def test_gas_exchange_comes_back(device):
    scan = lx.acquire_xenon(chest(device), SCANNER, noise_seed=None, regions=ILL)
    got = lx.gas_exchange(scan)
    gas = pool(scan.xenon_mm) / lx.XenonGas().concentration_mm()
    full = pool((scan.xenon_mm > 0).float()) > 0.99
    truth = {"barrier_to_gas": pool(scan.barrier) / gas, "blood_to_gas": pool(scan.blood) / gas}
    for name, want in truth.items():
        assert float((got[name] / want - 1)[full].median().abs()) < 0.03, name
    ill = full & (truth["barrier_to_gas"] > 1.5 * 0.0105)
    ratio = got["blood_to_barrier"]
    assert float(ratio[ill].median()) == pytest.approx(0.43 * 0.5 / 1.6, rel=0.2)
    assert float(ratio[full & ~ill].median()) == pytest.approx(0.43, rel=0.05)
    empty = pool((scan.xenon_mm == 0).float()) > 0.99
    assert float(got["ventilation"][full].median()) > 3 * float(got["ventilation"][empty].median())


@pytest.mark.parametrize("device", DEVICES)
def test_the_mean_of_a_noisy_scan(device):
    scan = lx.acquire_xenon(chest(device), SCANNER, noise_seed=4)
    got = lx.gas_exchange(scan)
    full = pool((scan.xenon_mm > 0).float()) > 0.99
    ratio = got["blood_to_gas"][full].mean() / got["barrier_to_gas"][full].mean()
    assert float(ratio) == pytest.approx(0.43, rel=0.15)
    again = lx.acquire_xenon(chest(device), SCANNER, noise_seed=4)
    assert torch.equal(again.dissolved, scan.dissolved) and torch.equal(again.gas, scan.gas)


def test_interference_and_converter_come_once():
    """The dissolved image holds the tone of one play, though it adds two pools."""
    tone = Interference(5, (InterferenceLine(300.0, 40.0),))
    loud, maps = replace(SCANNER, interference=tone), chest()
    clean = lx.acquire_xenon(maps, SCANNER, noise_seed=None)
    scan = lx.acquire_xenon(maps, loud, noise_seed=None)
    p = clean.protocol
    empty = XENON.pool(maps, maps.pd * 0, t1_ms=1e3, t2_ms=1.0, ppm=0.0)
    alone = play(
        p.sequence(maps, gas=False), empty, XENON.scanner(loud), matrix=p.matrix, noise_seed=None
    )
    want = lx.cartesian(alone.signal, alone.k, p.matrix, maps.fov_mm)
    assert torch.allclose(
        scan.dissolved - clean.dissolved, want, atol=1e-3 * float(want.abs().max())
    )
    coarse = lx.acquire_xenon(maps, replace(SCANNER, digitiser=Digitiser(bits=4)), noise_seed=None)
    assert not torch.equal(coarse.dissolved, clean.dissolved)


def test_the_gas_is_used_up_line_by_line():
    p = lx.XenonProtocol(gas_flip_deg=20.0)
    one = ScannerCondition(1.5, 1, coil_seed=None)
    a, b = (lx.acquire_xenon(chest(), one, noise_seed=None, protocol=replace(p, gas_flip_deg=f)).gas for f in (20.0, 0.1))  # fmt: skip
    line = (a.abs().sum(-1) / b.abs().sum(-1))[0]
    want = math.sin(math.radians(20)) / math.sin(math.radians(0.1)) * math.cos(math.radians(20)) ** torch.arange(32)  # fmt: skip
    torch.testing.assert_close(line, want.to(line), rtol=1e-3, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_ventilation_of_each_lung(device):
    spec = pt.PatientSpec("heart", "healthy", 1, tissue_cv=0.0, lungs=LungBreath())
    seq = sl.parsed_sequence("spin_echo", matrix=(64, 64), fov_mm=FOV, slice_mm=15.0, tr_ms=3000.0, te_ms=12.0, dwell_us=10.0)  # fmt: skip
    run: dict[str, Any] = {"matrix": (64, 64), "fov_mm": FOV, "noise_seed": 1, "device": device}
    regions = (LungRegion((90.0, 0.0), 75.0, ventilation=0.3),)
    out = lv.ventilation_series(spec, seq, SCANNER, regions=regions, **run)
    right, left = lv.fractional_ventilation(out)
    assert right == pytest.approx(500 / 3300, abs=0.02)
    assert left == pytest.approx(150 / 2950, abs=0.025)
    whole = out.lung > 0.99
    assert float(out.ventilation[whole].max()) == pytest.approx(500 / 3300, rel=1e-4)
    still = pt.PatientSpec("heart", "healthy", 1, tissue_cv=0.0)
    with pytest.raises(ValueError, match=r"lungs=LungBreath"):
        lv.ventilation_series(still, seq, SCANNER, **run)


def test_the_lungs_hold_the_dose():
    gas = lx.XenonGas(dose_ml=500.0, lung_ml=4000.0)
    moles = 101325.0 * 500e-6 / (8.314 * 310.15)
    assert gas.concentration_mm() * 4.0 == pytest.approx(1e3 * moles, rel=1e-6)


def test_refusals():
    brain = pt.render_patient(pt.PatientSpec("brain", "healthy", 1), matrix=32, fov_mm=224.0, field_t=1.5)  # fmt: skip
    for make, match in (
        (lambda: lx.acquire_xenon(brain, SCANNER, noise_seed=None), "no lung"),
        (lambda: lx.acquire_xenon(chest(field_t=3.0), replace(SCANNER, field_t=3.0), noise_seed=None), "read at 1.5 T"),
        (lambda: lx.XenonGas(polarisation=2.0), "too large"),
        (lambda: lx.XenonGas(dose_ml=0.0), "must be positive"),
        (lambda: LungRegion((0.0, 0.0), 10.0, blood=-1.0), "factors >= 0"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
    p = lx.XenonProtocol(te_ms=2.97)
    with pytest.raises(ValueError, match="nearly in line"):
        lx.gas_exchange(lx.acquire_xenon(chest(), SCANNER, noise_seed=None, protocol=p))


def test_the_blood_is_not_read_from_the_brightness_of_the_dissolved_image():
    """With less blood that image gets darker or brighter with the echo time; ``gas_exchange`` gives the blood that is left."""
    left, m = 0.46, chest()
    full = pool((lx.lung_mask(m, "test")).float()) > 0.99
    bright = []
    for te in (None, 1.7, 2.7):
        p = lx.XenonProtocol(te_ms=te)
        image, blood = [], []
        for regions in ((), (LungRegion((0.0, 0.0), 900.0, blood=left),)):
            scan = lx.acquire_xenon(m, SCANNER, noise_seed=None, regions=regions, protocol=p)
            image.append(centred_image(scan.dissolved).abs().square().sum(0).sqrt()[full])
            blood.append(lx.gas_exchange(scan)["blood_to_gas"][full])
        assert float((blood[1] / blood[0]).median()) == pytest.approx(left, rel=0.03)
        bright.append(float((image[1] / image[0]).median()))
    assert 0.93 < bright[0] < 0.98 and bright[1] > 1.2 and bright[2] < 0.9
