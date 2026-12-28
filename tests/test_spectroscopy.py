"""Spectra of a patient: spin systems against an independent simulation, amounts, fields, lipids and noise in closed form."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _spectro_problems import SPINS as REFERENCE
from _spectro_problems import spin_system
from spectramr_io import gpu
from spectramr_io import metabolites as met
from spectramr_io import patient_twin as pt
from spectramr_io import spectroscopy as sp
from spectramr_io.nuclei import WATER_PROTONS_MM
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.spin_systems import SPINS, press_lines
from spectramr_io.tissue_maps import slab

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None)
F0 = 42.577 * 3.0
BOX: Any = {"centre_mm": (0.0, 0.0), "size_mm": (28.0, 21.0), "noise_seed": None}


def box(**changed) -> Any:
    return {**BOX, **changed}


def brain(device="cpu", disease="healthy", matrix=32):
    spec = pt.PatientSpec("brain", disease, 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=matrix, fov_mm=224.0, field_t=3.0, device=device)
    return replace(maps, slice_mm=15.0)


def uniform(tissue="white_matter", device="cpu"):
    """The grid full of one tissue."""
    maps = brain(device)
    ones = torch.ones_like(maps.pd)
    label = torch.full_like(maps.labels, maps.label_names.index(tissue))
    return replace(
        maps, pd=0.7 * ones, labels=label, ppm=0 * ones, t1_ms=800 * ones, t2_ms=80 * ones
    )


def only(name, mm=10.0, tissue="white_matter"):
    return {tissue: {**dict.fromkeys(met.TISSUES[tissue], 0.0), name: mm}}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_the_lines_of_a_hard_pulse_are_those_of_another_simulation(name):
    ours, theirs = {"Ins": "mI", "PCh": "Cho"}.get(name, name), REFERENCE[name]
    t = np.arange(512) * 5e-4
    got = sum(
        np.exp(2j * np.pi * np.outer(t, hz)) @ a
        for hz, a in (press_lines(s, 123.2) for s in SPINS[ours])
    )
    want = sum(copies * spin_system(ppm, j, 512, 5e-4) for ppm, j, copies in theirs)
    np.testing.assert_allclose(got, want, atol=0.02 * abs(want[0]))


@pytest.mark.parametrize("te", [20.0, 72.0, 144.0, 288.0])
def test_the_doublet_of_lactate_turns_over(te):
    """First-order theory at 3 T: the methyl lines carry ``3 cos(pi J TE)`` in phase."""
    hz, amount = press_lines(SPINS["Lac"][0], F0, te / 2, te / 2)
    methyl = amount[hz / F0 + 4.65 < 2].sum()
    assert methyl.real == pytest.approx(3 * math.cos(math.pi * 6.933 * te * 1e-3), abs=0.06)
    assert abs(press_lines(SPINS["Cho"][0], F0, te / 2, te / 2)[1].sum() - 9) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_a_singlet_has_the_amount_and_the_decay_of_its_protons(device):
    seq = sp.Press(tr_ms=1500.0, te1_ms=20.0, te2_ms=30.0, samples=512, linewidth_hz=2.0)
    out = sp.single_voxel(uniform(device=device), SCANNER, seq, concentrations=only("Cho"), **BOX)
    m = met.TISSUES["white_matter"]["Cho"]
    # The magnetisation followed step by step to its steady state.
    z = 1.0
    rest = lambda z, ms: 1 - (1 - z) * math.exp(-ms / m.t1_ms)  # noqa: E731
    for _ in range(30):
        start = z
        z = rest(-rest(-rest(0.0, 10.0), 25.0), 1465.0)
    t = np.arange(512) / 2000.0
    want = 9 * 10.0 / WATER_PROTONS_MM * start * np.exp(-(50 + 1e3 * t) / m.t2_ms - math.pi * 2 * t)
    want = want * np.exp(2j * np.pi * (3.208 - 4.65) * F0 * t)
    np.testing.assert_allclose(out.signal[0].cpu().numpy(), want, atol=2e-3 * abs(want[0]))
    assert out.truth["Cho"] == pytest.approx(10.0, rel=1e-5) and out.signal.device.type == device
    ppm, spectrum = out.spectrum()
    assert float(ppm[spectrum[0].abs().argmax()]) == pytest.approx(3.208, abs=0.04)


def test_a_field_across_the_voxel_widens_the_lines():
    """A linear field over a box gives the sinc of the difference between its sides."""
    maps = uniform()
    y = (torch.arange(64, dtype=torch.float64) + 0.5) / 64 * 224.0 - 112.0
    tilt = replace(SCANNER, b0_hz=(0.5 * y)[:, None].expand(64, 64))
    seq = sp.Press(samples=256)
    a, b = (sp.single_voxel(maps, s, seq, concentrations=only("Cr"), **box(size_mm=(56.0, 21.0))).signal[0]
            for s in (SCANNER, tilt))  # fmt: skip
    t = np.arange(256) / 2000.0
    np.testing.assert_allclose((b / a).abs().numpy(), np.abs(np.sinc(0.5 * 56 * t)), atol=0.01)


def test_the_voxels_of_an_image_and_a_voxel_agree():
    """A uniform object has no side lobes: every voxel holds the decay of a box."""
    seq = sp.Press(samples=128)
    image = sp.spectroscopic_image(uniform(), SCANNER, seq, matrix=(8, 16), noise_seed=None)
    one = sp.single_voxel(uniform(), SCANNER, seq, **BOX).signal[0]
    assert image.signal.shape == (1, 8, 16, 128)
    got = image.image()[0]
    assert torch.allclose(got, one.expand_as(got), atol=1e-3 * float(one.abs().max()))
    assert torch.allclose(image.truth["NAA"], torch.tensor(14.26))
    with pytest.raises(ValueError, match="one voxel"):
        sp.single_voxel(uniform(), SCANNER, seq, **BOX).image()


def test_the_truth_of_an_image_lies_on_its_voxels():
    """A tissue in one quadrant about the isocentre: the voxels that the signal puts it in are those of the truth."""
    maps = uniform("csf")
    labels = maps.labels.clone()
    # Voxel (4, 5) of 8 x 8 is centred at (0, 28) mm: 28 mm wide, 8 cells.
    from spectramr_io.scanner_fields import positions

    where = positions((64, 64), (32, 32), (224.0, 224.0))
    inside = (where[1].abs() < 14) & ((where[0] - 28).abs() < 14)
    labels[inside] = maps.label_names.index("white_matter")
    seq = sp.Press(samples=64)
    out = sp.spectroscopic_image(
        replace(maps, labels=labels), SCANNER, seq, matrix=(8, 8), noise_seed=None
    )
    assert float(out.truth["NAA"][4, 5]) == pytest.approx(14.26, rel=1e-5)
    assert float(out.truth["NAA"].sum()) == pytest.approx(14.26, rel=1e-5)
    power = out.image()[0].abs().sum(-1)
    assert int(power.argmax()) == 4 * 8 + 5


def test_the_fat_of_the_scalp_reaches_the_brain_of_an_image():
    maps, seq = brain(), sp.Press(samples=512, te1_ms=15.0, te2_ms=15.0)
    dry = replace(maps, pd=torch.where(maps.ppm < -1, 0.0, maps.pd))
    lipid = []
    for m in (maps, dry):
        out = sp.spectroscopic_image(m, SCANNER, seq, matrix=(16, 16), noise_seed=None)
        ppm, spectrum = out.spectrum(out.image()[0, 8, 8])
        lipid.append(float(spectrum[(ppm > 1.0) & (ppm < 1.5)].abs().max()))
    assert lipid[0] > 3 * lipid[1]
    box = sp.single_voxel(maps, SCANNER, seq, **BOX).signal
    assert torch.equal(box, sp.single_voxel(dry, SCANNER, seq, **BOX).signal)


def test_water_is_what_its_suppression_leaves():
    maps, seq = uniform(), sp.Press(samples=64, tr_ms=2000.0, te1_ms=15.0, te2_ms=15.0)
    none = {"white_matter": dict.fromkeys(met.TISSUES["white_matter"], 0.0)}
    level = [abs(complex(sp.single_voxel(maps, SCANNER, replace(seq, water_residual=w), concentrations=none, **BOX).signal[0, 0]))
             for w in (1.0, 0.01, 0.0)]  # fmt: skip
    assert level[0] == pytest.approx(0.7 * float(seq.left(800.0)) * math.exp(-30 / 80), rel=1e-4)
    assert level[1] == pytest.approx(level[0] / 100, rel=1e-4) and level[2] == 0.0


def test_the_noise_has_its_level_and_follows_its_seed():
    seq = sp.Press(samples=2048, averages=4)
    run = lambda seed: sp.single_voxel(uniform(), SCANNER, seq, **box(noise_seed=seed))  # noqa: E731
    clean, a, b = run(None), run(3), run(3)
    assert torch.equal(a.signal, b.signal) and not torch.equal(a.signal, run(4).signal)
    # SNR 12 for unit signal in 1 mm^3 and 1 s: 28 x 21 x 15 mm^3 and four samples of 0.5 ms.
    want = 1 / (12 * 28 * 21 * 15 * math.sqrt(4 / 2000))
    assert a.noise_std == pytest.approx(want, rel=1e-6)
    assert float((a.signal - clean.signal).real.std()) == pytest.approx(want, rel=0.06)


def test_a_slab_is_the_mean_of_its_layers():
    a, b = uniform(), uniform("cortical_grey")
    seq = sp.Press(samples=64)
    parts = [sp.single_voxel(m, SCANNER, seq, **BOX).signal for m in (a, b)]
    for both in ((a, b), slab([a, b])):
        got = sp.single_voxel(both, SCANNER, seq, **BOX)
        assert torch.allclose(got.signal, (parts[0] + parts[1]) / 2, atol=1e-9)
        assert got.truth["NAA"] == pytest.approx((14.26 + 17.16) / 2, rel=1e-5)


def test_a_fit_finds_the_amounts_of_a_tumour():
    """End to end: the library's ``quest`` on a noisy voxel in white matter, corrected for the relaxation that was put in."""
    from spectramr_io import solvers

    names = ("NAA", "Cr", "Cho", "mI", "Glu", "Gln")
    seq = sp.Press(samples=1024, averages=512, te1_ms=15.0, te2_ms=15.0, linewidth_hz=3.0)
    out = sp.single_voxel(uniform("tumour_rim"), SCANNER, seq, **box(noise_seed=1),
                          concentrations={"tumour_rim": {"Lac": 0.0}})  # fmt: skip
    scale = 1e5
    fit = solvers.solve("quest", (out.signal[0] * scale)[:, None, None],
                        arrays={"basis": torch.as_tensor(sp.basis(names, seq, 3.0) * scale)}, dt=1 / seq.bandwidth_hz)  # fmt: skip
    for i, name in enumerate(names[:4]):
        m = met.TISSUES["tumour_rim"][name]
        left = float(seq.left(m.t1_ms)) * math.exp(-seq.te_ms / m.t2_ms)
        assert float(fit.outputs["amplitudes"][i].squeeze()) / left == pytest.approx(
            m.mm, rel=0.1
        ), name


def test_every_amount_has_a_status():
    for tissue, table in met.TISSUES.items():
        for name, m in table.items():
            assert m.status in ("source", "derived", "assumption"), (tissue, name)
            assert (m.doi is None) == (m.status == "assumption"), (tissue, name)
            assert m.relaxation_doi
    record = sp.single_voxel(uniform(), SCANNER, sp.Press(samples=16), **BOX).record
    assert record["tissues"]["white_matter"]["NAA"]["doi"] and record["simulated"] == "SIMULATED"


@pytest.mark.skipif(len(DEVICES) < 2, reason="no CUDA device")
def test_cuda_gives_the_same_spectra():
    seq = sp.Press(samples=512, water_residual=0.01)
    scanner = ScannerCondition(3.0, 4, coil_seed=2)
    a, b = (
        sp.spectroscopic_image(brain(d), scanner, seq, matrix=(8, 8), noise_seed=5).signal.cpu()
        for d in DEVICES
    )
    assert torch.allclose(a, b, atol=1e-4 * float(a.abs().max()))


def test_refusals():
    from spectramr_io.scanner_errors import ScannerErrors

    maps, seq = uniform(), sp.Press(samples=16)
    body = pt.render_patient(
        pt.PatientSpec("abdomen", "healthy", 1), matrix=32, fov_mm=340.0, field_t=3.0
    )
    one = lambda m=maps, s=SCANNER, q=seq, **k: sp.single_voxel(m, s, q, **box(**k))  # noqa: E731
    for make, match in (
        (lambda: one(body, size_mm=(300.0, 300.0)), "no metabolites are held"),
        (lambda: one(concentrations={"white_matter": {"gold": 1.0}}), "unknown metabolite 'gold'"),
        (lambda: one(concentrations={"white_matter": {"NAA": -1.0}}), "at least 0 mM"),
        (lambda: one(concentrations={"cheese": {"NAA": 1.0}}), "no tissue"),
        (lambda: one(s=replace(SCANNER, errors=ScannerErrors())), "scanner.errors"),
        (lambda: one(s=ScannerCondition(1.5, 1, coil_seed=None)), "field_t"),
        (lambda: one(centre_mm=(110.0, 0.0)), "leaves the maps"),
        (lambda: one(size_mm=(1.0, 1.0)), "below a cell"),
        (lambda: sp.Press(te1_ms=0.0), "te1_ms"),
        (lambda: sp.Press(water_residual=2.0), "water_residual"),
        (lambda: sp.Press(samples=8192), "longer than tr_ms"),
        (
            lambda: sp.spectroscopic_image(maps, SCANNER, seq, matrix=(7, 8), noise_seed=None),
            "divide",
        ),
        (lambda: sp.basis(("gold",), seq, 3.0), "unknown metabolites"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
