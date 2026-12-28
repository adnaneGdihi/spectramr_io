"""The shear wave against closed forms, and the stiffness that the inversion finds in a scan of it."""

from __future__ import annotations

import cmath
import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import elastic_wave as ew
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io.many_fields import play_factors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.tissue_stiffness import modulus
from test_spectroscopy import DEVICES

N = 64
SCANNER = ScannerCondition(3.0, 2, coil_seed=1, snr0=60.0)
ALIKE = dict.fromkeys(("white_matter", "cortical_grey", "deep_grey", "csf", "ventricle"), (3000.0, 1500.0))  # fmt: skip


def brain(device="cpu", disease="healthy"):
    spec = pt.PatientSpec("brain", disease, 1, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=N, fov_mm=224.0, field_t=3.0, device=device)


def echo(te_ms=22.0):
    return sl.parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(224.0, 224.0), slice_mm=5.0,
                              tr_ms=60.0, te_ms=te_ms, flip_deg=25.0, dummies=4)  # fmt: skip


def inside(mask, away=0):
    """The voxels wholly in a mask of the cells, and ``away`` voxels from its edge."""
    share = torch.nn.functional.avg_pool2d(mask[None, None].float(), 2)
    return -torch.nn.functional.max_pool2d(-share, 2 * away + 1, 1, away)[0, 0] > 0.99


@pytest.mark.parametrize("device", DEVICES)
def test_a_wave_between_a_driven_and_a_free_edge(device):
    """``u = cos(k (L - x)) / cos(k L)`` with ``k^2 = rho omega^2 / G``."""
    n, step, modulus_pa = 200, 5e-4, 2000 + 900j
    g = torch.full((3, n), modulus_pa, dtype=torch.complex128, device=device)
    held = torch.zeros((3, n), dtype=torch.bool, device=device)
    held[:, 0] = True
    scale = 1000 * (2 * math.pi * 60) ** 2
    u = ew._solve(g, held, 1.0, (step, step), scale)[1].cpu().numpy()
    k = cmath.sqrt(scale / modulus_pa)
    end = (n - 0.5) * step
    x = np.arange(n) * step
    np.testing.assert_allclose(u, np.cos(k * (end - x)) / np.cos(k * end), atol=2e-3)


@pytest.mark.parametrize(("own", "wave"), [(60.0, 60.0), (90.0, 50.0)])
def test_the_encoding_is_the_integral_of_the_motion(own, wave):
    e = ew.MotionEncoding(20.0, 2, own)
    t = (np.arange(200_000) + 0.5) / 200_000 * 2 / own
    g = 20e-3 * np.sin(2 * np.pi * own * t)
    want = 2 * np.pi * 42.576e6 * 1e-6 * (g * np.exp(2j * np.pi * wave * t)).mean() * 2 / own
    assert e.radians_per_um(wave) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_one_stiffness_comes_back_within_three_percent_away_from_its_edge(device):
    maps = brain(device)
    wave = ew.shear_wave(maps, stiffness=ALIKE)
    scan = ew.acquire_elastography(echo(), maps, SCANNER, wave, matrix=(N, N), noise_seed=1)
    out = ew.stiffness_map(scan)
    there = inside((wave.storage - 3000).abs() < 1, 5) & out["storage"].isfinite()
    assert int(there.sum()) > 200
    assert float(out["storage"][there].median()) == pytest.approx(3000, rel=0.03)
    assert float(out["loss"][there].median()) == pytest.approx(1500, rel=0.05)
    again = ew.acquire_elastography(echo(), maps, SCANNER, wave, matrix=(N, N), noise_seed=1)
    assert torch.equal(again.kspace, scan.kspace)
    assert scan.record["stiffness"]["bone"]["status"] == "assumption"


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_a_tumour_is_softer_in_the_map_as_in_the_truth(seed):
    """The inversion averages 5 voxels, so a small lesion of rim, core and oedema shows the mean around each voxel."""
    spec = pt.PatientSpec("brain", "tumour", seed, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=N, fov_mm=224.0, field_t=3.0)
    wave = ew.shear_wave(maps)
    scan = ew.acquire_elastography(echo(), maps, SCANNER, wave, matrix=(N, N), noise_seed=2)
    out = ew.stiffness_map(scan)["storage"]
    truth = torch.nn.functional.avg_pool2d(wave.storage[None, None], 2)
    truth = torch.nn.functional.avg_pool2d(truth, 5, 1, 2, count_include_pad=False)[0, 0]
    white = inside(maps.labels == maps.label_names.index("white_matter")) & out.isfinite()
    lesion = inside(maps.lesion > 0) & out.isfinite()
    assert float(out[lesion].median()) == pytest.approx(float(truth[lesion].median()), rel=0.12)
    assert float(out[white].median()) == pytest.approx(2100, rel=0.1)
    assert out[lesion].median() < 0.9 * out[white].median()


def test_the_box_of_the_patient_and_a_wave_without_an_answer():
    maps = brain()
    roomy = [torch.nn.functional.pad(getattr(maps, k), (6, 2, 3, 5)) for k in ("pd", "labels")]
    wide = replace(
        maps,
        pd=roomy[0],
        labels=roomy[1],
        fov_mm=tuple(f * (2 * N + 8) / (2 * N) for f in maps.fov_mm),
    )
    got = ew.shear_wave(wide).displacement_um[3:-5, 6:-2]
    torch.testing.assert_close(got, ew.shear_wave(maps).displacement_um, rtol=1e-4, atol=1e-4)
    empty = torch.zeros((3, 3), dtype=torch.complex128)
    with pytest.raises(ValueError, match="no one solution"):
        ew._solve(empty, empty != 0, 1.0, (1e-3, 1e-3), 0.0)


def test_factors_are_receive_fields():
    maps, seq = brain(), echo(8.0)
    one = torch.ones_like(maps.pd)
    noise = {"matrix": (N, N), "noise_seed": None}
    got, _ = play_factors(seq, maps, SCANNER, torch.stack([one, 0.5j * one]), **noise)
    want = play(seq, maps, SCANNER, **noise).signal
    top = want.abs().max()
    assert float((got[0] - want).abs().max() / top) < 1e-6
    assert float((got[1] - 0.5j * want).abs().max() / top) < 1e-6
    two = np.array([[1.0, 0.3], [0.3, 1.0]])
    linked = replace(SCANNER, noise_covariance=two)
    noisy, _ = play_factors(seq, maps, linked, torch.stack([one, one]), matrix=(N, N), noise_seed=3)
    noise_of = (noisy - want).flatten(0, 1)
    seen = torch.corrcoef(noise_of).real
    assert float(seen[0, 1]) == pytest.approx(0.3, abs=0.05)
    assert float(seen[0, 2]) == pytest.approx(0.0, abs=0.05)


def test_moduli_and_refusals():
    assert modulus("white_matter", 60.0) == ew.modulus("white_matter", 60.0)
    assert modulus("cortical_grey", 50.0).storage == pytest.approx(1880)
    assert modulus("liver", 60.0).status == modulus("putamen", 60.0).status == "assumption"
    maps = brain()
    for make, match in (
        (lambda: modulus("white_matter", 200.0), "40 to 90 Hz"),
        (lambda: modulus("lung", 60.0), "no stiffness is held for 'lung'"),
        (lambda: ew.shear_wave(maps, driver="left foot"), "no driver"),
        (lambda: ew.shear_wave(maps, stiffness={"white_matter": (100.0, 10.0)}), "needs cells below"),
        (lambda: ew.shear_wave(maps, stiffness={"cheese": (1e3, 0.0)}), "no tissue"),
        (lambda: ew.MotionEncoding(cycles=0), "whole number"),
        (lambda: ew.phase_seen(ew.shear_wave(maps), ew.MotionEncoding(), 2), "3 offsets"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
    wave = ew.shear_wave(maps)
    with pytest.raises(ValueError, match="the echo time is 8.0 ms"):
        ew.acquire_elastography(echo(8.0), maps, SCANNER, wave, matrix=(N, N), noise_seed=None)
