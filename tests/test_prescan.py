"""Shims, flip calibration and receiver gain of a prescan. SIMULATED data."""

import copy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from _error_problems import FOV, blob_maps
from spectramr_io.digitiser import Digitiser
from spectramr_io.prescan import SHIM_TERMS, Prescan, prescan, shim
from spectramr_io.scanner_fields import HARMONICS, b0_harmonics, positions
from spectramr_io.scanner_twin import ScannerCondition

N, Z = 16, (-20.0, 0.0, 15.0)
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
NAMES = [n for terms in SHIM_TERMS.values() for n in terms]


def _where(device="cpu"):
    fov = (FOV * 1e3, FOV * 1e3)
    return torch.stack(
        [positions((2 * N, 2 * N), (N, N), fov, offset_mm=z, device=device) for z in Z], 1
    )


def _field(where):
    terms = {
        "1": 40.0,
        "x": -30.0,
        "z": 25.0,
        "x2-y2": 60.0,
        "z2": -20.0,
        "z3": 35.0,
        "x3-3xy2": 15.0,
    }
    return b0_harmonics(where, terms, radius_mm=100.0)


def _mask(where):
    return (where[0] / 80) ** 2 + (where[1] / 95) ** 2 < 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [0, 1, 2])
def test_the_shimmed_field_is_the_residual_of_least_squares(order, device):
    where = _where(device)
    b0, mask = _field(where), _mask(where)
    got, added = shim(b0, where, mask, order=order)
    names = [n for o in range(order + 1) for n in SHIM_TERMS[o]]
    on = mask.cpu().numpy()
    r = where.cpu().numpy() / 100.0
    a = np.stack([np.asarray(HARMONICS[n](*r))[on] for n in names], 1)
    want = b0.cpu().numpy().astype(np.float64)[on]
    c = np.linalg.lstsq(a, want, rcond=None)[0]
    np.testing.assert_allclose(got.cpu().numpy()[on], want - a @ c, atol=1e-3)
    np.testing.assert_allclose([added[n] for n in names], -c, atol=1e-3)


def test_a_field_of_the_shims_own_shape_is_removed_and_a_limit_leaves_the_rest():
    where = _where()
    mask = _mask(where)
    own = b0_harmonics(where, {"y": 50.0, "xy": -80.0}, radius_mm=100.0)
    assert float(shim(own, where, mask, order=2)[0].abs().max()) < 1e-2
    left, added = shim(own, where, mask, order=2, max_shim_hz=60.0)
    assert added["xy"] == 60.0 and added["y"] == pytest.approx(-50, abs=1e-3)
    want = b0_harmonics(where, {"xy": -20.0}, radius_mm=100.0)
    np.testing.assert_allclose(left.numpy(), want.numpy(), atol=1e-2)


def test_the_noise_of_the_map_moves_the_shim_by_its_standard_error():
    where = _where()
    b0, mask = _field(where), _mask(where)
    exact = shim(b0, where, mask, order=1)[1]
    drawn = [shim(b0, where, mask, order=1, map_error_hz=30.0, seed=s)[1]["x"] for s in range(60)]
    a = np.stack(
        [np.asarray(HARMONICS[n](*(where.numpy() / 100)))[mask.numpy()] for n in NAMES[:4]], 1
    )
    error = 30.0 * np.linalg.inv(a.T @ a)[1, 1] ** 0.5
    assert np.std(np.array(drawn) - exact["x"]) == pytest.approx(error, rel=0.3)


@pytest.mark.parametrize("device", DEVICES)
def test_a_prescan_sets_what_it_is_asked_for_and_nothing_else(device):
    maps = blob_maps(N)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    where = positions((2 * N, 2 * N), (N, N), maps.fov_mm, device=device)
    b1 = (0.8 + where[0] * 1e-3).float()
    scanner = ScannerCondition(
        3.0, 1, coil_seed=None, b0_hz=_field(where), b1_scale=b1, digitiser=Digitiser()
    )
    same, record = prescan(scanner, maps, (N, N), Prescan())
    assert same == scanner or (same.b0_hz is scanner.b0_hz and same.b1_scale is scanner.b1_scale)
    assert record == {"simulated": "SIMULATED"}
    spec = Prescan(shim_order=1, calibrate_flip=True, flip_error=0.05, gain_error=0.2, seed=1)
    after, record = prescan(scanner, maps, (N, N), spec)
    on = maps.pd > 0
    exact = prescan(scanner, maps, (N, N), replace(spec, flip_error=0.0))[0]
    assert float(exact.b1_scale[on].double().mean()) == pytest.approx(1, rel=1e-6)
    error = float(after.b1_scale[on].double().mean()) - 1
    assert 0 < abs(error) < 0.25
    assert after.digitiser.fill == pytest.approx(0.8 * record["receiver_gain"])
    assert record["std_hz"][1] < record["std_hz"][0]
    again = prescan(scanner, maps, (N, N), spec)[0]
    assert torch.equal(again.b0_hz, after.b0_hz) and torch.equal(again.b1_scale, after.b1_scale)


def test_the_shim_sees_the_field_of_the_tissue_but_leaves_it_to_the_tissue():
    maps = blob_maps(N)
    where = positions((2 * N, 2 * N), (N, N), maps.fov_mm)
    tissue: Any = copy.copy(maps)
    tissue.b0_hz = b0_harmonics(where, {"x": 45.0}, radius_mm=100.0)
    scanner = ScannerCondition(3.0, 1, coil_seed=None)
    after, _ = prescan(scanner, tissue, (N, N), Prescan(shim_order=1))
    np.testing.assert_allclose((after.b0_hz + tissue.b0_hz).numpy(), 0, atol=1e-2)
    stack, _ = prescan(scanner, [tissue, tissue], (N, N), Prescan(shim_order=1), z_mm=(-2.5, 2.5))
    assert stack.b0_hz.shape == (2, 2 * N, 2 * N)


def test_a_prescan_that_has_no_meaning_is_refused():
    bads: tuple[dict[str, Any], ...] = (
        {"shim_order": 3}, {"flip_error": 0.1, "seed": 1}, {"gain_error": 0.1}, {"map_error_hz": 1.0, "seed": 1},
        {"radius_mm": 0.0}, {"max_shim_hz": -1.0},
    )  # fmt: skip
    for bad in bads:
        with pytest.raises(ValueError, match="Prescan"):
            Prescan(**bad)
    with pytest.raises(ValueError, match="has none"):
        prescan(
            ScannerCondition(3.0, 1, coil_seed=None),
            blob_maps(N),
            (N, N),
            Prescan(gain_error=0.1, seed=1),
        )
