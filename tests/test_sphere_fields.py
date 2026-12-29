"""B1 and receive fields in a water sphere against Maxwell's equations and the static loop. SYNTHETIC data."""

import numpy as np
import pytest
import torch
from _twin_helpers import sequence, uniform_maps
from spectramr_io.scanner_fields import (
    Loop,
    dielectric_maps,
    loop_field,
    loop_ring,
    positions,
    wavenumber,
)
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.sphere_fields import WATER_EPS_R, _loop, _orders, _transmit, sphere_maps

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
LOOP = Loop((90.0, 60.0, 40.0), (-90.0, -60.0, -40.0), 45.0)
RING = loop_ring(8, array_radius_mm=120.0, loop_radius_mm=45.0)
RADIUS = 0.08


def _points(count=30, most=0.04):
    rng = np.random.default_rng(0)
    return torch.from_numpy(rng.uniform(-most, most, (3, count)))


def _field(p, k):
    return _loop(p, _orders(80, k, p.norm(dim=0), RADIUS), LOOP, RADIUS)


def _sent(p, k):
    return _transmit(p, _orders(1, k, p.norm(dim=0), RADIUS)[0])


def test_without_a_wavelength_a_loop_has_its_static_field():
    p = _points()
    got, want = _field(p, 1e-6 + 0j), loop_field(p[:, None] * 1e3, LOOP)[:, 0]
    assert float((got - want).abs().max()) < 1e-6 * float(want.abs().max())


@pytest.mark.parametrize("field", [_field, _sent])
def test_the_fields_solve_maxwells_equations_in_water(field):
    k = wavenumber(3.0, eps_r=WATER_EPS_R, sigma_s_m=0.3)
    p, h = _points(), 1e-3
    steps = torch.eye(3, dtype=torch.float64)[:, :, None] * h
    ahead, back = (torch.stack([field(p + s * steps[i], k) for i in range(3)]) for s in (1, -1))
    here = field(p, k)
    size = float(here.abs().max()) * abs(k)
    divergence = torch.stack([ahead[i, i] - back[i, i] for i in range(3)]).sum(0) / (2 * h)
    assert float(divergence.abs().max()) < 1e-3 * size
    waves = (ahead + back - 2 * here).sum(0) / h**2 + k * k * here
    assert float(waves.abs().max()) < 1e-3 * size * abs(k)


def test_the_transmit_field_is_continuous_at_the_surface():
    """Outside it is uniform plus a dipole at the centre: on the surface the part along r and the part across it are
    those of one dipole."""
    k = wavenumber(3.0, eps_r=WATER_EPS_R, sigma_s_m=0.0)
    p = _points()
    p = p / p.norm(dim=0) * RADIUS
    turning = torch.tensor([1.0, 1j, 0.0], dtype=torch.complex128)[:, None] / 2**0.5
    left = _sent(p, k) - turning
    n = (p / RADIUS).to(torch.complex128)
    pole = 3 * n * (turning * n).sum(0) - turning
    ratio = (left * pole.conj()).sum() / pole.abs().square().sum()
    assert float((left - ratio * pole).abs().max()) < 1e-9
    assert abs(complex(ratio)) > 0.05


@pytest.mark.parametrize("device", DEVICES)
def test_the_rim_of_a_water_phantom_keeps_its_signal(device):
    where = positions((64, 64), (32, 32), (220.0, 220.0), device=device)
    maps, b1 = sphere_maps(where, RING, field_t=3.0, radius_mm=85.0)
    assert maps.dtype == torch.complex64 and b1.dtype == torch.float32 and b1.device.type == device
    r = where[:2].square().sum(0).sqrt()
    rim = (r > 75) & (r < 84)
    assert 0.5 < float(b1[rim].mean()) < 0.65
    long = dielectric_maps(
        where, 8, field_t=3.0, seed=0, radius_mm=85.0, eps_r=78.0, sigma_s_m=0.0
    )[1]
    assert float(long[rim].mean()) < 0.4
    inside = r <= 85
    assert float(maps[:, inside].abs().square().sum(0).sqrt().mean()) == pytest.approx(
        1.0, abs=1e-4
    )
    if device == "cuda":
        host = sphere_maps(where.cpu(), RING, field_t=3.0, radius_mm=85.0)
        assert torch.allclose(maps.cpu(), host[0], atol=1e-5) and torch.allclose(
            b1.cpu(), host[1], atol=1e-5
        )


def test_the_maps_serve_a_scan():
    where = positions((32, 32), (16, 16), (224.0, 224.0))
    maps, b1 = sphere_maps(where, RING, field_t=3.0, radius_mm=85.0)
    scanner = ScannerCondition(3.0, 8, coil_seed=None, coil_maps=maps, b1_scale=b1)
    out = scan(sequence(ny=16, nx=16), uniform_maps(16, 16), scanner, noise_seed=None)
    assert out.kspace.shape == (8, 16, 16) and float(out.kspace.abs().max()) > 0


def test_what_it_does_not_serve_is_refused():
    where = positions((8, 8), (4, 4), (200.0, 200.0))
    askew = Loop((120.0, 0.0, 0.0), (0.0, 1.0, 0.0), 45.0)
    close = Loop((60.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 20.0)
    for coils, kw, words in (
        ([askew], {}, "face the centre"), ([close], {}, "1.1 radius"), ([], {}, "one loop"),
        (RING, {"field_t": 14.0}, "k radius"), (RING, {"radius_mm": 0.0}, "positive"),
        (RING, {"radius_mm": 5.0}, "no cell"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            sphere_maps(where, coils, **{"field_t": 3.0, "radius_mm": 85.0} | kw)
