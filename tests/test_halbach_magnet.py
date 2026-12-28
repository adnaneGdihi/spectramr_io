"""The field of a discrete Halbach magnet against the closed form on its axis. SIMULATED data."""

from typing import Any

import numpy as np
import pytest
import torch
from _error_problems import blob_maps, gradient_lines
from spectramr_io.halbach_magnet import (
    NDFEB_PPM_PER_C,
    HalbachMagnet,
    dipole_field,
    halbach_b0,
    temperature_drift,
)
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_twin import ScannerCondition, play

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
FIELD = 0.047


def _grid(n=16, device="cpu", z=0.0):
    return positions((2 * n, 2 * n), (n, n), (200.0, 200.0), offset_mm=z, device=device)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_the_field_on_the_axis_is_that_of_the_rings(axis):
    """A ring of N dipoles at radius R gives (3/2) N R^2 / r^5 at the distance r on its axis."""
    m = HalbachMagnet()
    z = torch.linspace(-80, 80, 9, dtype=torch.float64)
    got = dipole_field(torch.stack([0 * z, 0 * z, z]), m, axis)
    rings = np.linspace(-m.length_mm / 2, m.length_mm / 2, m.rings)
    r = np.hypot(m.radius_mm, z.numpy()[:, None] - rings)
    want = 1.5 * m.magnets * (m.radius_mm**2 / r**5).sum(1)
    along = "xyz".index(axis)
    np.testing.assert_allclose(got[along].numpy(), want, rtol=1e-12)
    across = got[[i for i in range(3) if i != along]]
    assert float(across.abs().max()) < 1e-12 * want.max()


@pytest.mark.parametrize("device", DEVICES)
def test_the_map_is_0_at_the_centre_and_the_same_on_every_device(device):
    magnet = HalbachMagnet(strength_spread=0.01, angle_spread_deg=0.5, seed=3)
    got = halbach_b0(_grid(device=device), magnet, field_t=FIELD)
    assert got.dtype == torch.float32 and got.device.type == device
    at_0 = halbach_b0(torch.zeros((3, 1), dtype=torch.float64), magnet, field_t=FIELD)
    assert abs(float(at_0)) < 1e-6
    want = halbach_b0(_grid(), magnet, field_t=FIELD)
    np.testing.assert_allclose(got.cpu().numpy(), want.numpy(), rtol=1e-5, atol=1e-2)
    other = halbach_b0(_grid(), HalbachMagnet(strength_spread=0.01, seed=4), field_t=FIELD)
    assert float((other - want).abs().max()) > 10


def test_warming_scales_the_whole_field():
    magnet, f0 = HalbachMagnet(), GAMMA_HZ_PER_T * FIELD
    cold, warm = (halbach_b0(_grid(), magnet, field_t=FIELD, warmer_c=c) for c in (0.0, 2.0))
    want = (cold.double() + f0) * (1 + 2e-6 * NDFEB_PPM_PER_C) - f0
    np.testing.assert_allclose(warm.numpy(), want.numpy(), rtol=1e-6, atol=1e-2)
    drift = temperature_drift(FIELD, settling_c=((2.0, 600.0),))
    assert float(drift.at(1e6)) == pytest.approx(2e-6 * NDFEB_PPM_PER_C * f0)
    assert float(drift.at(0.0)) == 0
    assert temperature_drift(FIELD, c_per_s=1e-3).hz_per_s == pytest.approx(-1.4e-6 * f0)


def test_a_play_takes_the_map():
    maps = blob_maps(16)
    maps.field_t = FIELD
    where = positions((32, 32), (16, 16), maps.fov_mm)
    b0 = halbach_b0(where, HalbachMagnet(), field_t=FIELD, b0_axis="x")
    scanner = ScannerCondition(FIELD, 1, coil_seed=None, b0_hz=b0, b0_axis="x")
    out = play(gradient_lines(16), maps, scanner, matrix=(16, 16), noise_seed=None)
    assert bool(torch.isfinite(torch.view_as_real(out.signal)).all())


def test_a_magnet_that_has_no_meaning_is_refused():
    bads: tuple[dict[str, Any], ...] = (
        {"radius_mm": 0.0}, {"magnets": 3}, {"strength_spread": 0.01}, {"angle_spread_deg": 40.0, "seed": 1},
    )  # fmt: skip
    for bad in bads:
        with pytest.raises(ValueError, match="HalbachMagnet"):
            HalbachMagnet(**bad)
    small = halbach_b0(_grid(), HalbachMagnet(radius_mm=100.0), field_t=FIELD)
    edge = halbach_b0(
        torch.tensor([[85.0], [0.0], [0.0]]), HalbachMagnet(radius_mm=100.0), field_t=FIELD
    )
    far = halbach_b0(
        torch.tensor([[100.0], [0.0], [0.0]]), HalbachMagnet(radius_mm=100.0), field_t=FIELD
    )
    assert bool(torch.isfinite(small).all()) and torch.equal(edge, far)
    with pytest.raises(ValueError, match="across the bore"):
        halbach_b0(_grid(), HalbachMagnet(), field_t=FIELD, b0_axis="z")
