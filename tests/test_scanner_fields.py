"""B0 patterns and loop fields for magnets of any field direction."""

import math

import pytest
import torch
from _twin_helpers import sequence, uniform_maps
from spectramr_io import scanner_fields as sf
from spectramr_io.scanner_twin import ScannerCondition, scan

GRID = {"cells": (32, 32), "matrix": (16, 16), "fov_mm": (224.0, 224.0)}


def test_pixel_n_over_2_is_at_zero():
    x, y, z = sf.positions(**GRID, offset_mm=7.0)
    assert abs(float(x[0, 16:18].mean())) < 1e-12 and abs(float(y[16:18, 0].mean())) < 1e-12
    assert float(z.min()) == float(z.max()) == 7.0


@pytest.mark.parametrize("name", sorted(sf.HARMONICS))
def test_every_harmonic_solves_laplaces_equation(name):
    p = torch.tensor([0.3, -0.7, 0.4], dtype=torch.float64)
    hess = torch.autograd.functional.hessian(lambda r: sf.HARMONICS[name](*r) + 0 * r.sum(), p)
    assert abs(float(hess.trace())) < 1e-12


def test_b0_harmonics_scale_at_the_reference_radius():
    at = torch.tensor([[[100.0]], [[0.0]], [[0.0]]], dtype=torch.float64)
    assert float(sf.b0_harmonics(at, {"x": 30.0, "x2-y2": 5.0}, radius_mm=100.0)) == 35.0
    with pytest.raises(ValueError, match="unknown harmonics"):
        sf.b0_harmonics(at, {"w": 1.0}, radius_mm=100.0)


@pytest.mark.parametrize("normal", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 2.0, -0.5)])
def test_a_loop_matches_its_on_axis_field(normal):
    n = torch.tensor(normal, dtype=torch.float64)
    n = n / n.norm()
    at = (60.0 * n)[:, None, None]
    b = sf.loop_field(at, sf.Loop((0.0, 0.0, 0.0), normal, 80.0))[:, 0, 0]
    # mu0 R^2 / (2 (R^2 + z^2)^1.5) per ampere, in uT.
    want = 4e-7 * math.pi * 0.08**2 / (2 * (0.08**2 + 0.06**2) ** 1.5) * 1e6
    assert torch.allclose(b, want * n, atol=1e-9)


def test_a_coil_along_b0_is_blind_in_that_magnet_only():
    where = sf.positions(**GRID)
    coil = sf.solenoid(9, length_mm=200.0, radius_mm=130.0)
    maps = sf.coil_maps(where, [coil], field_t=0.05, b0_axis="x")
    assert maps.shape == (1, 32, 32) and float(maps.abs().mean()) == pytest.approx(1.0, rel=1e-5)
    # On the mid-plane of a solenoid the field is purely axial.
    with pytest.raises(ValueError, match="no coil sees"):
        one = [sf.Loop((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 200.0)]
        sf.coil_maps(where, [one], field_t=0.05, b0_axis="z")


def test_the_quasi_static_range_is_enforced():
    where = sf.positions(**GRID)
    ring = [[loop] for loop in sf.loop_ring(4, array_radius_mm=150.0, loop_radius_mm=60.0)]
    assert sf.coil_maps(where, ring, field_t=1.5).dtype == torch.complex64
    with pytest.raises(ValueError, match="electromagnetic solver"):
        sf.coil_maps(where, ring, field_t=7.0)


def test_scan_uses_the_coil_maps_it_is_given():
    maps = uniform_maps(16, 16)
    seq = sequence(ny=16, nx=16)
    seeded = scan(seq, maps, ScannerCondition(3.0, 2, coil_seed=3), noise_seed=None)
    given = torch.full((2, 32, 32), 0.5 + 0.5j, dtype=torch.complex64)
    uniform = ScannerCondition(3.0, 2, coil_seed=None, coil_maps=given)
    out = scan(seq, maps, uniform, noise_seed=None)
    assert torch.equal(out.kspace[0], out.kspace[1])
    assert not torch.allclose(out.kspace, seeded.kspace)
    assert torch.allclose(out.coil_maps, given[:, ::2, ::2])
    with pytest.raises(ValueError, match="not both"):
        both = ScannerCondition(3.0, 2, coil_seed=3, coil_maps=given)
        scan(seq, maps, both, noise_seed=None)
    with pytest.raises(ValueError, match="shape"):
        few = ScannerCondition(3.0, 3, coil_seed=None, coil_maps=given)
        scan(seq, maps, few, noise_seed=None)
