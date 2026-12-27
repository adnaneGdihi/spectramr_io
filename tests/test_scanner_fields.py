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


def test_the_dielectric_wavelength_and_the_transmit_null():
    k = sf.wavenumber(3.0, eps_r=63.0, sigma_s_m=0.0)
    want = 299792458.0 / (42.576e6 * 3.0 * math.sqrt(63.0))
    assert abs(2 * math.pi / k.real / want - 1) < 1e-6 and k.imag == 0
    assert 0.29 < want < 0.31
    assert sf.wavenumber(7.0).imag < 0 and 2 * math.pi / sf.wavenumber(7.0).real < 0.15
    # |J0(k r)| is zero at k r = 2.404826, and 1 on the axis.
    null = 2.404826 / sf.wavenumber(7.0, eps_r=52.0, sigma_s_m=0.0).real * 1e3
    where = torch.tensor([[[0.0, null, 0.0]], [[0.0, 0.0, 0.0]], [[0.0] * 3]], dtype=torch.float64)
    _, b1 = sf.dielectric_maps(where, 2, field_t=7.0, seed=0, eps_r=52.0, sigma_s_m=0.0)
    assert float(b1[0, 0]) == pytest.approx(1.0, abs=1e-6)
    assert float(b1[0, 1]) < 1e-3
    with pytest.raises(ValueError, match="above 1.5"):
        sf.dielectric_maps(where, 2, field_t=1.5, seed=0)


def test_the_dielectric_coils_become_the_quasi_static_wires_at_low_field():
    where = sf.positions((12, 12), (12, 12), (160.0, 160.0))
    rho, radius = 130.0, 100.0
    pairs = [(0.3 + 0.5, 0.3 - 0.5), (2.4 + 0.5, 2.4 - 0.5)]
    low = sf._receive(where, complex(1e-4, 0.0), pairs, rho * 1e-3, radius * 1e-3)
    big = 10_000.0
    fields = []
    for first, second in pairs:
        total = 0.0
        for angle, sign in ((first, 1.0), (second, -1.0)):
            c, s = math.cos(angle), math.sin(angle)
            # A loop so large that the arc through the array is a wire along z.
            centre = ((rho + big) * c, (rho + big) * s, 0.0)
            loop = sf.Loop(centre, (-s * sign, c * sign, 0.0), big)
            total = total + sf.loop_field(where, loop, segments=40_000)
        fields.append(torch.complex(total[0], -total[1]))
    want = torch.stack(fields)
    # One complex scale: the sense of the current and the units are free.
    inside = torch.hypot(where[0], where[1]) < radius
    a, b = low[:, inside].flatten(), want[:, inside].flatten().to(torch.complex128)
    scale = torch.vdot(a, b) / torch.vdot(a, a)
    assert float((a * scale - b).norm() / b.norm()) < 0.03
    assert float(
        sf._series(torch.full((1, 1), 1e-4, dtype=torch.complex128), 1).abs()
    ) == pytest.approx(1.0)
