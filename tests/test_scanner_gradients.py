"""Nonlinear gradients against a rescaled voxel size, the analytic phase of a displaced point, the
b value of a bent gradient, and the refusals. SIMULATED data."""

import dataclasses
import math

import pytest
import torch
from _error_problems import HEAD, blob_maps, gradient_lines, relative
from _twin_helpers import sequence, uniform_maps
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_twin import play, scan

N, R = 16, 100.0


def devices():
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def bent(scanner=HEAD, motion=None, **terms):
    errors = ScannerErrors(motion=motion, gradient_nonlinearity=GradientNonlinearity(**terms))
    return dataclasses.replace(scanner, errors=errors)


def on(maps, device):
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    return maps


def signal(seq, maps, scanner, **kw):
    return play(seq, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-6, **kw)


def point(device):
    """One occupied cell, and its position in mm."""
    maps = uniform_maps(N, N, adc=0.0)
    maps.pd = torch.zeros_like(maps.pd)
    row, col = 7, 25
    maps.pd[row, col] = 1.0
    fov = maps.fov_mm[0]
    at = lambda j: ((j + 0.5) / 2 - N // 2 - 0.5) / N * fov  # noqa: E731
    return on(maps, device), (at(col), at(row), 0.0)


def displacement(r_mm):
    """x3-3xy2 of 6 mm on the x axis and xy of -4 mm on the y axis, mm."""
    x, y = r_mm[0] / R, r_mm[1] / R
    return (6.0 * (x**3 - 3 * x * y * y), -4.0 * x * y, 0.0)


TERMS = {"x": {"x3-3xy2": 6.0}, "y": {"xy": -4.0}}


@pytest.mark.parametrize("device", devices())
def test_a_linear_error_is_a_rescaled_voxel_size(device):
    seq, maps = gradient_lines(N), on(blob_maps(N), device)
    # The object shrinks, so the band the rescaled grid resolves only grows.
    ex, ey = -0.04, -0.07
    got = signal(seq, maps, bent(x={"x": ex * R}, y={"y": ey * R})).signal
    plain = signal(seq, maps, HEAD).signal
    maps.fov_mm = (224.0 * (1 + ey), 224.0 * (1 + ex))
    want = signal(seq, maps, HEAD).signal
    assert relative(got.cpu(), want.cpu()) < 1e-5
    assert relative(plain.cpu(), want.cpu()) > 0.05


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("shift_mm", [(0.0, 0.0, 0.0), (9.0, -14.0, 0.0)])
def test_a_cubic_error_moves_a_point_by_its_analytic_displacement(device, shift_mm):
    seq, (maps, r) = gradient_lines(N), point(device)
    motion = None
    if any(shift_mm):
        motion = Motion(torch.tensor([shift_mm] * N), torch.zeros(N, 3))
    still = (
        HEAD if motion is None else dataclasses.replace(HEAD, errors=ScannerErrors(motion=motion))
    )
    plain = signal(seq, maps, still)
    got = signal(seq, maps, bent(motion=motion, **TERMS)).signal.cpu()
    moved = displacement([a + b for a, b in zip(r, shift_mm, strict=True)])
    k = torch.as_tensor(plain.k, dtype=torch.float64)
    turns = k @ torch.tensor(moved, dtype=torch.float64) * 1e-3

    def shifted(sign):
        return plain.signal.cpu() * torch.polar(
            torch.ones_like(turns), -2 * math.pi * sign * turns
        ).to(torch.complex64)

    assert relative(got, shifted(1)) < 1e-4
    assert relative(got, shifted(-1)) > 0.1  # a sign error would show


@pytest.mark.parametrize("device", devices())
def test_the_b_value_is_that_of_the_gradient_the_spin_sees(device):
    seq = sequence(ny=N, nx=N, tr_ms=3000, b_value=1000.0, b_axis="x")
    maps = on(uniform_maps(N, N, adc=2.0e-3), device)
    e = -0.1
    got = signal(seq, maps, bent(x={"x": e * R})).signal.cpu()
    maps.fov_mm = (224.0, 224.0 * (1 + e))
    rescaled = signal(seq, maps, HEAD).signal.cpu()
    change = math.exp(-1000.0 * 2.0e-3 * ((1 + e) ** 2 - 1))
    assert change > 1.4
    # The imaging gradients add under 1 s/mm^2 to the nominal b value.
    assert relative(got, rescaled * change) < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_both_devices_agree_with_motion_concomitant_and_off_resonance():
    seq = sequence(ny=N, nx=N, tr_ms=3000, b_value=500.0, b_axis="y")
    y = torch.linspace(-1, 1, 2 * N)
    b0 = (60.0 * y[:, None] + 20.0 * y[None, :]).float()
    lines = 4 + N
    motion = Motion(
        torch.stack([torch.linspace(0, 6, lines), torch.zeros(lines), torch.zeros(lines)], dim=1),
        torch.stack([torch.zeros(lines), torch.zeros(lines), torch.linspace(0, 8, lines)], dim=1),
    )
    terms = {"x": {"xz2": 5.0, "x3-3xy2": 4.0}, "y": {"xy": -3.0}, "z": {"z3": 2.0, "x2-y2": 1.0}}
    out = []
    for device in ("cpu", "cuda"):
        maps = on(blob_maps(N, t1=800.0, t2=80.0), device)
        maps.adc = torch.full_like(maps.adc, 1.0e-3)
        scanner = dataclasses.replace(HEAD, field_t=0.064, b0_hz=b0.to(device), concomitant=True)
        maps.field_t = 0.064
        out.append(signal(seq, maps, bent(scanner, motion, **terms), offset_mm=20.0).signal.cpu())
    assert relative(out[1], out[0]) < 1e-5


def test_zero_coefficients_change_nothing_and_the_closed_forms_refuse():
    seq, maps = sequence(ny=N, nx=N, tr_ms=3000), blob_maps(N, t1=800.0, t2=80.0)
    empty = bent(x={"x3-3xy2": 0.0})
    assert torch.equal(signal(seq, maps, empty).signal, signal(seq, maps, HEAD).signal)
    closed = [scan(seq, maps, s, noise_seed=None).kspace for s in (empty, HEAD)]
    assert torch.equal(*closed)
    scanner = bent(**TERMS)
    with pytest.raises(ValueError, match="gradient_nonlinearity"):
        scan(seq, maps, scanner, noise_seed=None)
    with pytest.raises(ValueError, match="gradient_nonlinearity"):
        scan_volume(seq, [maps], scanner, matrix=(1, N, N), slab_mm=5.0, noise_seed=None)


def test_unknown_harmonics_and_values_are_refused():
    with pytest.raises(ValueError, match="unknown harmonics"):
        GradientNonlinearity(x={"x4": 1.0})
    with pytest.raises(ValueError, match="non-finite"):
        GradientNonlinearity(y={"x": math.nan})
    with pytest.raises(ValueError, match="radius_mm"):
        GradientNonlinearity(radius_mm=0.0)
    with pytest.raises(TypeError, match="GradientNonlinearity"):
        ScannerErrors(gradient_nonlinearity={"x": {"x": 1.0}})


def test_the_metric_is_the_jacobian_of_the_displacement():
    bend = GradientNonlinearity(**TERMS)
    at = torch.tensor([[40.0], [-25.0], [10.0]], dtype=torch.float64)
    block = bend.block(at)[:, 0].double()
    encoded = lambda r: r + torch.tensor(displacement(r.tolist()), dtype=torch.float64)  # noqa: E731
    h = 1e-3
    jac = torch.stack(
        [
            (encoded(at[:, 0] + h * e) - encoded(at[:, 0] - h * e)) / (2 * h)
            for e in torch.eye(3, dtype=torch.float64)
        ],
        dim=1,
    )
    m = jac @ jac.T
    want = torch.stack([m[0, 0], m[1, 1], m[2, 2], 2 * m[0, 1], 2 * m[0, 2], 2 * m[1, 2]])
    torch.testing.assert_close(block[3:], want, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        block[:3] * 1e3,
        torch.tensor(displacement(at[:, 0].tolist()), dtype=torch.float64),
        rtol=1e-6,
        atol=1e-6,
    )
