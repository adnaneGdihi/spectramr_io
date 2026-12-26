"""Plane shear waves of a known modulus: ``G = density (frequency wavelength)^2`` when elastic,
``u = exp(-i k x)`` with ``k = omega sqrt(density / G)`` in general."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import elastography as mre

VOXEL, FREQUENCY, DENSITY = (2.0, 2.0, 2.0), 60.0, 1000.0
SIZE = (32, 32, 24)
DEVICES = ["cpu", "cuda"]


def device(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device(name)


def wave(g, direction, size=SIZE):
    """``exp(-i k n . r)`` of a medium of modulus ``g`` (Pa)."""
    k = 2 * np.pi * FREQUENCY * np.sqrt(DENSITY / complex(g))
    n = np.asarray(direction, float) / np.linalg.norm(direction)
    r = np.stack(np.meshgrid(*[np.arange(s) * v * 1e-3 for s, v in zip(size, VOXEL, strict=True)],
                             indexing="ij"))  # fmt: skip
    return np.exp(-1j * k * np.einsum("i,i...->...", n, r))


def inner(m):
    return m[torch.isfinite(m)]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("g", [3000.0, 4000.0 + 1200.0j])
def test_recovers_a_plane_wave(dev, g):
    u = torch.tensor(wave(g, (1, 2, 0.5)), device=device(dev))
    out = mre.invert(u, VOXEL, frequency=FREQUENCY)
    want = complex(g)
    assert abs(float(inner(out["storage"]).median()) / want.real - 1) < 0.02
    assert abs(float(inner(out["loss"]).median()) - want.imag) < 0.02 * abs(want)
    if not want.imag:  # elastic: speed = frequency * wavelength
        assert abs(float(inner(out["speed"]).median()) / np.sqrt(want.real / DENSITY) - 1) < 0.01
    assert float(inner(out["residual"]).max()) < 0.02
    assert torch.isnan(out["magnitude"][0]).all()


@pytest.mark.parametrize("dev", DEVICES)
def test_noise_error_shrinks_with_smoothing(dev):
    rng = np.random.default_rng(0)
    u = wave(3000.0, (1, 1, 0))
    u = u + 0.05 * (rng.standard_normal(u.shape) + 1j * rng.standard_normal(u.shape))
    u = torch.tensor(u, device=device(dev))
    errors = []
    for smooth in (0.0, 1.0, 1.5):
        out = mre.invert(u, VOXEL, frequency=FREQUENCY, smooth=smooth)
        errors.append(float((inner(out["magnitude"]) / 3000 - 1).abs().median()))
    print(f"median relative error at 5 % noise, smooth 0, 1, 1.5: {errors}")
    assert errors[2] < errors[1] < errors[0] and errors[1] < 0.15


@pytest.mark.parametrize("dev", DEVICES)
def test_curl_removes_a_compression_wave(dev):
    d = device(dev)
    shear = wave(3000.0, (1, 0, 0))  # polarised along y
    squeeze = wave(2.0e5, (0, 0, 1))  # polarised along z, the way it travels
    field = torch.tensor(np.stack([0 * shear, shear, squeeze]), device=d)
    q = mre.curl(field, VOXEL)
    assert float(q[0].abs().max()) < 1e-3 * float(q[2].abs().max())
    out = mre.invert(q, VOXEL, frequency=FREQUENCY)
    assert abs(float(inner(out["storage"]).median()) / 3000 - 1) < 0.02


@pytest.mark.parametrize("dev", DEVICES)
def test_highpass_removes_drift_and_keeps_the_wave(dev):
    d = device(dev)
    x = torch.arange(128, device=d) * 2.0
    drift = 3 * torch.cos(2 * torch.pi * x / 512)  # 0.002 cycles/mm
    shear = torch.cos(2 * torch.pi * x * 0.03125)
    field = (drift + shear)[:, None].expand(128, 64)
    out = mre.highpass(field, (2.0, 2.0), 0.01)
    assert float((out - shear[:, None]).abs()[8:-8].max()) < 0.05


@pytest.mark.parametrize("dev", DEVICES)
def test_harmonic_of_wrapped_offsets(dev):
    d = device(dev)
    y, x = np.meshgrid(np.arange(48), np.arange(48), indexing="ij")
    amplitude = 2.2 + 1.5 * x / 48  # past half a turn
    true = np.stack([amplitude * np.cos(2 * np.pi * t / 8 + 0.2 * y) for t in range(8)])
    wrapped = torch.tensor(np.angle(np.exp(1j * true)), dtype=torch.float32, device=d)
    u = mre.wave_harmonic(wrapped)
    want = amplitude * np.exp(0.2j * y)
    np.testing.assert_allclose(u.cpu().numpy(), want, atol=1e-4)


def test_refusals():
    with pytest.raises(ValueError, match="average"):
        mre.invert(torch.zeros(16, 16), (1.0, 1.0), frequency=60, average=4)
    with pytest.raises(ValueError, match="positive"):
        mre.invert(torch.zeros(16, 16), (1.0, 1.0), frequency=0)
    flat = mre.invert(torch.zeros(24, 24), (1.0, 1.0), frequency=60)
    assert torch.isnan(flat["magnitude"]).all()
