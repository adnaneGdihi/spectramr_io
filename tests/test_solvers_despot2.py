"""``solver:despot2``: a Bloch iteration of balanced SSFP, NumPy's line fit, noise, refusals, CUDA."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

TR = 6.0
ANGLES = np.array([10.0, 20.0, 35.0, 50.0, 65.0])
cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def steady(t1, t2, degrees, m0=1.0):
    """The on-resonance steady state, ``(A, ...)``."""
    a = np.radians(degrees).reshape((-1,) + (1,) * np.ndim(t1))
    e1, e2 = np.exp(-TR / np.asarray(t1)), np.exp(-TR / np.asarray(t2))
    return m0 * np.sin(a) * (1 - e1) / (1 - e1 * e2 - (e1 - e2) * np.cos(a))


def bloch(t1, t2, degrees, pulses=2000):
    """``|M_xy|`` after the last pulse of a phase-alternated train."""
    e1, e2 = np.exp(-TR / t1), np.exp(-TR / t2)
    m = np.array([0.0, 0.0, 1.0])
    for k in range(pulses):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees)) * (-1) ** k
        m = np.array([m[0], c * m[1] + s * m[2], -s * m[1] + c * m[2]])
        out = np.hypot(m[0], m[1])
        m = np.array([m[0] * e2, m[1] * e2, 1 + (m[2] - 1) * e1])
    return out


def solve(y, t1, device="cpu", angles=ANGLES, b1=None, **kw):
    y = torch.as_tensor(np.asarray(y), dtype=torch.complex64, device=device)

    def real(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    arrays = {"flip_angle": real(angles), "t1": real(t1)}
    if b1 is not None:
        arrays["b1"] = real(b1)
    kw = {"tr": TR, "noise_sigma": 1e-3, **kw}
    return solvers.solve("despot2", y, arrays=arrays, **kw).outputs


def test_a_bloch_iteration_is_inverted():
    tissue = [(800.0, 60.0), (300.0, 40.0), (1500.0, 120.0)]
    y = np.array([[[bloch(t1, t2, a) for t1, t2 in tissue]] for a in ANGLES])
    out = solve(y, np.array([[t1 for t1, _ in tissue]]))
    assert out["valid"].all()
    np.testing.assert_allclose(out["t2"].numpy()[0], [t2 for _, t2 in tissue], rtol=1e-4)
    np.testing.assert_allclose(out["m0"].numpy()[0], 1.0, rtol=1e-4)


def test_noisy_series_with_a_b1_map_are_numpy_polyfit():
    g = np.random.default_rng(0)
    shape = (6, 7)
    t1, t2 = g.uniform(300, 1500, shape), g.uniform(30, 150, shape)
    b1 = g.uniform(0.8, 1.2, shape)
    a = np.radians(ANGLES)[:, None, None] * b1
    e1, e2 = np.exp(-TR / t1), np.exp(-TR / t2)
    y = np.sin(a) * (1 - e1) / (1 - e1 * e2 - (e1 - e2) * np.cos(a))
    y = np.abs(y + 1e-3 * (g.standard_normal(y.shape) + 1j * g.standard_normal(y.shape)))
    y = y.astype(np.float32).astype(np.float64)
    out = solve(y, t1, b1=b1)
    assert out["valid"].all()
    t1f, b1f = t1.astype(np.float32).astype(np.float64), b1.astype(np.float32).astype(np.float64)
    angles = np.radians(ANGLES.astype(np.float32).astype(np.float64))
    for i, j in np.ndindex(shape):
        a = b1f[i, j] * angles
        m, _ = np.polyfit(y[:, i, j] / np.tan(a), y[:, i, j] / np.sin(a), 1)
        e1 = np.exp(-TR / t1f[i, j])
        want = -TR / np.log((e1 - m) / (1 - m * e1))
        assert float(out["t2"][i, j]) == pytest.approx(want, rel=1e-5)


def test_noise_and_bad_maps_are_not_valid():
    g = np.random.default_rng(1)
    noise = 0.01 * (g.standard_normal((2, 100, 100)) + 1j * g.standard_normal((2, 100, 100)))
    out = solve(np.abs(noise), np.full((100, 100), 800.0), angles=[20.0, 50.0], noise_sigma=0.01)
    share = float(out["valid"].mean())
    print(f"noise voxels valid with 2 angles: {share:.4f}")
    assert share < 0.01
    y = steady(np.full(3, 800.0), 60.0, ANGLES).reshape(5, 1, 3)
    out = solve(y, np.array([[0.0, -5.0, 800.0]]))
    assert out["valid"].tolist() == [[0, 0, 1]]
    assert out["t2"][0, :2].isnan().all()
    with pytest.raises(ValueError, match="t1"):
        solve(y, np.array([[np.nan, 800.0, 800.0]]))
    empty = solve(np.zeros((5, 2, 2)), np.full((2, 2), 800.0))
    assert not empty["valid"].any()


def test_an_item_stands_alone():
    g = np.random.default_rng(2)
    t1 = g.uniform(300, 1500, (3, 5, 4))
    y = steady(t1, g.uniform(30, 150, t1.shape), ANGLES).transpose(1, 0, 2, 3)
    out = solve(y, t1)
    assert out["valid"].all()
    for item in range(3):
        assert torch.equal(solve(y[item], t1[item])["t2"], out["t2"][item])


@pytest.mark.parametrize(
    "bad",
    [
        {"angles": [10.0, 200.0, 30.0, 40.0, 50.0]},
        {"angles": [10.0] * 5},
        {"angles": [10.0, 20.0]},
        {"t2_min": 10.0, "t2_max": 5.0},
        {"significance": 1.0},
        {"tr": 0.0},
    ],
)
def test_bad_inputs_are_refused(bad):
    with pytest.raises(ValueError):
        solve(np.ones((5, 2, 2)), np.full((2, 2), 800.0), **bad)


def test_a_t1_map_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="t1"):
        solve(np.ones((5, 2, 2)), np.full((3, 3), 800.0))


@cuda
def test_the_device_is_the_host():
    g = np.random.default_rng(3)
    t1 = g.uniform(300, 1500, (2, 33, 41))
    b1 = g.uniform(0.8, 1.2, (33, 41))
    y = steady(t1, g.uniform(30, 150, t1.shape), ANGLES).transpose(1, 0, 2, 3)
    y = np.abs(y + 1e-3 * g.standard_normal(y.shape))
    host, device = solve(y, t1, b1=b1), solve(y, t1, device="cuda", b1=b1)
    assert torch.equal(host["valid"], device["valid"].cpu())
    ok = host["valid"] > 0
    for name in ("t2", "m0"):
        torch.testing.assert_close(device[name].cpu()[ok], host[name][ok], rtol=1e-6, atol=0)


def test_the_share_of_valid_voxels_is_reported():
    y = steady(np.full(4, 800.0), 60.0, ANGLES).reshape(5, 1, 4)
    y = torch.as_tensor(y, dtype=torch.complex64)
    arrays = {
        "flip_angle": torch.as_tensor(ANGLES, dtype=torch.float32),
        "t1": torch.tensor([[0.0, 800.0, 800.0, 800.0]]),
    }
    out = solvers.solve("despot2", y, arrays=arrays, tr=TR, noise_sigma=1e-3)
    assert out.info["valid_share"].item() == 0.75


def test_impossible_angles_and_t2_above_t1_are_not_valid():
    t1, t2 = np.full(2, 800.0), np.array([60.0, 1200.0])
    out = solve(steady(t1, t2, ANGLES).reshape(5, 1, 2), t1.reshape(1, 2))
    assert out["valid"].tolist() == [[1, 0]]
    # 65 degrees at b1 = 2.8 is past 180.
    b1 = np.array([[1.0, 2.8]])
    y = steady(t1, np.full(2, 60.0), ANGLES).reshape(5, 1, 2)
    assert solve(y, t1.reshape(1, 2), b1=b1)["valid"].tolist() == [[1, 0]]
