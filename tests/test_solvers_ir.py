"""``t1_ir`` with a fixed inversion efficiency: planted truth, SciPy, noise, refusals, CUDA."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

TI = np.array([50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0])
OSI = Path(DB) / "external/osi2one_qmri/extracted/2026-02-17-151046-t1_mapping_ir_se"
cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def signal(t1, m0=1.0, eff=1.0, tr=np.inf, ti=TI):
    t1 = np.asarray(t1, dtype=np.float64)
    g = 1 - 2 * eff * np.exp(-ti.reshape((-1,) + (1,) * t1.ndim) / t1)
    return m0 * (g + (2 * eff - 1) * np.exp(-tr / t1))


def simulated(t1, eff, tr, ti=TI, cycles=40):
    """``Mz`` at ``TI`` in the steady state of inversion, a readout that leaves 0, recovery."""
    out = []
    for t in ti:
        mz = np.ones_like(t1)
        for _ in range(cycles):
            read = 1 + ((1 - 2 * eff) * mz - 1) * np.exp(-t / t1)
            mz = 1 - np.exp(-(tr - t) / t1)
        out.append(read)
    return np.stack(out)


def solve(y, ti=TI, device="cpu", **kw):
    y = torch.as_tensor(np.asarray(y), dtype=torch.complex64, device=device)
    ti = torch.tensor(ti, dtype=torch.float32, device=device)
    kw = {"data": "magnitude", "inversion_efficiency": 1.0, **kw}
    return solvers.solve("t1_ir", y, arrays={"ti": ti}, **kw).outputs


@pytest.mark.parametrize("tr", [None, 1250.0])
@pytest.mark.parametrize("eff", [1.0, 0.92])
@pytest.mark.parametrize("data", ["magnitude", "complex"])
def test_planted_values_are_recovered(data, eff, tr):
    g = np.random.default_rng(0)
    t1 = g.uniform(40, 800, (8, 9))
    m0 = g.uniform(0.5, 2, (8, 9))
    if data == "complex":
        m0 = m0 * np.exp(1j * g.uniform(-3, 3, (8, 9)))
    top = 1 + (2 * eff - 1) * np.exp(-(np.inf if tr is None else tr) / t1)
    y = signal(t1, m0, eff, np.inf if tr is None else tr)
    out = solve(np.abs(y) if data == "magnitude" else y, data=data, tr=tr, inversion_efficiency=eff)
    assert out["valid"].all()
    np.testing.assert_allclose(out["t1"].numpy(), t1, rtol=1e-4)
    want = np.abs(m0) if data == "magnitude" else m0
    np.testing.assert_allclose(out["a"].numpy(), want * top, rtol=1e-4)
    np.testing.assert_allclose(out["b"].numpy(), -2 * eff * want, rtol=1e-4)
    assert (out["inversion_efficiency"].numpy() == np.float32(eff)).all()


@pytest.mark.parametrize("tr", [600.0, 1250.0])
@pytest.mark.parametrize("eff", [1.0, 0.9, 0.8])
def test_a_simulated_steady_state_is_inverted(eff, tr):
    t1 = np.array([[100.0, 200.0, 300.0, 400.0]])
    out = solve(np.abs(simulated(t1, eff, tr)), tr=tr, inversion_efficiency=eff)
    assert out["valid"].all()
    np.testing.assert_allclose(out["t1"].numpy(), t1, rtol=1e-4)
    top = 1 + (2 * eff - 1) * np.exp(-tr / t1)
    np.testing.assert_allclose(out["a"].numpy().real, top, rtol=1e-4)


def test_noisy_magnitudes_are_scipy_least_squares():
    optimize = pytest.importorskip("scipy.optimize")
    g = np.random.default_rng(1)
    t1 = g.uniform(60, 450, 40)
    y = signal(t1) + 0.02 * (g.standard_normal((7, 40)) + 1j * g.standard_normal((7, 40)))
    y = np.abs(y).astype(np.float32).astype(np.float64)
    out = solve(y.reshape(7, 5, 8), tr=None)
    assert out["valid"].all()
    worst = 0.0
    for v, got in enumerate(out["t1"].numpy().ravel()):
        fits = [
            optimize.least_squares(
                lambda c, v=v: c[0] * np.abs(1 - 2 * np.exp(-TI / c[1])) - y[:, v],
                [1.0, start],
                xtol=1e-12,
                ftol=1e-12,
            )
            for start in (80.0, 250.0, 500.0)
        ]
        worst = max(worst, abs(got / min(fits, key=lambda f: f.cost).x[1] - 1))
    print(f"t1_ir fixed efficiency vs scipy: {worst:.2e}")
    assert worst <= 1e-4


def test_noise_and_empty_voxels_are_not_valid():
    g = np.random.default_rng(2)
    noise = 0.01 * (g.standard_normal((7, 100, 100)) + 1j * g.standard_normal((7, 100, 100)))
    out = solve(np.abs(noise))
    share = float(out["valid"].mean())
    print(f"noise voxels valid: {share:.4f}")
    assert share < 0.02
    empty = solve(np.zeros((7, 2, 2)))
    assert not empty["valid"].any() and empty["t1"].isnan().all()


def test_three_points_are_enough_and_an_item_stands_alone():
    ti = TI[[0, 3, 6]]
    y = np.abs(signal([[[90.0, 300.0]], [[150.0, 60.0]]], ti=ti)).transpose(1, 0, 2, 3)
    out = solve(y, ti=ti)
    np.testing.assert_allclose(out["t1"].numpy().ravel(), [90, 300, 150, 60], rtol=1e-4)
    for item in (0, 1):
        assert torch.equal(solve(y[item], ti=ti)["t1"], out["t1"][item])


@pytest.mark.parametrize(
    "kw",
    [
        {"inversion_efficiency": 1.5},
        {"inversion_efficiency": 0.0},
        {"inversion_efficiency": None, "tr": 1000.0},
        {"look_locker": True},
        {"tr": -1.0},
    ],
)
def test_bad_options_are_refused(kw):
    with pytest.raises(ValueError):
        solve(np.ones((7, 2, 2)), **kw)


@pytest.mark.skipif(not OSI.is_dir(), reason="OSI2ONE phantom not downloaded")
def test_the_phantom_fit_agrees_with_its_shipped_dictionary_match():
    # The map is a match of the same model in 0.45 ms steps: agreement, not accuracy.
    nib = pytest.importorskip("nibabel")
    y = np.asarray(nib.load(OSI / "image_mag.nii").dataobj, dtype=np.float32)
    want = np.asarray(nib.load(OSI / "t1_map.nii").dataobj, dtype=np.float64)[..., 0]
    want = want.T[::-1]  # the shipped map is stored a quarter turn from the image
    out = solve(y.transpose(2, 0, 1))
    got = out["t1"].numpy()
    inside = (want > 55) & (want < 495) & (y.max(-1) > 0.2 * y.max())
    valid = inside & (out["valid"].numpy() > 0)
    error = np.median(np.abs(got - want)[valid])
    free = solve(y.transpose(2, 0, 1), inversion_efficiency=None)
    both = inside & (free["valid"].numpy() > 0)
    print(
        f"OSI2ONE: fixed eff {error:.2f} ms, valid {valid.sum()}/{inside.sum()}; free eff "
        f"{np.median(np.abs(free['t1'].numpy() - want)[both]):.2f} ms, valid {both.sum()}"
    )
    # Voxels on a vial's rim mix two recoveries and fail the F test.
    assert valid.sum() > 0.85 * inside.sum()
    assert error < 1.0


@cuda
@pytest.mark.parametrize("data", ["magnitude", "complex"])
def test_the_device_is_the_host(data):
    g = np.random.default_rng(3)
    y = signal(g.uniform(40, 800, (31, 33)), tr=1500.0)
    y = y + 0.01 * (g.standard_normal(y.shape) + 1j * g.standard_normal(y.shape))
    y = np.abs(y) if data == "magnitude" else y
    kw = {"data": data, "tr": 1500.0}
    host, device = solve(y, **kw), solve(y, device="cuda", **kw)
    assert torch.equal(host["valid"], device["valid"].cpu())
    ok = host["valid"] > 0
    torch.testing.assert_close(device["t1"].cpu()[ok], host["t1"][ok], rtol=1e-4, atol=0)
