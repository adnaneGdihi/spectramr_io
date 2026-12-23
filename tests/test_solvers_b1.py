"""``b1_dam`` and ``b1_afi`` of ``spectramr_io.solvers``: planted fields, the AFI steady state,
noise in both directions and the qMRLab demo results; CUDA against the host (``solver:b1_dam``,
``solver:b1_afi`` of ``precision_table.rs``). The qMRLab demo's licence is unverified: it is read
from the database, never copied."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

QMRLAB = Path(DB) / "external/qmrlab_demo/extracted"
CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
METHODS = {"b1_dam": {}, "b1_afi": {"tr1": 20.0, "tr2": 100.0}}


def images(method, b1, m0=1000.0, noise=0.0, seed=0, nominal=60.0):
    """Magnitude images ``(2, H, W)`` of the closed form at ``alpha = b1 * nominal``."""
    a = np.radians(nominal * b1)
    if method == "b1_dam":
        pair = m0 * np.sin(a), m0 * np.sin(2 * a)
    else:
        n = 5.0
        pair = m0 * np.ones_like(a), m0 * (1 + n * np.cos(a)) / (n + np.cos(a))
    g = np.random.default_rng(seed)
    z = np.abs(np.stack(pair))
    z = z + noise * (g.standard_normal(z.shape) + 1j * g.standard_normal(z.shape))
    return np.abs(z).astype(np.float32)


def solve(method, x, device="cpu", noise_sigma=1.0, **kw):
    kw = {"flip_angle": 60.0, **METHODS[method], **kw}
    x = torch.from_numpy(np.ascontiguousarray(x, np.complex64)).to(device)
    return solvers.solve(method, x, noise_sigma=noise_sigma, **kw)


def field(h=40, w=50):
    return np.broadcast_to(np.linspace(0.5, 1.4, w), (h, w)).copy()


@pytest.mark.parametrize("method", METHODS)
def test_a_planted_field_is_recovered(method):
    b1 = field()
    out = solve(method, images(method, b1)).outputs
    assert out["valid"].all()
    np.testing.assert_allclose(out["b1"].numpy(), b1, rtol=1e-4)
    np.testing.assert_allclose(out["flip_angle"].numpy(), 60 * b1, rtol=1e-4)


def test_afi_recovers_the_exact_steady_state_for_short_tr():
    """The spoiled two-TR steady state (Yarnykh, eqs. 1-2) at TR << T1."""
    b1, t1, tr1, tr2 = field(), 1000.0, 2.0, 10.0
    a = np.radians(60 * b1)
    c, e1, e2 = np.cos(a), np.exp(-tr1 / t1), np.exp(-tr2 / t1)
    d = 1 - e1 * e2 * c**2
    s1 = np.sin(a) * (1 - e2 + (1 - e1) * e2 * c) / d
    s2 = np.sin(a) * (1 - e1 + (1 - e2) * e1 * c) / d
    x = 1e4 * np.stack([s1, s2])
    got = solve("b1_afi", x, tr1=tr1, tr2=tr2, noise_sigma=1e-3).outputs["b1"].numpy()
    np.testing.assert_allclose(got, b1, rtol=1e-2)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_is_not_valid_and_signal_is(method, sigma):
    g = np.random.default_rng(1)
    z = g.standard_normal((2, 200, 200)) + 1j * g.standard_normal((2, 200, 200))
    out = solve(method, np.abs(sigma * z), noise_sigma=sigma).outputs
    assert out["valid"].mean() <= 0.005
    assert out["b1"].isnan().float().mean() >= 0.995
    b1 = field()
    x = images(method, b1, m0=100 * sigma, noise=sigma)
    out = solve(method, x, noise_sigma=sigma).outputs
    valid = out["valid"].numpy() > 0
    assert valid.mean() > 0.99
    assert abs(np.median(out["b1"].numpy()[valid] - b1[valid])) < 0.01


@pytest.mark.parametrize("method", METHODS)
def test_out_of_range_zero_and_batch(method):
    bad = np.zeros((2, 1, 3), np.float32)
    bad[:, 0, 1] = 100.0, 300.0
    bad[:, 0, 2] = 0.0, 50.0
    out = solve(method, bad)
    assert not out.outputs["valid"].any() and out.outputs["b1"].isnan().all()
    a = images(method, field(), noise=5.0)
    b = images(method, field(), m0=30.0, noise=5.0, seed=2)
    both = solve(method, np.stack([a, b, 0 * a]))
    one = solve(method, b)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]


@pytest.mark.parametrize("method", METHODS)
def test_refusals(method):
    x = images(method, field())
    with pytest.raises(ValueError, match=f"{method}: needs an image series"):
        solve(method, x[[0, 1, 1]])
    with pytest.raises(ValueError, match=f"{method}: needs an image series"):
        solve(method, x, flip_angle=200.0)
    with pytest.raises(ValueError, match="noise_sigma"):
        solvers.solve(
            method,
            torch.from_numpy(x.astype(np.complex64)),
            flip_angle=60.0,
            **METHODS[method],
        )
    with pytest.raises(ValueError, match="noise_sigma"):
        solve(method, x, noise_sigma=0.0)
    if method == "b1_afi":
        with pytest.raises(ValueError, match="tr2 > tr1"):
            solve(method, x, tr1=100.0, tr2=20.0)


@pytest.mark.parametrize("method", METHODS)
def test_the_qmrlab_demo(method):
    """qMRLab's unfiltered map (``|acos(...)| / nominal``) wherever this one is valid."""
    nib = pytest.importorskip("nibabel")
    folder = QMRLAB / method
    if not folder.is_dir():
        pytest.skip("needs qmrlab_demo under $SPECTRAMR_DATABASES")
    load = lambda name: np.asarray(nib.load(folder / name).dataobj, np.float64)  # noqa: E731
    if method == "b1_dam":
        x = np.stack([load("SFalpha.nii.gz"), load("SF2alpha.nii.gz")])
        ref, sigma, extra = load("FitResults/B1map.nii.gz"), 50.0, {}
    else:
        x = np.stack([load("AFIData1.nii.gz"), load("AFIData2.nii.gz")])
        x, ref = np.moveaxis(x, -1, 0), np.moveaxis(load("FitResults/B1map_raw.nii.gz"), -1, 0)
        sigma, extra = 5.0, {"tr1": 20.0, "tr2": 100.0}
    out = solve(method, x, noise_sigma=sigma, **extra).outputs
    valid = out["valid"].numpy() > 0
    error = np.abs(out["b1"].numpy()[valid] - ref[valid])
    print(f"{method}: {valid.sum()} of {valid.size} valid, max |b1 - qMRLab| {error.max():.3g}")
    assert valid.mean() > 0.2
    assert error.max() < 1e-4


@CUDA
@pytest.mark.parametrize("method", METHODS)
def test_on_cuda_is_the_host(method):
    x = np.stack([images(method, field(), noise=5.0), images(method, field(), m0=20.0, noise=5.0)])
    host, dev = solve(method, x).outputs, solve(method, x, device="cuda").outputs
    for key, want in host.items():
        got = dev[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert (got - want).abs().max() <= 2e-7 * want.abs().max(), key


@pytest.mark.parametrize("method", METHODS)
def test_an_angle_past_the_branch_is_not_valid_from_complex_images(method):
    nominal = 60.0
    angles = np.array([40.0, 85.0, 95.0, 108.0, 130.0, 160.0])
    a = np.radians(angles)
    if method == "b1_dam":
        pair, limit = (np.sin(a), np.sin(2 * a)), 90.0
    else:
        n = 5.0
        pair, limit = (np.ones_like(a), (1 + n * np.cos(a)) / (n + np.cos(a))), 101.54
    z = 1000 * np.stack(pair)[:, None] * np.exp(0.8j)
    out = solve(method, z, flip_angle=nominal).outputs
    inside = angles < limit
    assert out["valid"].numpy().ravel().tolist() == inside.astype(float).tolist()
    np.testing.assert_allclose(out["flip_angle"].numpy().ravel()[inside], angles[inside], rtol=1e-4)
    assert out["flip_angle"].numpy().ravel()[~inside].size and out["b1"].isnan().any()
    # Magnitudes cannot show the fold: the folded angle comes back.
    folded = solve(method, np.abs(z), flip_angle=nominal).outputs
    assert folded["valid"].all()
    assert (folded["flip_angle"].numpy().ravel()[~inside] < limit).all()


def test_the_share_of_valid_voxels_is_reported():
    x = images("b1_dam", field())
    x[:, :10] = 0
    out = solve("b1_dam", x)
    assert out.info["valid_share"].item() == pytest.approx(0.75)
    none = solve("b1_dam", np.zeros_like(x))
    assert none.info["valid_share"].item() == 0


def test_afi_refuses_a_nominal_angle_past_its_branch():
    with pytest.raises(ValueError, match="flip_angle"):
        solve("b1_afi", np.ones((2, 2, 2)), flip_angle=110.0)


@CUDA
@pytest.mark.parametrize("method", METHODS)
def test_the_branch_test_on_cuda_is_the_host(method):
    g = np.random.default_rng(4)
    z = g.standard_normal((2, 40, 50)) + 1j * g.standard_normal((2, 40, 50))
    host = solve(method, 30 * z).outputs["valid"]
    assert torch.equal(solve(method, 30 * z, device="cuda").outputs["valid"].cpu(), host)
