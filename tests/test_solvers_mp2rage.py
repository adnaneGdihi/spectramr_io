"""``t1_mp2rage`` of ``spectramr_io.solvers`` against a Bloch iteration of the sequence, planted
T1, noise and the qMRLab demo; CUDA against the host (``solver:t1_mp2rage`` of
``precision_table.rs``). The qMRLab demo's licence is unverified: it is read from the database,
never copied."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

QMRLAB = Path(DB) / "external/qmrlab_demo/extracted/mp2rage"
CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
# The demo's protocol, ms and degrees.
SEQUENCE = {
    "ti1": 800.0,
    "ti2": 2700.0,
    "tr": 6000.0,
    "tr_flash": 6.7,
    "flip1": 4.0,
    "flip2": 5.0,
    "shots_pre": 35,
    "shots_post": 72,
}


def signals(t1, efficiency=0.96, cycles=12, **q):
    """The signed signals of both blocks at their k-space centres, by iterating the magnetisation
    over whole cycles until it is steady."""
    q = {**SEQUENCE, **q}
    pre, post, trf = q["shots_pre"], q["shots_post"], q["tr_flash"]
    gaps = (
        q["ti1"] - pre * trf,
        q["ti2"] - q["ti1"] - (pre + post) * trf,
        q["tr"] - q["ti2"] - post * trf,
    )
    relax = lambda m, t: 1 + (m - 1) * np.exp(-t / t1)  # noqa: E731
    m = np.ones_like(t1)
    for _ in range(cycles):
        m = -efficiency * m
        out = []
        for gap, flip in zip(gaps[:2], (q["flip1"], q["flip2"]), strict=True):
            a = np.radians(flip)
            m = relax(m, gap)
            for n in range(pre + post):
                if n == pre:
                    out.append(np.sin(a) * m)
                m = relax(m * np.cos(a), trf)
        m = relax(m, gaps[2])
    return out


def pair(t1, m0=1000.0, noise=0.0, seed=0, **q):
    s = np.stack(signals(t1, **q)) * m0 * np.exp(0.7j)
    g = np.random.default_rng(seed)
    s = s + noise * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape))
    return s.astype(np.complex64)


def solve(x, device="cpu", noise_sigma=1e-3, **kw):
    x = torch.from_numpy(np.ascontiguousarray(x, np.complex64)).to(device)
    return solvers.solve("t1_mp2rage", x, noise_sigma=noise_sigma, **{**SEQUENCE, **kw})


def planted(h=30, w=40):
    return np.broadcast_to(np.geomspace(200, 3000, w), (h, w)).copy()


def test_planted_t1_is_recovered():
    t1 = planted()
    out = solve(pair(t1)).outputs
    assert out["valid"].all()
    np.testing.assert_allclose(out["t1"].numpy(), t1, rtol=1e-4)
    s1, s2 = signals(t1)
    np.testing.assert_allclose(out["uni"].numpy(), s1 * s2 / (s1**2 + s2**2), atol=1e-6)


@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_is_not_valid_and_signal_is(sigma):
    g = np.random.default_rng(1)
    z = g.standard_normal((2, 200, 200)) + 1j * g.standard_normal((2, 200, 200))
    out = solve(sigma * z, noise_sigma=sigma).outputs
    assert out["valid"].mean() <= 0.007
    assert out["t1"].isnan().float().mean() >= 0.99
    t1 = planted()
    out = solve(pair(t1, m0=3000 * sigma, noise=sigma), noise_sigma=sigma).outputs
    valid = out["valid"].numpy() > 0
    assert valid.mean() > 0.95
    assert np.median(np.abs(out["t1"].numpy()[valid] / t1[valid] - 1)) < 0.05


def test_zero_out_of_range_and_batch():
    a, b = pair(planted(), noise=0.5), pair(planted(), m0=200.0, noise=0.5, seed=2)
    both = solve(np.stack([a, b, 0 * a]), noise_sigma=0.5)
    one = solve(b, noise_sigma=0.5)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]
    assert not both.outputs["valid"][2].any()
    # uni = +-0.5 exactly is outside the branch.
    edge = np.full((2, 1, 2), 100.0, np.complex64)
    edge[1, 0, 1] = -100.0
    assert not solve(edge).outputs["valid"].any()


def test_real_signed_images_do_and_magnitudes_do_not():
    """The sign of the first image is the answer: without it a T1 past the null of TI1 comes back
    short and valid, which only ``needs_phase`` of the row can prevent."""
    t1 = planted()
    signed = np.stack(signals(t1)) * 1000
    np.testing.assert_allclose(solve(signed).outputs["t1"].numpy(), t1, rtol=1e-4)
    lost = solve(np.abs(signed)).outputs
    wrong = signed[0] < 0
    assert wrong.any() and (lost["valid"].numpy()[wrong] == 1).mean() > 0.9
    assert np.nanmedian(lost["t1"].numpy()[wrong] / t1[wrong]) < 0.5
    # A short T1 has recovered by TI1: these are signed images without a negative value, so the
    # values alone do not tell magnitudes from them.
    assert (signed[:, t1 < 900] > 0).all()
    assert solvers.solver_meta("t1_mp2rage")["needs_phase"] == "sign"


def test_refusals():
    x = pair(planted())
    for bad, kw in [(x[[0, 1, 1]], {}), (x, {"ti1": 100.0}), (x, {"efficiency": 1.5})]:
        with pytest.raises(ValueError, match="t1_mp2rage: needs complex images"):
            solve(bad, **kw)
    with pytest.raises(ValueError, match="noise_sigma"):
        solvers.solve("t1_mp2rage", torch.from_numpy(x), **SEQUENCE)


def test_the_qmrlab_demo():
    """qMRLab's T1 (no B1 correction) from its uniform image, a pair of images being made with that
    image's values."""
    scipy_io = pytest.importorskip("scipy.io")
    if not QMRLAB.is_dir():
        pytest.skip("needs qmrlab_demo under $SPECTRAMR_DATABASES")
    u = scipy_io.loadmat(QMRLAB / "MP2RAGE.mat")["MP2RAGE"].astype(np.float64) / 4095 - 0.5
    ref = 1000 * scipy_io.loadmat(QMRLAB / "FitResults/FitResults.mat")["T1"]
    u, ref = np.moveaxis(u, -1, 0), np.moveaxis(ref, -1, 0)
    angle = np.arcsin(2 * u) / 2
    x = 1000 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    out = solve(x).outputs
    keep = (out["valid"].numpy() > 0) & (ref > 500) & (ref < 3000) & (np.abs(u) < 0.499)
    error = np.abs(out["t1"].numpy()[keep] / ref[keep] - 1)
    print(
        f"{keep.sum()} voxels, |t1 / qMRLab - 1| median {np.median(error):.2g} max {error.max():.2g}"
    )
    assert keep.sum() > 50000
    assert np.median(error) < 5e-4 and error.max() < 2e-3


@CUDA
def test_t1_mp2rage_on_cuda_is_the_host():
    x = np.stack([pair(planted(), noise=0.5), pair(planted(), m0=200.0, noise=0.5, seed=2)])
    host = solve(x, noise_sigma=0.5).outputs
    dev = solve(x, device="cuda", noise_sigma=0.5).outputs
    for key, want in host.items():
        got = dev[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert (got - want).abs().max() <= 2e-7 * want.abs().max(), key


def test_the_branch_and_the_valid_share_are_reported():
    out = solve(pair(planted()))
    low, high = (out.info[f"t1_branch_{end}"].item() for end in ("min", "max"))
    assert 50 < low < high < 5000
    # A T1 past either end comes back inside the branch and valid: the reason to report it.
    outside = np.array([[60.0, 4800.0]])
    got = solve(pair(outside))
    t1_out = got.outputs["t1"].numpy()
    assert ((t1_out >= low) & (t1_out <= high))[got.outputs["valid"].numpy() > 0].all()
    assert out.info["valid_share"].item() == pytest.approx(out.outputs["valid"].mean().item())
