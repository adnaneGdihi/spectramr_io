"""``sake`` against a float64 NumPy Cadzow iteration, on both devices."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _lowrank_problems import bart, hankel, sake
from _solver_problems import fft2c, line_mask, m4raw, rel
from spectramr_io import gpu, solvers

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() and gpu.available()),
            reason="needs a CUDA device and a --features cuda wheel",
        ),
    ),
]
H, W = 28, 22


def phantom(coils, h=H, w=W, seed=0, noise=1e-3):
    """Multi-coil k-space of a disc seen by smooth complex sensitivities."""
    g = torch.Generator().manual_seed(seed)
    r = torch.linspace(-1, 1, h, dtype=torch.float64)[:, None]
    c = torch.linspace(-1, 1, w, dtype=torch.float64)[None, :]
    disc = ((r - 0.1) ** 2 / 0.5 + (c + 0.15) ** 2 / 0.3 < 1).to(torch.complex128)
    angle = 2 * torch.pi * torch.arange(coils, dtype=torch.float64) / coils
    maps = torch.stack(
        [torch.exp(-((r - a.cos()) ** 2 + (c - a.sin()) ** 2) / 3 + 1j * a * r * c) for a in angle]
    )
    k = fft2c(maps * disc).to(torch.complex64)
    return k + noise * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)


def run(y, mask, device, **kw):
    return solvers.solve("sake", y.to(device), mask=mask.to(device), **kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("keep", [{"rank": 14}, {"threshold": 0.03}], ids=str)
@pytest.mark.parametrize("eigen", ["auto", "full"])
def test_matches_the_float64_iteration(device, keep, eigen):
    y = torch.stack([phantom(3, seed=1), 7 * phantom(3, seed=2)])
    mask = torch.stack([line_mask(W, 2, 4, seed=s).expand(H, W) for s in (1, 2)])
    r = run(y, mask, device, kernel=4, max_iter=15, eigen=eigen, **keep)
    for i in range(2):
        x, data, tail = sake(y[i], mask[i], 4, 15, **keep)
        assert rel(r.outputs["kspace"][i].cpu(), x) <= 2e-5
        assert abs(r.info["data_residual"][i].item() - data) <= 1e-4 * data + 1e-7
        assert abs(r.info["tail_energy"][i].item() - tail) <= 1e-4 * tail + 1e-9
    assert r.status() == ["max_iter"] * 2
    assert r.info["iterations"].tolist() == [15, 15]
    full = r.info["full_eigh_steps"].tolist()
    if eigen == "full" or "threshold" in keep:
        assert full == [15, 15]
    else:
        assert max(full) < 15


@pytest.mark.parametrize("device", DEVICES)
def test_subspace_and_full_paths_agree_over_a_run(device):
    y = torch.stack([phantom(8, 48, 40, seed=3, noise=3e-3)])
    mask = line_mask(40, 2, 6, seed=3).expand(48, 40)
    kw = {"rank": 40, "kernel": 5, "max_iter": 50}
    auto = run(y, mask, device, **kw)
    exact = run(y, mask, device, eigen="full", **kw)
    print(f"full eigh in {auto.info['full_eigh_steps'].item():.0f} of 50 iterations")
    print(f"subspace tried in {auto.info['subspace_steps'].item():.0f}")
    assert exact.info["subspace_steps"].item() == 0
    assert rel(auto.outputs["kspace"].cpu(), exact.outputs["kspace"].cpu()) <= 1e-4


def tones(amplitudes, side=5, repeats=3):
    """One coil whose Hankel matrix has singular values proportional to ``amplitudes``: tones
    orthogonal over the window and over the window positions."""
    n = side * repeats + side - 1
    t = np.arange(n)
    freq = [(a, b) for a in range(side) for b in range(side)][: len(amplitudes)]
    y = sum(
        s * np.exp(2j * np.pi * (a * t[:, None] + b * t[None, :]) / side)
        for s, (a, b) in zip(amplitudes, freq, strict=True)
    )
    return torch.from_numpy(y[None].astype(np.complex64))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("split", [1e-3, 1e-5])
def test_two_nearly_equal_values_at_the_cut_give_the_full_result(device, split):
    y = tones([1.0, 0.8, 0.6, 0.5 * (1 + split), 0.5, 0.05, 0.04])
    mask = torch.ones(y.shape[-2:])
    mask[::3, 1::4] = 0
    s = np.linalg.svd(hankel(y.numpy(), 5), compute_uv=False)
    assert abs(s[3] / s[4] - 1 - split) <= 0.1 * split
    kw = {"rank": 4, "kernel": 5, "max_iter": 8}
    auto = run(y, mask, device, **kw)
    exact = run(y, mask, device, eigen="full", **kw)
    assert rel(auto.outputs["kspace"].cpu(), exact.outputs["kspace"].cpu()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_it_recovers_twofold_undersampling(device):
    y = phantom(8, 64, 64, noise=1e-4)
    mask = line_mask(64, 2, 4, seed=1).expand(64, 64)
    r = run(y[None], mask, device, rank=30, kernel=5, max_iter=60)
    assert rel(r.outputs["kspace"][0].cpu(), y) < 0.6 * rel(y * mask, y)


@pytest.mark.parametrize("device", DEVICES)
def test_a_non_finite_iterate_is_reported(device):
    # Finite data near the largest float32: y - z overflows in the first iteration.
    y = phantom(2)
    big = torch.view_as_complex((torch.view_as_real(y).sign() * 3.3e38).contiguous())
    mask = line_mask(W, 2, 4, seed=1).expand(H, W)
    r = run(torch.stack([y, big]), mask, device, rank=8, kernel=4, max_iter=3)
    assert not torch.isfinite(r.outputs["kspace"][1]).all()
    assert r.status() == ["max_iter", "nonfinite"]
    for name in ("residual", "data_residual"):
        assert torch.isfinite(r.info[name]).tolist() == [True, False]


def test_one_iteration_matches_bart_on_the_unmeasured_samples():
    # One `bart sake` iteration is the projection of the zero-filled data; its later ones add
    # momentum, so they are another iteration.
    y = m4raw()[0][0]
    mask = line_mask(256, 2, 24, seed=2).expand(256, 256)
    zero_filled = (y * mask).numpy().transpose(1, 2, 0)[:, :, None]
    want = torch.from_numpy(bart(f"sake -i 1 -s {49.5 / 144}", zero_filled)[:, :, 0].copy())
    got = run(y[None], mask, "cpu", rank=50, max_iter=1).outputs["kspace"][0]
    err = rel(got * (1 - mask), want.permute(2, 0, 1) * (1 - mask))
    print(f"against bart sake: {err:.2e}")
    assert err <= 1e-4


def rss(k):
    return fft2c(k, inverse=True).abs().square().sum(0).sqrt()


@pytest.mark.parametrize("device", DEVICES)
def test_m4raw_twofold(device):
    # With 4 coils and no calibration lines R = 2 recovers little (0.49 zero filled, 0.47 sake in
    # the float64 reference), so the centre is sampled.
    y = m4raw()[0][0]
    mask = line_mask(y.shape[-1], 2, 24, seed=2).expand(y.shape[-2:])
    r = run(y[None], mask, device, rank=50, max_iter=30)
    got = r.outputs["kspace"][0].cpu()
    before, after = rel(rss(y * mask), rss(y)), rel(rss(got), rss(y))
    print(f"RSS error {before:.3f} zero filled, {after:.3f} sake")
    assert after < 0.92 * before
    if device == "cpu":
        # No gap at the cut here: three failed checks and the subspace is not tried again.
        assert r.info["subspace_steps"].item() <= 3
    else:
        exact = run(y[None], mask, device, rank=50, max_iter=30, eigen="full")
        assert rel(got, exact.outputs["kspace"][0].cpu()) <= 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_the_result_does_not_depend_on_the_data_scale(device, scale):
    y = phantom(3)[None]
    mask = line_mask(W, 2, 4).expand(H, W)
    a = run(y, mask, device, rank=10, kernel=4, max_iter=10)
    b = run(y * scale, mask, device, rank=10, kernel=4, max_iter=10)
    assert rel(b.outputs["kspace"].cpu() / scale, a.outputs["kspace"].cpu()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_an_item_does_not_depend_on_its_batch(device):
    y = torch.stack([phantom(3, seed=s) for s in (1, 2, 3)])
    y[2] = 0
    mask = line_mask(W, 2, 4).expand(H, W)
    kw = {"rank": 10, "kernel": 4, "max_iter": 10}
    batch = run(y, mask, device, **kw)
    one = run(y[1:2], mask, device, **kw)
    assert torch.equal(batch.outputs["kspace"][1], one.outputs["kspace"][0])
    keys = ("residual", "data_residual", "tail_energy", "full_eigh_steps", "subspace_steps")
    for key in keys:
        assert torch.equal(batch.info[key][1], one.info[key][0]), key
    assert batch.status() == ["max_iter", "max_iter", "no_signal"]
    assert not batch.outputs["kspace"][2].any()


@pytest.mark.parametrize(
    "kw,match",
    [
        ({}, "exactly one of rank and threshold"),
        ({"rank": 3, "threshold": 0.1}, "exactly one of rank and threshold"),
        ({"threshold": 1.0}, "fraction of the largest"),
        ({"rank": 48}, "keeps every singular vector"),
        ({"rank": 3, "kernel": 23}, "does not fit"),
        ({"rank": 3, "eigen": "lanczos"}, "eigen"),
    ],
)
def test_refusals(kw, match):
    y = phantom(3)[None]
    with pytest.raises(ValueError, match=match):
        solvers.solve("sake", y, mask=torch.ones(H, W), kernel=kw.pop("kernel", 4), **kw)
