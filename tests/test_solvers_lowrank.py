"""The low-rank and multi-frame solvers on the host: singular value thresholding against numpy's
SVD in double precision, and BART on real M4Raw repetitions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _lowrank_problems import (
    bart,
    block_svt,
    full,
    l_plus_s,
    repetitions,
    series,
    subspace,
    svt,
    temporal_soft,
    to_bart,
)
from _solver_problems import fft2c, line_mask, rel, synthetic
from spectramr_io import solvers

ONE_PROX = {"lambda_scale": "absolute", "max_iter": 1, "tol": 0.0}
SPECTRA = {
    "distinct": [5.0, 2.0, 1.0, 0.3],
    "rank_deficient": [4.0, 1.5, 0.0, 0.0],
    "repeated": [2.0, 2.0, 2.0, 0.5],
    "zero": [0.0, 0.0, 0.0, 0.0],
}


@pytest.mark.parametrize("spectrum", SPECTRA)
@pytest.mark.parametrize("t", [0.0, 0.7, 2.5])
def test_one_step_on_full_data_is_numpys_singular_value_thresholding(spectrum, t):
    x = series(SPECTRA[spectrum])
    k, mask = full(x)
    r = solvers.solve("nuclear", k, mask=mask, lam=t, **ONE_PROX)
    want, norm = svt(x, t)
    assert (r.image - want).abs().max() < 2e-6
    data = 0.5 * float((want - x).abs().square().sum())
    assert float(r.info["objective"]) == pytest.approx(data + t * norm, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("block", [4, 5, 64])
def test_llr_with_a_fixed_shift_thresholds_each_block(block):
    """5 does not divide 16 x 12: the last tile of an axis is the remainder."""
    x = series([5.0, 2.0, 1.0])
    k, mask = full(x)
    r = solvers.solve("llr", k, mask=mask, lam=0.2, block=block, shift="fixed", **ONE_PROX)
    want, norm = block_svt(x, 0.2, block)
    assert (r.image - want).abs().max() < 2e-6
    data = 0.5 * float((want - x).abs().square().sum())
    assert float(r.info["objective"]) == pytest.approx(data + 0.2 * norm, rel=1e-5)


def test_llr_random_shifts_are_the_seeds_and_move_the_tiles():
    x = series([5.0, 2.0, 1.0])
    k, mask = full(x)
    kw = {"mask": mask, "lam": 0.2, "block": 4, **ONE_PROX}
    a, b, c = (solvers.solve("llr", k, seed=s, **kw).image for s in (3, 3, 2**62 + 1))
    fixed = solvers.solve("llr", k, shift="fixed", **kw).image
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, fixed)
    # One of the sixteen tilings of a periodic roll of the image.
    rolls = [
        block_svt(x.roll((-i, -j), (1, 2)), 0.2, 4)[0].roll((i, j), (1, 2))
        for i in range(4)
        for j in range(4)
    ]
    assert min((a - w).abs().max() for w in rolls) < 2e-6


@pytest.mark.parametrize("frames", [2, 7, 32])
def test_temporal_fft_on_full_data_soft_thresholds_the_dft_along_frames(frames):
    x = series([3.0, 1.0]) if frames == 2 else series(np.linspace(3, 0.1, frames))
    k, mask = full(x)
    r = solvers.solve("temporal_fft", k, mask=mask, lam=0.05, **ONE_PROX)
    want, norm = temporal_soft(x.numpy(), 0.05)
    assert (r.image - torch.from_numpy(want)).abs().max() < 2e-6
    data = 0.5 * np.abs(want - x.numpy()).__pow__(2).sum()
    assert float(r.info["objective"]) == pytest.approx(data + 0.05 * norm, rel=1e-5)


def test_l_plus_s_reaches_the_minimum_of_a_float64_fista():
    x = series([5.0, 2.0, 0.4, 0.1])
    x[1, 3:5, 2:6] += 1.0
    k, mask = full(x)
    kw = {"lambda_scale": "absolute", "max_iter": 300, "tol": 0.0}
    r = solvers.solve("l_plus_s", k, mask=mask, lam_low_rank=0.3, lam_sparse=0.05, **kw)
    (low, sparse), value = l_plus_s(x.numpy(), 0.3, 0.05, 300)
    assert float(r.info["objective"]) == pytest.approx(value, rel=1e-5)
    assert rel(r.outputs["low_rank"], torch.from_numpy(low)) < 1e-4
    assert rel(r.outputs["sparse"], torch.from_numpy(sparse)) < 1e-4
    assert torch.allclose(r.image, r.outputs["low_rank"] + r.outputs["sparse"], atol=1e-6)


@pytest.mark.parametrize("mu", [0.0, 0.1])
def test_subspace_cg_is_the_dense_least_squares_solution(mu):
    k, maps = synthetic(items=6, h=16, w=12)
    maps = maps[0]
    mask = torch.stack([line_mask(12, 2, 4, seed=s).expand(16, 12) for s in range(6)])
    g = np.random.default_rng(1)
    phi = np.linalg.qr(g.standard_normal((6, 3)) + 1j * g.standard_normal((6, 3)))[0]
    basis = torch.from_numpy(phi.astype(np.complex64))
    kw = {"mask": mask, "maps": maps[None], "arrays": {"basis": basis}}
    r = solvers.solve(
        "subspace_cg", k, mu=mu, lambda_scale="absolute", tol=1e-7, max_iter=300, **kw
    )
    want = subspace(k, mask, maps, basis.numpy().astype(np.complex128), mu)
    assert rel(r.outputs["coefficients"], want) < 2e-5
    images = torch.tensordot(basis, r.outputs["coefficients"], 1)
    assert torch.allclose(r.image, images, atol=1e-5)


ALL = {
    "nuclear": {"lam": 0.02},
    "llr": {"lam": 0.02, "seed": 5},
    "temporal_fft": {"lam": 0.02},
    "l_plus_s": {"lam_low_rank": 0.02, "lam_sparse": 0.01},
    "subspace_cg": {"mu": 0.01},
}


@pytest.mark.parametrize("name", ALL)
def test_items_are_independent_and_threads_do_not_matter(name):
    k, maps = synthetic(items=6)
    k = k.reshape(2, 3, 4, 64, 48).clone()
    k[1] *= 300
    maps, mask = maps[:1], line_mask(48, 2, 8)
    kw = {"mask": mask, "maps": maps, "tol": 1e-3, "check_every": 1, "max_iter": 30} | ALL[name]
    if name == "subspace_cg":
        kw["arrays"] = {"basis": torch.eye(3, 2, dtype=torch.complex64)}
    whole = solvers.solve(name, k, threads=4, **kw)
    assert whole.image.shape == (2, 3, 64, 48) and whole.info["status"].shape == (2,)
    for i in range(2):
        one = solvers.solve(name, k[i], threads=1, **kw)
        assert torch.equal(one.image, whole.image[i])
        assert torch.equal(one.info["objective"], whole.info["objective"][i])


def test_refusals():
    k, maps = synthetic(items=3)
    mask = line_mask(48, 2, 8)
    for name in ("nuclear", "llr"):
        kw = {"seed": 1} if name == "llr" else {}
        with pytest.raises(ValueError, match=f"{name}: solves .'frame'. together"):
            solvers.solve(name, k[0], mask=mask, maps=maps[0], lam=0.1, **kw)
        with pytest.raises(ValueError, match=f"{name}: couples 2 to 32 frames.*got 1"):
            solvers.solve(name, k[:1], mask=mask, maps=maps[:1], lam=0.1, **kw)
        with pytest.raises(ValueError, match=f"{name}: lam is required"):
            solvers.solve(name, k, mask=mask, maps=maps[:1], **kw)
        with pytest.raises(ValueError, match=f"{name}: requires maps"):
            solvers.solve(name, k, mask=mask, lam=0.1, **kw)
        with pytest.raises(ValueError, match="couples 2 to 32 frames.*got 33"):
            many = k[:1].expand(33, 4, 64, 48)
            solvers.solve(name, many, mask=mask, maps=maps[:1], lam=0.1, **kw)
    basis = torch.eye(3, 2, dtype=torch.complex64)
    kw = {"mask": mask, "maps": maps[:1]}
    with pytest.raises(ValueError, match="subspace_cg: requires the array basis"):
        solvers.solve("subspace_cg", k, **kw)
    for bad in (basis.T, torch.eye(3, 4, dtype=torch.complex64)):
        with pytest.raises(ValueError, match="subspace_cg: basis must be"):
            solvers.solve("subspace_cg", k, arrays={"basis": bad}, **kw)
    with pytest.raises(ValueError, match="l_plus_s: lam_sparse is required"):
        solvers.solve("l_plus_s", k, lam_low_rank=0.1, **kw)
    with pytest.raises(ValueError, match="llr: shift=.random. requires seed"):
        solvers.solve("llr", k, mask=mask, maps=maps[:1], lam=0.1)


@pytest.mark.parametrize("name", ["nuclear", "llr", "temporal_fft", "l_plus_s"])
def test_strict_refuses_the_same_uniform_mask_in_every_frame(name):
    k, maps = synthetic(items=3)
    mask = torch.zeros(48)
    mask[::4] = 1
    with pytest.raises(ValueError, match=f"{name} needs incoherence"):
        solvers.solve(name, k, mask=mask[None], maps=maps[:1], strict=True, **ALL[name])


@pytest.mark.parametrize("scale", [0.0, 10.0])
def test_subspace_cg_refuses_a_basis_without_orthonormal_columns(scale):
    k, maps = synthetic(items=3)
    basis = scale * torch.eye(3, 2, dtype=torch.complex64)
    kw = {"mask": line_mask(48, 2, 8), "maps": maps[:1], "arrays": {"basis": basis}}
    with pytest.raises(ValueError, match="subspace_cg: the basis needs orthonormal columns"):
        solvers.solve("subspace_cg", k, **kw)


@pytest.mark.parametrize("name", ["nuclear", "llr", "temporal_fft", "l_plus_s", "subspace_cg"])
def test_all_zero_data_is_no_signal_and_not_converged(name):
    k, maps = synthetic(items=3)
    k = torch.stack([k, torch.zeros_like(k)])
    kw = ALL[name] | {"mask": line_mask(48, 2, 8), "maps": maps[:1]}
    if name == "subspace_cg":
        kw["arrays"] = {"basis": torch.eye(3, 2, dtype=torch.complex64)}
    r = solvers.solve(name, k, **kw)
    assert r.status()[1] == "no_signal" and r.status()[0] != "no_signal"
    assert r.image[1].abs().max() == 0


def test_l_plus_s_reports_both_absolute_weights():
    k, maps = synthetic(items=3)
    kw = {"mask": line_mask(48, 2, 8), "maps": maps[:1], "max_iter": 1}
    r = solvers.solve("l_plus_s", k, lam_low_rank=0.2, lam_sparse=0.05, **kw)
    scale = r.info["data_scale"]
    assert torch.allclose(r.info["lambda_absolute"], 0.2 * scale)
    assert torch.allclose(r.info["lambda_sparse"], 0.05 * scale)


def test_llr_draws_a_new_shift_in_every_iteration():
    """Two proximal gradient steps of 1/2 from ``x`` on full data: ``svt_a(x)``, then
    ``svt_b((svt_a(x) + x) / 2)``; the seed's draws must give ``a != b``."""
    x = series([5.0, 2.0, 1.0], h=8, w=8)
    k, mask = full(x)
    kw = {"mask": mask, "lam": 0.4, "block": 4, "lambda_scale": "absolute", "tol": 0.0}
    r = solvers.solve("llr", k, seed=3, momentum="none", lipschitz=2.0, max_iter=2, **kw)

    def step(v, a, b):
        return block_svt(v.roll((-a, -b), (1, 2)), 0.2, 4)[0].roll((a, b), (1, 2))

    shifts = [(a, b) for a in range(4) for b in range(4)]
    off = {}
    for first in shifts:
        half = (step(x, *first).to(torch.complex64) + x) / 2
        for second in shifts:
            off[first, second] = float((r.image - step(half, *second)).abs().max())
    best = min(off, key=off.get)
    assert off[best] < 2e-6 and best[0] != best[1], (best, off[best])


def gwidth(m, n, b):
    """BART's factor on the lambda of ``-R L``."""
    return np.sqrt(m) + np.sqrt(n) + np.sqrt(np.log(b * min(m, n)))


@pytest.mark.parametrize(("name", "block"), [("nuclear", 256), ("llr", 8)])
def test_against_bart_on_m4raw_repetitions(name, block):
    k, mask, maps = repetitions()
    y, pattern, sens = to_bart(k, mask, maps)
    # The same absolute weight: BART's threshold is lambda times GWIDTH of its blocks.
    factor = gwidth(block * block, 3, (256 // block) ** 2)
    s = 0.0
    for e in range(3):
        b = (
            maps[0].conj()
            * torch.fft.fftshift(
                torch.fft.ifft2(torch.fft.ifftshift(k[e] * mask[e], (-2, -1)), norm="ortho"),
                (-2, -1),
            )
        ).sum(0)
        s = max(s, float(b.abs().max()))
    lam = {"nuclear": 0.05, "llr": 0.005}[name] * s
    # BART's FISTA counts its momentum from another index, so the two are compared without it:
    # the same proximal gradient steps of 0.95 from zero.
    ref = bart(
        f"pics -w 1 -n -I -s 0.95 -R L:3:3:{lam / factor:.9g} -b {block} -i 100 -p",
        pattern,
        y,
        sens,
    )
    ref = torch.from_numpy(np.ascontiguousarray(ref.reshape(256, 256, 3).transpose(2, 0, 1)))
    kw = {"shift": "fixed", "block": block} if name == "llr" else {}
    r = solvers.solve(
        name, k, mask=mask, maps=maps, lam=lam, lambda_scale="absolute", max_iter=100, tol=0.0,
        momentum="none", lipschitz=1 / 0.95, x_init=torch.zeros_like(k[:, 0]), **kw,
    )  # fmt: skip
    err = rel(r.image, ref)
    zero = rel(solvers.solve("zero_filled", k, mask=mask, maps=maps).image, ref)
    print(f"{name} against BART pics -R L: {err:.2e} (zero-filled {zero:.2e})")
    assert err < 1e-4


def test_subspace_against_bart_on_m4raw_repetitions():
    k, mask, maps = repetitions()
    y, pattern, sens = to_bart(k, mask, maps)
    images = fft2c(k * mask[:, None], inverse=True)
    m = (maps.conj() * images).sum(1).reshape(3, -1).numpy()
    phi = np.ascontiguousarray(np.linalg.svd(m, full_matrices=False)[0][:, :2])
    basis = np.asfortranarray(phi.reshape(1, 1, 1, 1, 1, 3, 2))
    ref = bart("pics -w 1 -l2 -r 0.1 -i 100", y, sens, p=pattern, B=basis)
    ref = torch.from_numpy(np.ascontiguousarray(ref.reshape(256, 256, 2).transpose(2, 0, 1)))
    r = solvers.solve(
        "subspace_cg", k, mask=mask, maps=maps, mu=0.1, lambda_scale="absolute", tol=1e-7,
        arrays={"basis": torch.from_numpy(phi.astype(np.complex64))},
    )  # fmt: skip
    err = rel(r.outputs["coefficients"], ref)
    print(f"subspace_cg against BART pics -B: {err:.2e}")
    assert err < 2e-5


def test_temporal_fft_against_bart_on_m4raw_repetitions():
    k, mask, maps = repetitions()
    y, pattern, sens = to_bart(k, mask, maps)
    lam = 0.005 * float(
        (maps[0].conj() * fft2c(k * mask[:, None], inverse=True)).sum(1).abs().max()
    )
    # BART takes this term through ADMM and its unnormalised FFT, sqrt(3) times F.
    ref = bart(
        f"pics -w 1 -m -u 0.01 -R F:32:0:{lam / np.sqrt(3):.9g} -i 2000 -p", pattern, y, sens
    )
    ref = torch.from_numpy(np.ascontiguousarray(ref.reshape(256, 256, 3).transpose(2, 0, 1)))
    kw = {"mask": mask, "maps": maps, "lambda_scale": "absolute", "max_iter": 1500, "tol": 0.0}
    err = rel(solvers.solve("temporal_fft", k, lam=lam, **kw).image, ref)
    print(f"temporal_fft against BART pics -R F: {err:.2e}")
    assert err < 1e-3
