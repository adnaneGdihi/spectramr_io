"""The low-rank and multi-frame solvers on the host: singular value thresholding against numpy's
SVD in double precision, and BART on real M4Raw repetitions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _lowrank_problems import bart, block_svt, full, repetitions, series, svt, to_bart
from _solver_problems import line_mask, rel, synthetic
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


@pytest.mark.parametrize("name", ["nuclear", "llr"])
def test_items_are_independent_and_threads_do_not_matter(name):
    k, maps = synthetic(items=6)
    k = k.reshape(2, 3, 4, 64, 48).clone()
    k[1] *= 300
    maps, mask = maps[:1], line_mask(48, 2, 8)
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "tol": 1e-3, "check_every": 1, "max_iter": 30}
    if name == "llr":
        kw["seed"] = 5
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
        with pytest.raises(ValueError, match=f"{name}: couples 2 to 32 frames.*got 1"):
            solvers.solve(name, k[0], mask=mask, maps=maps[0], lam=0.1, **kw)
        with pytest.raises(ValueError, match=f"{name}: lam is required"):
            solvers.solve(name, k, mask=mask, maps=maps[:1], **kw)
        with pytest.raises(ValueError, match=f"{name}: requires maps"):
            solvers.solve(name, k, mask=mask, lam=0.1, **kw)
        with pytest.raises(ValueError, match="couples 2 to 32 frames.*got 33"):
            many = k[:1].expand(33, 4, 64, 48)
            solvers.solve(name, many, mask=mask, maps=maps[:1], lam=0.1, **kw)
    with pytest.raises(ValueError, match="llr: shift=.random. requires seed"):
        solvers.solve("llr", k, mask=mask, maps=maps[:1], lam=0.1)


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
    ref = bart(
        f"pics -w 1 -n -R L:3:3:{lam / factor:.9g} -b {block} -i 100 -p",
        pattern,
        y,
        sens,
    )
    ref = torch.from_numpy(np.ascontiguousarray(ref.reshape(256, 256, 3).transpose(2, 0, 1)))
    kw = {"shift": "fixed", "block": block} if name == "llr" else {}
    r = solvers.solve(
        name, k, mask=mask, maps=maps, lam=lam, lambda_scale="absolute", max_iter=100, tol=0.0, **kw
    )
    err = rel(r.image, ref)
    zero = rel(solvers.solve("zero_filled", k, mask=mask, maps=maps).image, ref)
    print(f"{name} against BART pics -R L: {err:.2e} (zero-filled {zero:.2e})")
    assert err < 1e-3
