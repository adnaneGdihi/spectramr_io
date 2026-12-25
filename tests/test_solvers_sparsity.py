"""The ``sparsity`` lane against its float64 references (``_sparsity_refs.py``): the undecimated wavelet
and shearlet penalties by the objective and a dual certificate, ``dlmri`` step by step,
and each on an M4Raw slice when ``$SPECTRAMR_DATABASES`` has one. CUDA against the host is in
``test_solvers_sparsity_cuda.py``."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pywt = pytest.importorskip("pywt")
import _sparsity_refs as ref
from _solver_problems import fft2c, line_mask, m4raw, peak, rel, synthetic
from spectramr_io import solvers

FRAMES = {"uwt": ref.undecimated, "shearlet": ref.shearlets}
ROWS = [(f, a) for f in FRAMES for a in ("pdhg", "admm")]


def points(h, w, keep=0.4, seed=0, centre=8):
    """Samples at random and a full centre."""
    m = (torch.rand(h, w, generator=torch.Generator().manual_seed(seed)) < keep).float()
    top, left = h // 2 - centre // 2, w // 2 - centre // 2
    m[top : top + centre, left : left + centre] = 1
    return m


def noisy(k, level=0.02, seed=3):
    g = torch.Generator().manual_seed(seed)
    return k + level * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)


def off(a, b):
    a = a.numpy() if torch.is_tensor(a) else a
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---- the frames


@pytest.mark.parametrize("name", ["haar", "db2", "db4"])
def test_the_undecimated_reference_is_pywavelets_stationary_transform(name):
    """The bands' energies: PyWavelets indexes and orders its bands differently."""
    x = np.random.default_rng(0).standard_normal((32, 48))
    m = ref.undecimated(name, 3, 32, 48)
    ours = [np.linalg.norm(np.fft.ifft2(b * np.fft.fft2(x))) for b in m]
    theirs = pywt.swt2(x, name, 3, norm=True, trim_approx=True)
    flat = [np.linalg.norm(theirs[0])]
    for level in theirs[:0:-1]:
        flat += [np.linalg.norm(b) for b in level]
    assert np.allclose(ours, flat, rtol=1e-10)


@pytest.mark.parametrize(("frame", "algorithm"), ROWS)
@pytest.mark.parametrize("wavelet", ["haar", "db4"])
def test_the_penalised_problems_reach_the_certified_minimum(frame, algorithm, wavelet):
    k, maps = synthetic(items=1, coils=4, h=32, w=28)
    mask = points(32, 28)
    k = noisy(k)
    m = ref.weighted(FRAMES[frame](wavelet, 2, 32, 28))
    y, s, w = (t.numpy().astype(np.complex128) for t in (k[0], maps[0], mask))
    peak = abs(ref.Convex(y, s, w.real, m, 0).b).max()
    p = ref.Convex(y, s, w.real, m, 0.03 * peak)
    x, u = p.solve(3000)
    best, low = p.objective(x), p.dual(u)
    kw: dict[str, Any] = {"mask": mask, "maps": maps, "wavelet": wavelet, "levels": 2, "tol": 0.0}
    its: dict[str, Any] = {"pdhg": {"max_iter": 1500}, "admm": {"max_iter": 300, "rho": 1.0}}[
        algorithm
    ]
    r = solvers.solve(f"{frame}_sense_{algorithm}", k, lam=0.03, **kw, **its)
    ours = p.objective(r.image[0].numpy().astype(np.complex128))
    zero = p.objective(p.b)
    print(
        f"{frame} {algorithm} {wavelet}: J - J* {(ours - best) / best:.1e}, reference's gap "
        f"{(best - low) / best:.1e}, zero-filled {(zero - best) / best:.1e}, image {off(r.image[0], x):.1e}"
    )
    assert (best - low) / best < 1e-5
    assert -1e-5 < (ours - low) / best < 1e-4
    assert off(r.image[0], x) < 5e-3
    assert float(r.info["objective"][0]) == pytest.approx(ours, rel=1e-4)


def test_shearlets_of_the_other_cone_are_another_problem():
    """What the certificate sees of a swapped axis: the order of the bands does not matter to an l1
    norm, so the cones, which differ in their diagonals and in the plane's sides, must."""
    h, w = 32, 28
    x = np.random.default_rng(1).standard_normal((h, w)).cumsum(1)
    k = fft2c(torch.from_numpy(x).to(torch.complex64)[None, None])
    kw: dict[str, Any] = {"lam": 0.1, "wavelet": "db2", "levels": 2, "max_iter": 5}
    maps = torch.ones(1, 1, h, w, dtype=torch.complex64)
    r = solvers.solve(
        "shearlet_sense_pdhg", k, mask=torch.ones(h, w), maps=maps, lambda_scale="absolute", **kw
    )
    image = r.image[0].numpy().astype(np.complex128)
    fit = 0.5 * (abs(image - x) ** 2).sum()
    penalty = (float(r.info["objective"][0]) - fit) / 0.1
    right, wrong = (
        abs(np.fft.ifft2(ref.weighted(ref.shearlets("db2", 2, h, w, turn)) * np.fft.fft2(image)))
        for turn in (False, True)
    )
    print(f"R {penalty:.6e}, reference {right.sum():.6e}, cones swapped {wrong.sum():.6e}")
    assert penalty == pytest.approx(right.sum(), rel=1e-4)
    assert abs(penalty - wrong.sum()) > 1e-2 * penalty


def test_the_uwt_penalty_is_the_mean_of_the_wavelet_penalty_over_all_shifts():
    x = np.random.default_rng(2).standard_normal((16, 24)).cumsum(0)
    m = ref.weighted(ref.undecimated("db2", 2, 16, 24))
    ours = abs(np.fft.ifft2(m * np.fft.fft2(x))).sum()
    total = 0.0
    for i in range(4):
        for j in range(4):
            c = pywt.wavedec2(np.roll(x, (i, j), (0, 1)), "db2", "periodization", 2)
            total += sum(abs(b).sum() for level in c[1:] for b in level)
    assert ours == pytest.approx(total / 16, rel=1e-10)


@pytest.mark.parametrize("name", ["uwt_sense_pdhg", "shearlet_sense_admm"])
def test_batches_threads_and_scale(name):
    k, maps = synthetic(items=2, coils=3, h=30, w=26)
    mask = points(30, 26)
    kw: dict[str, Any] = {"mask": mask, "lam": 0.01, "max_iter": 20, "levels": 2}
    whole = solvers.solve(name, k, maps=maps, threads=4, **kw)
    for i in range(2):
        one = solvers.solve(name, k[i : i + 1], maps=maps[:1], threads=1, **kw)
        assert torch.equal(one.image[0], whole.image[i])
    big = solvers.solve(name, 1e3 * k, maps=maps, **kw)
    assert rel(big.image, 1e3 * whole.image) < 1e-4
    kw["levels"] = 5
    with pytest.raises(ValueError, match="levels"):
        solvers.solve(name, k, maps=maps, **kw)


# ---- dictionary learning


@pytest.mark.parametrize(
    ("atoms", "sparsity", "error", "coils"),
    [(9, 3, 0.0, 1), (16, 2, 0.0, 3), (16, 4, 0.05, 3)],
)
def test_dlmri_is_the_alternation_written_out(atoms, sparsity, error, coils):
    k, maps = synthetic(items=1, coils=coils, h=20, w=18)
    k, mask = noisy(k), points(20, 18, 0.5, centre=6)
    y, s, w = (t.numpy().astype(np.complex128) for t in (k[0], maps[0], mask))
    kw: dict[str, Any] = {
        "atoms": atoms,
        "sparsity": sparsity,
        "error": error,
        "nu": 2.0,
        "max_iter": 3,
    }
    x, _ = ref.dlmri(y, s, w.real, 3, **kw)
    r = solvers.solve("dlmri", k, mask=mask, maps=maps, patch=3, cg_iter=60, **kw)
    zero = ref.Convex(y, s, w.real, None, 0).b
    got, fixed = off(r.image[0], x), ref.dlmri(y, s, w.real, 3, **kw, dictionary_iter=0)[0]
    print(f"dlmri {atoms} atoms, {sparsity}: {got:.1e}; without learning {off(fixed, x):.1e}")
    assert got < 1e-4
    assert off(fixed, x) > 100 * got and off(zero, x) > 100 * got
    assert r.status() == ["max_iter"]


def scale_apart(k, maps, mask):
    """The largest change of ``dlmri``'s image, over its peak, when the data change their unit."""
    kw: dict[str, Any] = {"maps": maps, "mask": mask, "patch": 3, "sparsity": 3, "max_iter": 3}
    one = solvers.solve("dlmri", k, **kw).image
    fixed = solvers.solve("dlmri", k, dictionary_iter=0, **kw).image
    apart = max(
        peak(solvers.solve("dlmri", k * 2.0**p, **kw).image * 2.0**-p, one) for p in (-40, -14, 30)
    )
    return apart, peak(fixed, one)


def test_dlmri_learns_from_data_of_any_unit():
    """An image of small numbers, as fastMRI's 1e-5, trains the dictionary too."""
    k, maps = synthetic(items=1, coils=3, h=24, w=20)
    apart, fixed = scale_apart(noisy(k), maps, points(24, 20))
    print(f"dlmri in other units {apart:.1e}, without learning {fixed:.1e}")
    assert apart < 1e-6 and fixed > 1e-3


def test_the_codes_are_scikit_learns_on_real_data():
    lm = pytest.importorskip("sklearn.linear_model")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, 16, 14, generator=g).to(torch.complex64)
    ones, maps = torch.ones(16, 14), torch.ones(1, 1, 16, 14, dtype=torch.complex64)
    kw: dict[str, Any] = {
        "patch": 4,
        "sparsity": 5,
        "nu": 1e-9,
        "max_iter": 1,
        "dictionary_iter": 0,
    }
    r = solvers.solve("dlmri", fft2c(x), mask=ones, maps=maps, **kw)
    image, offsets = x[0, 0].real.double().numpy(), [(i, j) for i in range(4) for j in range(4)]
    y = np.stack([np.roll(image, (-i, -j), (0, 1)).ravel() for i, j in offsets])
    d = ref.cosines(4, 16)
    p = d @ lm.orthogonal_mp(d, y, n_nonzero_coefs=5)
    want = sum(np.roll(v.reshape(16, 14), o, (0, 1)) for v, o in zip(p, offsets, strict=True)) / 16
    print(f"against scikit-learn {off(r.image[0], want):.1e}")
    assert off(r.image[0], want) < 1e-5


def test_dlmri_items_threads_and_refusals():
    k, maps = synthetic(items=2, coils=3, h=24, w=20)
    k, mask = noisy(k), points(24, 20)
    kw: dict[str, Any] = {"mask": mask, "patch": 4, "sparsity": 3, "max_iter": 3}
    whole = solvers.solve("dlmri", k, maps=maps, threads=4, **kw)
    for i in range(2):
        one = solvers.solve("dlmri", k[i : i + 1], maps=maps[:1], threads=1, **kw)
        assert torch.equal(one.image[0], whole.image[i])
    empty = solvers.solve("dlmri", 0 * k, maps=maps, **kw)
    assert empty.status() == ["no_signal"] * 2 and not empty.image.any()
    cases: list[dict[str, Any]] = [{"atoms": 17}, {"atoms": 9}, {"patch": 21}, {"sparsity": 17}]
    for bad in cases:
        with pytest.raises(ValueError, match=next(iter(bad))):
            solvers.solve("dlmri", k, maps=maps, **{**kw, **bad})


# ---- a scan


def test_on_an_m4raw_slice():
    k, maps = m4raw()
    full = (maps.conj() * fft2c(k, inverse=True)).sum(1)
    lines, dots = (
        line_mask(256, 3, 20).expand(256, 256).contiguous(),
        points(256, 256, 0.33, centre=20),
    )
    for what, mask in (("lines", lines), ("points", dots)):
        kw: dict[str, Any] = {"mask": mask, "maps": maps}

        def error(x):
            x = x.reshape(full.shape)
            c = (x.conj() * full).sum() / x.abs().square().sum()  # the methods scale differently
            return rel(c * x, full)

        got = {"zero_filled": error((maps.conj() * fft2c(mask * k, inverse=True)).sum(1))}
        for name in ("l1_wavelet", *(f"{f}_sense_{a}" for f, a in ROWS)):
            got[name] = error(solvers.solve(name, k, lam=0.005, **kw).image)
        got["dlmri"] = error(solvers.solve("dlmri", k, error=0.02, **kw).image)
        print(what, {n: round(e, 4) for n, e in got.items()})
        assert all(e < got["zero_filled"] for e in got.values() if e != got["zero_filled"])
        assert got["uwt_sense_pdhg"] < got["l1_wavelet"]
