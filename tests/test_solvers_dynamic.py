"""``irls`` and ``kt_focuss`` on the host: against a float64 implementation of the published
iteration, against the convex solver of the same objective, and the rules every method obeys."""

import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import (
    Dense,
    dft2,
    frames_dft,
    irls,
    lattice,
    moving,
    penalty,
    same,
    stationarity,
)
from _lowrank_problems import repetitions
from _solver_problems import rel
from spectramr_io import solvers
from spectramr_io.csm_espirit import espirit_maps

TRANSFORM = {"irls": same, "kt_focuss": frames_dft}
CONVEX = {"irls": "l1_image", "kt_focuss": "temporal_fft"}


def one_item(name):
    """``irls`` solves an image alone: the problem is then one frame."""
    k, mask, maps, truth = moving()
    n = 1 if name == "irls" else len(k)
    return k[:n], mask[:n], maps, truth[:n]


@pytest.mark.parametrize("p", [0.25, 0.5, 0.7])
@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("name", TRANSFORM)
def test_it_is_the_published_iteration(name, baseline, p):
    k, mask, maps, _ = one_item(name)
    d = Dense(k, mask, maps)
    kw = {"x_ref": moving()[3].mean(0, keepdim=True).expand(len(k), -1, -1)} if baseline else {}
    r = solvers.solve(
        name, k, mask=mask, maps=maps, lam=0.01, p=p, max_iter=3, cg_iter=5, tol=0.0, **kw
    )
    lam = float(r.info["lambda_absolute"].max())
    assert lam == pytest.approx(0.01 * float(d.b.abs().max()) ** (2 * p), rel=1e-5)
    want = irls(d, lam, 3, 5, p, TRANSFORM[name], kw.get("x_ref"))
    assert rel(r.image, want) < 1e-4
    absolute = solvers.solve(
        name,
        k,
        mask=mask,
        maps=maps,
        lam=lam,
        lambda_scale="absolute",
        p=p,
        max_iter=3,
        cg_iter=5,
        tol=0.0,
        **kw,
    )
    assert rel(absolute.image, r.image) < 1e-4


@pytest.mark.parametrize("name", TRANSFORM)
def test_at_one_half_it_reaches_the_minimum_the_convex_solver_finds(name):
    k, mask, maps, _ = one_item(name)
    kw = {"mask": mask, "maps": maps, "lam": 0.01, "tol": 0.0}
    r = solvers.solve(name, k, max_iter=60, cg_iter=20, **kw)
    best = solvers.solve(CONVEX[name], k, max_iter=4000, **kw)
    gap = float(r.info["objective"].sum() / best.info["objective"].sum()) - 1
    print(
        f"{name}: objective above {CONVEX[name]}'s by {gap:.1e}, images {rel(r.image, best.image):.1e}"
    )
    assert abs(gap) < 1e-3
    # The minimum of the one undersampled frame is flat: other images reach it as well.
    assert name == "irls" or rel(r.image, best.image) < 5e-3


@pytest.mark.parametrize("name", TRANSFORM)
def test_no_set_of_weights_raises_the_objective_and_it_is_the_one_reported(name):
    k, mask, maps, _ = one_item(name)
    d = Dense(k, mask, maps)
    last = float("inf")
    for n in (1, 2, 4, 8):
        r = solvers.solve(name, k, mask=mask, maps=maps, lam=0.02, p=0.6, max_iter=n, tol=0.0)
        x = r.image.to(torch.complex128)
        lam = float(r.info["lambda_absolute"].max())
        now = d.fit(x) + penalty(x, lam, 0.6, TRANSFORM[name])
        assert float(r.info["objective"].sum()) == pytest.approx(now, rel=1e-5)
        assert now <= last * (1 + 1e-6)
        last = now


@pytest.mark.parametrize("hostile", [False, True])
@pytest.mark.parametrize("name", TRANSFORM)
def test_the_reported_residual_and_status_hold_outside_the_solver(name, hostile):
    k, mask, maps, _ = one_item(name)
    kw = {"lam": 0.02, "tol": 1e-3, "max_iter": 100, "cg_iter": 20}
    if hostile:
        kw |= {"max_iter": 1, "cg_iter": 1}
        kw["x_init"] = 1e4 * torch.randn(k[:, 0].shape, dtype=torch.complex64)
    r = solvers.solve(name, k, mask=mask, maps=maps, **kw)
    lam = float(r.info["lambda_absolute"].max())
    truth = stationarity(Dense(k, mask, maps), r.image, lam, 0.5, TRANSFORM[name])
    reported = float(r.info["residual"].max())
    print(f"{name} hostile={hostile}: {r.status()}, reported {reported:.3e}, outside {truth:.3e}")
    assert reported == pytest.approx(truth, rel=1e-2, abs=1e-6)
    assert r.status() == (["max_iter"] if hostile else ["converged"])
    assert truth > 1e-3 if hostile else truth <= 1.3e-3


def batch(name):
    k, mask, maps, _ = moving()
    k = torch.stack([k, 300 * k.flip(0), torch.zeros_like(k)])
    return (k[:, 0] if name == "irls" else k), (mask[0] if name == "irls" else mask), maps[:1]


@pytest.mark.parametrize("name", TRANSFORM)
def test_items_are_independent_and_threads_do_not_matter(name):
    k, mask, maps = batch(name)
    maps = maps[0] if name == "irls" else maps
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "tol": 2e-3}
    whole = solvers.solve(name, k, threads=4, **kw | {"maps": maps[None]} if name == "irls" else kw)
    assert whole.status()[2] == "no_signal" and not whole.image[2].any()
    for i in range(2):
        one = solvers.solve(name, k[i], threads=1, **kw)
        assert torch.equal(one.image, whole.image[i])
        assert float(one.info["objective"]) == float(whole.info["objective"][i])


@pytest.mark.parametrize("scale", [1e-6, 1e6])
@pytest.mark.parametrize("p", [0.3, 0.5])
@pytest.mark.parametrize("name", TRANSFORM)
def test_the_result_scales_with_the_data(name, p, scale):
    k, mask, maps, _ = one_item(name)
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "p": p, "tol": 0.0, "max_iter": 4}
    want = solvers.solve(name, k, **kw).image
    assert rel(solvers.solve(name, k * scale, **kw).image / scale, want) < 1e-5


@pytest.mark.parametrize("name", TRANSFORM)
def test_a_start_at_the_reference_is_not_held_there(name):
    """All its weights would be 0, and the start then the result, reported as converged."""
    k, mask, maps, truth = moving()
    mean = truth.mean(0, keepdim=True).expand_as(truth).contiguous()
    kw = {"mask": mask, "maps": maps, "lam": 0.01}
    zero = torch.zeros_like(truth)
    for ref, start in (
        ({"x_ref": mean}, mean),
        ({"x_ref": mean}, mean * (1 + 2e-7)),
        ({"x_ref": mean}, mean + 1e-30),
        ({}, zero),
        ({}, zero + 1e-30),
    ):
        want = solvers.solve(name, k, **ref, **kw)
        got = solvers.solve(name, k, x_init=start, **ref, **kw)
        print(f"{name}: error {rel(got.image, truth):.3f}, start {rel(start, truth):.3f}")
        assert rel(got.image, want.image) < 1e-4
        assert rel(got.image, truth) < 0.6 * rel(start, truth)
    # Item by item: the second starts elsewhere and keeps its start.
    pair = {"x_ref": torch.stack([mean, mean]), "x_init": torch.stack([mean, truth])}
    both = solvers.solve(name, k.expand(2, -1, -1, -1, -1), max_iter=1, **pair, **kw).image
    alone = [
        solvers.solve(name, k, max_iter=1, x_ref=mean, **o, **kw).image
        for o in ({}, {"x_init": truth})
    ]
    assert torch.equal(both, torch.stack(alone)) and rel(alone[1], alone[0]) > 1e-3


@pytest.mark.parametrize("name", TRANSFORM)
def test_a_start_that_is_0_in_part_is_not_held_there(name):
    """The temporal mean has one frequency, and the FFT leaves rounding in the others."""
    k, mask, maps, truth = moving()
    kw = {"mask": mask, "maps": maps, "lam": 0.01}
    start = truth.mean(0, keepdim=True).expand_as(truth).contiguous()
    if name == "irls":
        start = truth.clone()
        start[..., ::2, :] = 0
    plain = solvers.solve(name, k, **kw)
    r = solvers.solve(name, k, x_init=start, **kw)
    objective = [float(v.info["objective"].sum()) for v in (r, plain)]
    print(
        f"{name}: error {rel(start, truth):.3f} -> {rel(r.image, truth):.3f}, "
        f"default {rel(plain.image, truth):.3f}; objective {objective}"
    )
    assert rel(r.image, truth) < 0.7 * rel(start, truth)
    assert objective[0] < 1.02 * objective[1]


@pytest.mark.parametrize("name", TRANSFORM)
def test_a_warm_start_keeps_its_objective(name):
    """The coefficients it had shrunk to 0 start again, which costs iterations, not the result."""
    k, mask, maps, _ = moving()
    kw = {"mask": mask, "maps": maps, "lam": 0.01, "tol": 0.0}
    first = solvers.solve(name, k, max_iter=30, **kw)
    r = solvers.solve(name, k, x_init=first.image, max_iter=10, **kw)
    a, b = (float(v.info["objective"].sum()) for v in (first, r))
    print(f"{name}: objective {a:.6e}, then {b:.6e}; image moved {rel(r.image, first.image):.1e}")
    assert b < 1.001 * a


@pytest.mark.parametrize("name", TRANSFORM)
def test_refusals(name):
    k, mask, maps, _ = one_item(name)
    kw = {"mask": mask, "maps": maps}
    with pytest.raises(ValueError, match=f"{name}: lam is required"):
        solvers.solve(name, k, **kw)
    for bad in (1.0, 1.5):
        with pytest.raises(ValueError, match=f"{name}: p must be below 1"):
            solvers.solve(name, k, lam=0.1, p=bad, **kw)
    for bad in ({"p": 0.0}, {"lam": 0.0}, {"cg_iter": 0}):
        with pytest.raises(ValueError, match=name):
            solvers.solve(name, k, **{"lam": 0.1} | bad, **kw)
    with pytest.raises(ValueError, match=f"{name}.*no sample"):
        solvers.solve(name, k, lam=0.1, maps=maps, mask=0 * mask)
    if name == "kt_focuss":
        with pytest.raises(ValueError, match="kt_focuss: couples 2 to 32 frames.*got 1"):
            solvers.solve(name, k[:1], lam=0.1, maps=maps, mask=mask[:1])


def test_kt_focuss_recovers_the_moving_disc():
    """Closer to the known series than frames solved alone; 0.122 against 0.148 in float64."""
    k, mask, maps, truth = moving()
    kw = {"mask": mask, "maps": maps}
    mine = rel(solvers.solve("kt_focuss", k, lam=0.002, **kw).image, truth)
    alone = rel(solvers.solve("cg_sense", k, mu=0.001, **kw).image, truth)
    print(f"error to the truth: kt_focuss {mine:.3f}, cg_sense {alone:.3f}")
    assert mine < 0.9 * alone


def test_kt_focuss_on_m4raw_repetitions_finds_what_temporal_fft_finds():
    k, mask, maps = repetitions()
    kw = {"mask": mask, "maps": maps, "lam": 0.005, "tol": 0.0}
    a = solvers.solve("kt_focuss", k, max_iter=30, cg_iter=20, **kw)
    b = solvers.solve("temporal_fft", k, max_iter=1000, **kw)
    gap = float(a.info["objective"] / b.info["objective"]) - 1
    print(f"M4Raw: objective gap {gap:.1e}, images {rel(a.image, b.image):.1e}")
    assert abs(gap) < 1e-3


@pytest.mark.parametrize(("accel", "bound"), [(2, 0.05), (3, 0.06)])
def test_the_tsense_recipe_of_the_docs(accel, bound):
    """Maps from the mean of interleaved frames, then ``cg_sense`` for each frame: within ``bound`` of
    the full data combined with those maps, and far from what zero filling gives."""
    _, _, maps, truth = moving(12, 64, 48)
    full = dft2(maps.to(torch.complex128) * truth[:, None])
    noise = torch.randn(full.shape, dtype=full.dtype, generator=torch.Generator().manual_seed(1))
    mask = lattice(12, 48, accel, 0, 64)[:, None]
    kspace = ((full + 0.003 * noise) * mask).to(torch.complex64)
    mean = kspace.sum(0) / mask.sum(0)
    own = espirit_maps(mean[None], acs_size=24)
    r = solvers.solve("cg_sense", kspace, mask=mask[:, 0], maps=own, mu=1e-3)
    zero = solvers.solve("zero_filled", kspace, mask=mask[:, 0], maps=own)
    want = (own.conj() * dft2(full, inverse=True)).sum(1).abs()
    err = rel(r.image.abs(), want)
    print(f"TSENSE R={accel}: {err:.3f}, zero filled {rel(zero.image.abs(), want):.3f}")
    assert err < bound < 0.25 * rel(zero.image.abs(), want)
