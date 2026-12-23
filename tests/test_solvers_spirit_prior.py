"""``spirit`` around an estimate: ``min ||(G - I) x||^2 + w ||x - prior||^2`` over the unsampled
points, against a dense float64 solve of its own kernels and normal equations."""

import numpy as np
import pytest
import torch
from _solver_problems import line_mask, on_cuda, synthetic
from spectramr_io import gpu, solvers

CUDA = torch.cuda.is_available() and gpu.available()
COILS, H, W, SIDE = 3, 16, 12, 3
EXACT = {"window_h": SIDE, "window_w": SIDE, "max_iter": 300, "tol": 1e-6}


def problem(seed=0):
    """K-space, a line mask with a sampled centre and an unrelated prior."""
    g = np.random.default_rng(seed)
    k, _ = synthetic(items=1, coils=COILS, h=H, w=W)
    k = k.reshape(COILS, H, W)
    prior = g.standard_normal((2, COILS, H, W)) * float(k.abs().mean())
    mask = line_mask(W, 2, 6).reshape(W).expand(H, W).contiguous()
    return k, mask, torch.from_numpy((prior[0] + 1j * prior[1]).astype(np.complex64))


def consistency(k, mask, lam=0.01):
    """The dense ``G - I``: ridge kernels of the sampled centre columns, wrapping at the edges."""
    y = (k * mask).numpy().astype(np.complex128)
    sampled = np.flatnonzero(mask[0].numpy())
    centre = [
        c
        for c in sampled
        if any(set(range(a, a + 6)) <= set(sampled) and a <= c < a + 6 for a in range(W - 5))
    ]
    lo, hi = min(centre), max(centre) + 1
    taps = [(c, i, j) for i in range(SIDE) for j in range(SIDE) for c in range(COILS)]
    corners = [(r, c) for r in range(H - SIDE + 1) for c in range(lo, hi - SIDE + 1)]
    rows = np.array([[y[c, r + i, q + j] for c, i, j in taps] for r, q in corners])
    n = -np.eye(COILS * H * W, dtype=np.complex128)
    for coil in range(COILS):
        own = taps.index((coil, 1, 1))
        used = [t for t in range(len(taps)) if t != own]
        a = rows[:, used]
        gram = a.conj().T @ a
        ridge = lam * np.linalg.norm(gram) / len(used) * np.eye(len(used))
        weights = np.linalg.solve(gram + ridge, a.conj().T @ rows[:, own])
        for r in range(H):
            for q in range(W):
                for t, v in zip(used, weights, strict=True):
                    c, i, j = taps[t]
                    source = np.ravel_multi_index((c, (r + i - 1) % H, (q + j - 1) % W), k.shape)
                    n[np.ravel_multi_index((coil, r, q), k.shape), source] += v
    return n


def off(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


@pytest.mark.parametrize("w", [1e-2, 1e-1, 1.0])
def test_the_answer_is_the_minimiser_around_the_prior(w):
    k, mask, prior = problem()
    n = consistency(k, mask)
    free = np.flatnonzero(np.broadcast_to(mask.numpy() == 0, k.shape))
    start = torch.where(mask == 1, k, prior).numpy().astype(np.complex128).ravel()
    part = n[:, free]
    change = np.linalg.solve(
        part.conj().T @ part + w * np.eye(free.size), -part.conj().T @ (n @ start)
    )
    want = start.copy()
    want[free] += change
    r = solvers.solve(
        "spirit", k * mask, mask=mask, arrays={"prior": prior}, prior_weight=w, **EXACT
    )
    got = r.outputs["kspace"].numpy().ravel()
    err = off(got[free], want[free])
    print(f"prior_weight {w}: {err:.2e}, moved {off(got[free], start[free]):.2f}")
    assert r.status() == ["converged"] and err < 1e-3
    assert off(got[free], start[free]) > 20 * err
    objective = np.linalg.norm(n @ want) ** 2 + w * np.linalg.norm(change) ** 2
    assert float(r.info["objective"]) == pytest.approx(objective, rel=1e-3)


def test_samples_are_held_and_the_prior_is_read_only_between_them():
    k, mask, prior = problem()
    kw = {"mask": mask, "prior_weight": 0.1, **EXACT}
    out = solvers.solve("spirit", k * mask, arrays={"prior": prior}, **kw).outputs["kspace"]
    held = (mask == 1).expand_as(k)
    assert torch.equal(out[held], k[held])
    dirty = torch.where(held, torch.full_like(prior, 7 - 3j), prior)
    again = solvers.solve("spirit", k * mask, arrays={"prior": dirty}, **kw).outputs["kspace"]
    assert torch.equal(again, out)


def test_a_heavy_prior_is_returned_and_a_light_one_gives_the_plain_solve():
    k, mask, prior = problem()
    held = (mask == 1).expand_as(k)

    def solve(**kw):
        return solvers.solve("spirit", k * mask, mask=mask, **EXACT, **kw).outputs["kspace"][~held]

    given = {"arrays": {"prior": prior}}
    assert off(solve(prior_weight=1e4, **given), prior[~held]) < 1e-3
    # The unknowns the kernels determine well follow them, so a light prior nears the plain solve.
    plain = solve()
    far, near = (off(solve(prior_weight=w, **given), plain) for w in (1e-1, 1e-4))
    assert near < 0.2 * far


def test_a_reduction_beyond_the_coils_is_solved_only_around_a_prior():
    k, _ = synthetic(items=1, coils=2, h=48, w=48)
    k = k.reshape(2, 48, 48)
    lines = torch.zeros(48)
    lines[::6] = 1
    lines[19:29] = 1
    mask = lines.expand(48, 48).contiguous()
    with pytest.raises(ValueError, match="reduction_over_coils"):
        solvers.solve("spirit", k * mask, mask=mask, window_h=3, window_w=3)
    r = solvers.solve(
        "spirit", k * mask, mask=mask, arrays={"prior": k}, prior_weight=0.1, window_h=3, window_w=3
    )
    assert r.status() == ["converged"]
    assert r.info["quality"]["g_factor_p95"]["value"] is None


def test_an_item_has_the_same_bits_alone_and_in_a_batch():
    k, mask, prior = problem()
    ks, ps = torch.stack([k, 2 * k.flip(-2)]), torch.stack([prior, -prior])
    kw = {"mask": mask, "prior_weight": 0.1, "window_h": SIDE, "window_w": SIDE}
    both = solvers.solve("spirit", ks * mask, arrays={"prior": ps}, **kw).outputs["kspace"]
    for i in range(2):
        alone = solvers.solve("spirit", ks[i] * mask, arrays={"prior": ps[i]}, **kw)
        assert torch.equal(alone.outputs["kspace"], both[i])


def test_what_is_refused():
    k, mask, prior = problem()
    kw = {"mask": mask, "window_h": SIDE, "window_w": SIDE}
    given = {"arrays": {"prior": prior}}
    for match, bad in (
        ("given together", given),
        ("given together", {"prior_weight": 0.1}),
        ("without dc_weight", given | {"prior_weight": 0.1, "dc_weight": 1.0}),
        ("prior must be", {"arrays": {"prior": prior[..., :-1].contiguous()}, "prior_weight": 0.1}),
    ):
        with pytest.raises(ValueError, match=match):
            solvers.solve("spirit", k * mask, **kw, **bad)
    with pytest.raises(ValueError, match="its own prior"):
        solvers.solve("spirit", torch.stack([k, k]) * mask, **kw, **given, prior_weight=0.1)


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
def test_the_device_solves_the_same_problem():
    k, mask, prior = problem()
    kw = {"mask": mask, "arrays": {"prior": prior}, "prior_weight": 0.1, **EXACT}
    host = solvers.solve("spirit", k * mask, **kw)
    dev = solvers.solve("spirit", (k * mask).cuda(), **on_cuda(kw))
    err = off(dev.outputs["kspace"].cpu(), host.outputs["kspace"])
    print(f"cuda against cpu {err:.2e}")
    assert err < 1e-5 and dev.status() == host.status()
