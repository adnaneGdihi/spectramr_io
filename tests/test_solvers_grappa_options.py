"""The options of ``solver:grappa``: the high-pass filter, the refits and the polynomial kernel, each
against a float64 NumPy version of its paper's formulas, with the others' defaults changing nothing,
on M4Raw, and CUDA against the host."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _kspace_problems import CUDA, error, noisy, ridge, wide
from _solver_problems import columns, m4raw, peak, rel, rss
from spectramr_io import solvers

LAM = 0.01


def solve(k, mask, **kw):
    return solvers.solve("grappa", k * mask, mask=mask, **kw)


def patterns(mask, window):
    """``{sampled taps: missing points}`` of the ``window``."""
    (h, w), (wh, ww) = mask.shape, window
    out = {}
    for i, j in np.argwhere(~mask):
        taps = tuple(
            (a, b)
            for a in range(-(wh // 2), wh // 2 + 1)
            for b in range(-(ww // 2), ww // 2 + 1)
            if 0 <= i + a < h and 0 <= j + b < w and mask[i + a, j + b]
        )
        out.setdefault(taps, []).append((i, j))
    return out


def whole(shape, window, centre=slice(None)):
    """The points of the columns ``centre`` whose window stays in the plane and in them."""
    (h, w), (wh, ww) = shape, window
    cols = np.arange(w)[centre]
    return [
        (i, j)
        for i in range(wh // 2, h - wh // 2)
        for j in cols
        if cols[0] <= j - ww // 2 and j + ww // 2 <= cols[-1]
    ]


def linear(y, taps, points):
    """The sources of every point, ``(points, taps x coils)``."""
    i, j = np.array(points).T
    return np.concatenate([y[:, i + a, j + b].T for a, b in taps], 1)


def grappa(y, mask, window, origins, sources=linear, seen=None):
    """Kernels fitted at ``origins`` on ``seen`` (the data itself), applied to ``y``."""
    seen, out = y if seen is None else seen, np.where(mask, y, 0)
    i, j = np.array(origins).T
    for taps, points in patterns(mask, window).items():
        if taps:
            weights = ridge(sources(seen, taps, origins), seen[:, i, j].T, LAM)
            a, b = np.array(points).T
            out[:, a, b] = (sources(y, taps, points) @ weights).T
    return out


def problem(coils=4, rows=False):
    k, _ = noisy(coils=coils, h=20, w=28, noise=0.02)
    mask = columns(28, 2, 12, 20)
    y, on, block = wide(k[0]), mask.numpy() != 0, slice(8, 21)
    assert on[:, block].all() and not on[:, [7, 21]].any()
    if rows:
        k, mask = k.mT.contiguous(), mask.T.contiguous()
    return k, mask, y, on, block


def upright(r, rows):
    x = r.outputs["kspace"][0]
    return (x.mT if rows else x).numpy()


def products(y, taps, points, kinds=(None, 0, 1, 2), axis=0):
    """1, the samples ``a``, ``a^2`` and ``a(s) a(s + 1)``, ``a(s) a(s + 2)`` along the columns, both
    factors in the window; each kind scaled to a root mean square of 1 over the plane."""
    coils = len(y)
    out = [np.ones((len(points), 1))]
    i, j = np.array(points).T
    for d in kinds:
        ahead = np.zeros_like(y)
        if d is None:
            ahead[:] = 1
        elif axis == 0:
            ahead[:, : y.shape[1] - d] = y[:, d:]
        else:
            ahead[:, :, : y.shape[2] - d] = y[:, :, d:]
        plane = y * ahead
        plane = plane / np.sqrt((np.abs(plane) ** 2).mean())
        step = (d or 0, 0) if axis == 0 else (0, d or 0)
        kept = [t for t in taps if (t[0] + step[0], t[1] + step[1]) in taps]
        out += [plane[:, i + a, j + b].T.reshape(-1, coils) for a, b in kept]
    return np.concatenate(out, 1)


@pytest.mark.parametrize("rows", [False, True])
def test_the_polynomial_kernel_is_the_numpy_fit(rows):
    k, mask, y, on, block = problem(3, rows)
    y = np.where(on, y, 0)
    scale = np.sqrt((np.abs(y) ** 2).mean())
    window = {"window_h": 5, "window_w": 3} if not rows else {"window_h": 3, "window_w": 5}
    got = upright(solve(k, mask, kernel="polynomial", lam=LAM, **window), rows)
    origins = whole(on.shape, (5, 3), block)
    want = scale * grappa(y / scale, on, (5, 3), origins, products)
    err = error(got, want)
    print(f"grappa polynomial rows={rows}: {err:.2e} against numpy")
    assert err < 1e-5
    assert np.array_equal(got[:, on], (k[0].mT if rows else k[0]).numpy()[:, on])
    few = scale * grappa(y / scale, on, (5, 3), origins, lambda *a: products(*a, kinds=(None, 0)))
    assert error(got, few) > 1e-3, "without the products of neighbours"


def test_products_across_the_lines_are_another_kernel():
    k, mask, y, on, block = problem(3)
    y = np.where(on, y, 0)
    scale = np.sqrt((np.abs(y) ** 2).mean())
    got = upright(solve(k, mask, kernel="polynomial", lam=LAM, window_h=3, window_w=5), False)
    fit = whole(on.shape, (3, 5), block)
    want, across = (
        scale * grappa(y / scale, on, (3, 5), fit, lambda *a, x=x: products(*a, axis=x))
        for x in (0, 1)
    )
    assert error(got, want) < 1e-5 < 1e-3 < error(got, across)


@pytest.mark.parametrize("rows", [False, True])
def test_high_pass_is_a_filter_before_the_fit_and_its_inverse_after(rows):
    k, mask, y, on, block = problem(4, rows)
    c, w = 5.0, 1.5
    at = np.arange(28) - 14
    # Huang 2008: 1 - L, L = 1 / (1 + e^((k - c) / w)) - 1 / (1 + e^((k + c) / w)).
    gain = 1 - 1 / (1 + np.exp((at - c) / w)) + 1 / (1 + np.exp((at + c) / w))
    want = grappa(y * gain, on, (5, 5), whole(on.shape, (5, 5), block)) / gain
    r = solve(k, mask, high_pass=c, high_pass_width=w, lam=LAM)
    got = upright(r, rows)
    err = error(got, want)
    print(f"grappa high_pass rows={rows}: {err:.2e} against numpy")
    assert err < 1e-5 and r.info["quality"]["g_factor_p95"]["value"] is None
    assert np.array_equal(got[:, on], (k[0].mT if rows else k[0]).numpy()[:, on])
    assert error(got, grappa(y, on, (5, 5), whole(on.shape, (5, 5), block))) > 1e-3


def refitted(y, on, block, rounds, shrink):
    """Zhao and Hu 2007: the kernels fitted again at every measured sample on measured and filled
    ones; ``F_n`` over ``shrink F_(n-1)`` damps the step. Returns the last ``F_n`` before that."""
    x, last = grappa(y, on, (5, 5), whole(on.shape, (5, 5), block)), None
    origins = [p for p in whole(on.shape, (5, 5)) if on[p]]
    for _ in range(rounds):
        new = grappa(np.where(on, y, 0), on, (5, 5), origins, seen=x)
        change = np.linalg.norm(new - x) / np.linalg.norm(x)
        part = 1 if last is None else min(1, shrink * last / change)
        x, last = (1 - part) * x + part * new, part * change
    return x, change


@pytest.mark.parametrize("rows", [False, True])
def test_refits_are_the_numpy_iteration(rows):
    k, mask, y, on, block = problem(4, rows)
    for rounds in (1, 4):
        r = solve(k, mask, refits=rounds, refit_shrink=0.4, lam=LAM)
        want, change = refitted(y, on, block, rounds, 0.4)
        err = error(upright(r, rows), want)
        print(f"grappa {rounds} refits rows={rows}: {err:.2e} against numpy, change {change:.2e}")
        assert err < 1e-5
        assert float(r.info["residual"][0]) == pytest.approx(change, rel=1e-3)
        assert int(r.info["iterations"][0]) == rounds and r.status() == ["max_iter"]


def test_refits_stop_and_leave_a_stopped_item_alone():
    k = torch.cat([noisy(h=20, w=28, noise=n)[0] for n in (0.0, 0.05)])
    mask = columns(28, 2, 12, 20)
    r = solve(k, mask, refits=40)
    # The noisy item came to rest by its damping alone.
    assert r.status() == ["converged", "max_iter"]
    assert r.info["residual"][0] < 5e-4 < r.info["residual"][1]
    assert (r.info["iterations"] < 40).all()
    for i in range(2):
        one = solve(k[i], mask, refits=40, threads=1).outputs["kspace"]
        assert torch.equal(one, r.outputs["kspace"][i])


def test_an_item_that_only_the_damping_stopped_is_not_converged():
    """Halving the change at every refit brings any iteration to rest in a few rounds."""
    mask = columns(48, 2, 14, 48)
    k = torch.cat([noisy(h=48, w=48, noise=n)[0] for n in (0.0, 0.2)])
    r = solve(k, mask, refits=60, refit_shrink=0.5, strict=False)
    assert (r.info["iterations"] < 60).all(), "both came to rest"
    assert r.status() == ["converged", "max_iter"]
    assert r.info["residual"][0] < 5e-4 < 1e-2 < r.info["residual"][1]


@pytest.mark.parametrize("rows", [False, True])
def test_products_end_with_their_line(rows):
    """K-space as strong at the ends of the lines as at their middle."""
    g = torch.Generator().manual_seed(5)
    k = torch.randn(1, 3, 20, 28, dtype=torch.complex64, generator=g)
    mask = columns(28, 2, 12, 20)
    y, on, block = wide(k[0]), mask.numpy() != 0, slice(8, 21)
    if rows:
        k, mask = k.mT.contiguous(), mask.T.contiguous()
    window = {"window_h": 5, "window_w": 3} if not rows else {"window_h": 3, "window_w": 5}
    got = upright(solve(k, mask, kernel="polynomial", lam=LAM, strict=False, **window), rows)
    y = np.where(on, y, 0)
    scale = np.sqrt((np.abs(y) ** 2).mean())
    want = scale * grappa(y / scale, on, (5, 3), whole(on.shape, (5, 3), block), products)
    err = error(got, want)
    print(f"grappa polynomial, white k-space, rows={rows}: {err:.2e} against numpy")
    assert err < 1e-5


def test_the_defaults_are_plain_grappa():
    k, mask, *_ = problem()
    plain = solve(k, mask)
    said = solve(k, mask, kernel="linear", refits=0, high_pass=None)
    assert torch.equal(plain.outputs["kspace"], said.outputs["kspace"])
    assert plain.info["quality"]["g_factor_p95"]["value"] > 0
    y, on, block = problem()[2:]
    want = grappa(y, on, (5, 5), whole(on.shape, (5, 5), block))
    assert error(plain.outputs["kspace"][0].numpy(), want) < 1e-5


def test_items_with_masks_of_their_own_and_refusals():
    k, _ = noisy(items=2, h=20, w=28, noise=0.02)
    masks = torch.stack([columns(28, 2, 12, 20), columns(28, 3, 14, 20)])
    variants: tuple[dict[str, Any], ...]
    variants = ({"kernel": "polynomial"}, {"high_pass": 5.0}, {"refits": 3})
    for kw in variants:
        many = solvers.solve("grappa", k * masks[:, None], mask=masks, **kw).outputs["kspace"]
        for i in range(2):
            one = solve(k[i], masks[i], threads=1, **kw).outputs["kspace"]
            assert torch.equal(one, many[i]), kw
    mask = masks[0]
    for kw, why in (
        ({"kernel": "cubic"}, "kernel must be one of"),
        ({"kernel": "polynomial", "refits": 1}, "refits take the linear kernel only"),
        ({"refit_shrink": 1.5}, "refit_shrink must be at most 1"),
        ({"high_pass": 13.0, "high_pass_width": 0.1}, "too small to divide by"),
        ({"high_pass": 5.0, "arrays": {"calibration": k[0]}}, "goes with the plain kernel only"),
        ({"refits": 1, "arrays": {"calibration": k[0]}}, "goes with the plain kernel only"),
    ):
        with pytest.raises(ValueError, match=why):
            solve(k, mask, **kw)
    square, _ = noisy(items=2, h=28, w=28, noise=0.02)
    lines = columns(28, 2, 12, 28)
    axes = torch.stack([lines, lines.T])
    with pytest.raises(ValueError, match="along the same axis"):
        solvers.solve("grappa", square * axes[:, None], mask=axes, kernel="polynomial")
    points = mask.clone()
    points[::2, ::4] = 0
    with pytest.raises(ValueError, match="high_pass: the mask is not one of whole lines"):
        solve(k, points, high_pass=5.0)
    with pytest.raises(ValueError, match="need lam > 0"):
        solve(k, mask, kernel="polynomial", lam=0.0, window_h=9, window_w=9)


def test_refits_help_where_the_lines_are_few_and_the_noise_low():
    """The gain of Zhao and Hu is one of that regime; :func:`test_m4raw` shows the other."""
    mask = columns(96, 3, 8, 96)
    k, _ = noisy(coils=8, h=96, w=96, noise=0.0)
    got = [
        rel(rss(solve(k, mask, refits=n, refit_shrink=0.5).outputs["kspace"]), rss(k))
        for n in (0, 1, 5)
    ]
    print(f"grappa R=3, 8 lines, no noise: RSS error {got} after 0, 1 and 5 refits")
    assert got[2] < 0.2 * got[0]


def test_m4raw():
    k, _ = m4raw()
    full = rss(k)
    kinds: tuple[dict[str, Any], ...] = (
        {},
        {"kernel": "polynomial"},
        {"high_pass": 13.0},
        {"refits": 5},
    )
    errors = {}
    for r, acs in ((2, 24), (3, 32)):
        mask = columns(256, r, acs, 256)
        zero = rel(rss(k * mask), full)
        for kw in kinds:
            got = rel(rss(solve(k, mask, **kw).outputs["kspace"]), full)
            errors[r, next(iter(kw), "plain")] = got / zero
            print(f"grappa {kw} M4Raw R={r}, {acs} lines: RSS error {got:.4f}, zero {zero:.4f}")
    assert all(e < 0.75 for (r, _), e in errors.items() if r == 2)
    # At R=3 four coils are too few for the plain kernel, which the refits start from.
    assert errors[3, "high_pass"] < errors[3, "kernel"] < 0.95 < 1 < errors[3, "plain"]


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
@pytest.mark.parametrize("kw", [{"kernel": "polynomial"}, {"high_pass": 5.0}, {"refits": 4}])
def test_cuda_agrees_with_the_host(kw):
    k, _ = noisy(items=3, coils=5, h=36, w=48, noise=0.02)
    mask = columns(48, 3, 16, 36)
    host = solve(k, mask, **kw)
    dev = solvers.solve("grappa", (k * mask).cuda(), mask=mask.cuda(), **kw)
    err = peak(dev.outputs["kspace"].cpu(), host.outputs["kspace"])
    print(f"grappa {kw}: cuda against host {err:.2e}")
    assert err < 1e-4 and dev.status() == host.status()
