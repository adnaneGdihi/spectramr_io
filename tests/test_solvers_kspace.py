"""The calibrated k-space methods of ``spectramr_io.solvers``: ``solver:grappa`` and
``solver:spirit`` against float64 NumPy fits written from their definitions, on M4Raw and on
synthetic data, and CUDA against the host.
"""

import contextlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, m4raw, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
H = W = 256


def uniform(h, w, r, acs):
    """Every ``r``-th column and ``acs`` columns about the centre, ``(h, w)``."""
    m = torch.zeros(h, w)
    m[:, ::r] = 1
    m[:, w // 2 - acs // 2 : w // 2 + acs // 2] = 1
    return m


def lattice(h, w, acs, shift):
    """A 2 x 2 lattice, its odd lines shifted by ``shift`` (CAIPIRINHA), and a full centre."""
    m = torch.zeros(h, w)
    m[0::4, 0::2] = 1
    m[2::4, shift::2] = 1
    m[h // 2 - acs // 2 : h // 2 + acs // 2, w // 2 - acs // 2 : w // 2 + acs // 2] = 1
    return m


def reference(y, mask, box, window, lam):
    """``(filled, {pattern: W})``: per local sampling pattern of the ``window``, ``W`` minimising
    ``||A W - T||^2 + lam ||A^H A||_F / n ||W||^2`` over the windows inside ``box``, float64."""
    y, mask = y.astype(np.complex128), mask.astype(bool)
    wh, ww = window
    coils = len(y)
    block = y[(slice(None), *box)]
    view = np.lib.stride_tricks.sliding_window_view(block, window, axis=(1, 2))
    cal = view.transpose(1, 2, 3, 4, 0).reshape(-1, wh * ww, coils)
    pad = [(wh // 2, wh // 2), (ww // 2, ww // 2)]
    near, data = np.pad(mask, pad), np.pad(y, [(0, 0), *pad])
    groups = {}
    for i, j in np.argwhere(~mask):
        groups.setdefault(near[i : i + wh, j : j + ww].tobytes(), []).append((i, j))
    out, weights = y * mask, {}
    for key, points in groups.items():
        taps = np.flatnonzero(np.frombuffer(key, bool))
        if not taps.size:
            continue
        a, t = cal[:, taps].reshape(len(cal), -1), cal[:, wh * ww // 2]
        n = a.shape[1]
        ridge = lam * np.linalg.norm(a.conj().T @ a) / n
        lhs = np.concatenate([a, np.sqrt(ridge) * np.eye(n)])
        w = np.linalg.lstsq(lhs, np.concatenate([t, np.zeros((n, coils))]), rcond=None)[0]
        src = np.stack(
            [
                data[:, i : i + wh, j : j + ww].reshape(coils, -1)[:, taps].T.ravel()
                for i, j in points
            ]
        )
        rows, cols = np.array(points).T
        out[:, rows, cols] = (src @ w).T
        weights[key] = (points, src, w)
    return out, weights


def centre_columns(mask):
    line = mask.numpy().astype(bool).all(0)
    a = b = len(line) // 2
    while line[a - 1]:
        a -= 1
    while line[b + 1]:
        b += 1
    return slice(None), slice(a, b + 1)


def rss(k):
    return fft2c(k, inverse=True).abs().square().sum(-3).sqrt()


def error(a, b):
    return float((a - b).norm() / b.norm())


def test_grappa_on_m4raw_is_the_numpy_fit_and_beats_zero_filling():
    k, _ = m4raw()
    mask = uniform(H, W, 2, 24)
    r = solvers.solve("grappa", k * mask, mask=mask)
    assert r.status() == ["converged"] and r.info["parameters"]["window_h"] is None
    assert torch.equal(r.outputs["kspace"][..., mask.bool()], k[..., mask.bool()])
    ref, weights = reference(k[0].numpy(), mask.numpy(), centre_columns(mask), (5, 5), 0.01)
    holes = ~mask.bool()
    filled = rel(r.outputs["kspace"][0][:, holes], torch.from_numpy(ref)[:, holes])
    worst, read = 0.0, 0
    for points, src, w in weights.values():
        # Weights can only be read back from points whose sources span the unknowns.
        if len(points) < 2 * src.shape[1] or np.linalg.cond(src) > 1e3:
            continue
        read += 1
        rows, cols = np.array(points).T
        ours = np.linalg.lstsq(
            src, r.outputs["kspace"][0].numpy()[:, rows, cols].T.astype(complex), rcond=None
        )
        worst = max(worst, float(np.linalg.norm(ours[0] - w) / np.linalg.norm(w)))
    truth = rss(k)
    zero, got = error(rss(k * mask), truth), error(rss(r.outputs["kspace"]), truth)
    q = r.info["quality"]
    print(
        f"grappa M4Raw R=2: filled {filled:.2e}, weights {worst:.2e} against numpy ({read} patterns); RSS error "
        f"{got:.4f}, zero-filled {zero:.4f}; {len(weights)} patterns; {q}"
    )
    assert filled < 1e-5
    assert read and worst < 1e-4
    assert got < zero
    assert q["holes_without_sources"]["ok"] and q["calibration_equations_per_unknown"]["ok"]


def test_grappa_recovers_predictable_kspace():
    g = np.random.default_rng(0)
    h, w = 64, 48
    x, s = ((g.standard_normal(n) + 1j * g.standard_normal(n)) for n in ((h, w), (4, 3, 3)))
    full = sum(
        s[:, a, b, None, None] * np.roll(x, (a - 1, b - 1), (0, 1))
        for a in range(3)
        for b in range(3)
    )
    full = torch.from_numpy(full.astype(np.complex64))
    mask = uniform(h, w, 2, 16)
    r = solvers.solve("grappa", full * mask, mask=mask, lam=1e-10)
    inner = torch.zeros(h, w, dtype=torch.bool)
    inner[2:-2, 2:-2] = True
    inner &= ~mask.bool()
    err = rel(r.outputs["kspace"][:, inner], full[:, inner])
    print(f"grappa exact recovery: {err:.2e}")
    assert err < 1e-4


@pytest.mark.parametrize("shift", [0, 1])
def test_a_2d_lattice_and_caipi_pattern_is_fitted_pattern_by_pattern(shift):
    k, _ = synthetic(items=1, coils=8, h=64, w=64)
    mask = lattice(64, 64, 24, shift)
    r = solvers.solve("grappa", k * mask, mask=mask, window_h=5, window_w=5)
    box = (slice(20, 44), slice(20, 44))
    ref, weights = reference(k[0].numpy(), mask.numpy(), box, (5, 5), 0.01)
    holes = ~mask.bool()
    filled = rel(r.outputs["kspace"][0][:, holes], torch.from_numpy(ref)[:, holes])
    truth = rss(k)
    zero, got = error(rss(k * mask), truth), error(rss(r.outputs["kspace"]), truth)
    print(
        f"grappa lattice shift {shift}: {filled:.2e}, {len(weights)} patterns, {got:.3f} < {zero:.3f}"
    )
    assert filled < 1e-4
    assert got < zero


def test_each_slice_takes_its_own_mask_and_shape():
    k, _ = synthetic(items=3)
    masks = torch.stack([uniform(64, 48, 2, 12), uniform(64, 48, 3, 14), uniform(64, 48, 2, 8)])
    whole = solvers.solve(
        "grappa", k[:, None] * masks[:, None, None], mask=masks[:, None], threads=4
    )
    assert whole.outputs["kspace"].shape == (3, 1, 4, 64, 48)
    for i in range(3):
        one = solvers.solve("grappa", k[i] * masks[i], mask=masks[i], threads=1)
        assert torch.equal(one.outputs["kspace"], whole.outputs["kspace"][i, 0])


def test_grappa_refusals_and_quality():
    k, maps = synthetic()
    mask = uniform(64, 48, 2, 12)
    with pytest.raises(ValueError, match="grappa: does not read maps"):
        solvers.solve("grappa", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="grappa: requires mask"):
        solvers.solve("grappa", k)
    with pytest.raises(ValueError, match="window_w must be odd"):
        solvers.solve("grappa", k, mask=mask, window_w=4)
    with pytest.raises(ValueError, match="smaller than the window"):
        solvers.solve("grappa", k, mask=uniform(64, 48, 2, 2), window_w=9)
    with pytest.raises(ValueError, match="holes_without_sources"):
        solvers.solve("grappa", k, mask=uniform(64, 48, 6, 6), window_w=5)


def spirit_kernels(y, box, lam=0.01):
    """``w[c]`` ``(C, 5, 5)``: coil ``c`` from the window of all coils but its own centre."""
    block = y[(slice(None), *box)].astype(np.complex128)
    view = np.lib.stride_tricks.sliding_window_view(block, (5, 5), axis=(1, 2))
    cal = view.transpose(1, 2, 0, 3, 4).reshape(-1, len(y) * 25)
    out = []
    for c in range(len(y)):
        own = c * 25 + 12
        a, t = np.delete(cal, own, axis=1), cal[:, own]
        n = a.shape[1]
        ridge = lam * np.linalg.norm(a.conj().T @ a) / n
        lhs = np.concatenate([a, np.sqrt(ridge) * np.eye(n)])
        w = np.linalg.lstsq(lhs, np.concatenate([t, np.zeros(n)]), rcond=None)[0]
        out.append(np.insert(w, own, -1).reshape(len(y), 5, 5))
    return out  # the -1 makes each row of G - I


def residual(x, weights):
    """``||(G - I) x||``, the sums periodic."""
    x = x.astype(np.complex128)
    taps = [(a, b) for a in range(5) for b in range(5)]
    r = [
        sum(
            w[k, a, b] * np.roll(x[k], (2 - a, 2 - b), (0, 1))
            for k in range(len(x))
            for a, b in taps
        )
        for w in weights
    ]
    return np.linalg.norm(np.stack(r))


def gradient(x, weights, free):
    """``free (G - I)^H (G - I) x``, the sums periodic."""
    x = x.astype(np.complex128)
    taps = [(a, b) for a in range(5) for b in range(5)]
    coils = range(len(x))
    r = [
        sum(w[k, a, b] * np.roll(x[k], (2 - a, 2 - b), (0, 1)) for k in coils for a, b in taps)
        for w in weights
    ]
    return (
        np.stack(
            [
                sum(
                    np.conj(w[k, a, b]) * np.roll(r[c], (a - 2, b - 2), (0, 1))
                    for c, w in enumerate(weights)
                    for a, b in taps
                )
                for k in coils
            ]
        )
        * free
    )


def test_spirit_on_m4raw_solves_the_numpy_equations_and_beats_zero_filling():
    k, _ = m4raw()
    mask = uniform(H, W, 2, 24)
    y = k * mask
    r = solvers.solve("spirit", y, mask=mask)
    x = r.outputs["kspace"]
    assert torch.equal(x[..., mask.bool()], k[..., mask.bool()])
    weights = spirit_kernels(k[0].numpy(), centre_columns(mask))
    free = 1 - mask.numpy()
    start = np.linalg.norm(gradient(y[0].numpy(), weights, free))
    end = float(np.linalg.norm(gradient(x[0].numpy(), weights, free)) / start)
    truth = rss(k)
    zero, got = error(rss(y), truth), error(rss(x), truth)
    print(
        f"spirit M4Raw R=2: numpy normal residual {end:.2e} (reported {r.info['residual'].item():.2e}, "
        f"{int(r.info['iterations'])} iterations); RSS error {got:.4f}, zero-filled {zero:.4f}"
    )
    assert end == pytest.approx(float(r.info["residual"]), rel=0.05, abs=2e-6)
    assert got < zero


@pytest.mark.parametrize(("h", "w"), [(64, 48), (45, 35)])
def test_spirit_with_a_weighted_data_term_is_stationary_and_refuses_small_blocks(h, w):
    k, _ = synthetic(items=1, h=h, w=w)
    mask = uniform(h, w, 2, 16)
    y = k * mask
    r = solvers.solve("spirit", y, mask=mask, dc_weight=1.0, max_iter=200, tol=1e-6, check_every=1)
    x = r.outputs["kspace"][0].numpy()
    weights = spirit_kernels(k[0].numpy(), centre_columns(mask))
    m = mask.numpy()
    grad = gradient(x, weights, 1) + m * (x - y[0].numpy())
    end = np.linalg.norm(grad) / np.linalg.norm(y[0].numpy())
    print(f"spirit soft data term: numpy gradient {end:.2e}, {r.status()}")
    assert end < 1e-5
    # The reported objective, from the periodic sums: ||(G - I) x||^2 + w ||M x - y||^2.
    want = residual(x, weights) ** 2 + np.linalg.norm(m * x - y[0].numpy()) ** 2
    assert float(r.info["objective"]) == pytest.approx(want, rel=1e-3)
    with pytest.raises(ValueError, match="windows of 5 x 5"):
        solvers.solve("spirit", y, mask=uniform(h, w, 2, 4))
    with pytest.raises(ValueError, match="window_h must be odd"):
        solvers.solve("spirit", y, mask=mask, window_h=4)


@CUDA
@pytest.mark.parametrize("name", ["grappa", "spirit"])
def test_cuda_agrees_with_the_host(name):
    cases = [(synthetic(items=3, coils=6, h=64, w=48)[0], uniform(64, 48, 2, 14), {})]
    cases.append((synthetic(items=2, coils=4, h=45, w=36)[0], lattice(45, 36, 16, 1), {}))
    k, _ = synthetic(items=2)
    cases.append((k, torch.stack([uniform(64, 48, 2, 12), uniform(64, 48, 3, 14)]), {}))
    if name == "spirit":
        cases.append((k, uniform(64, 48, 2, 14), {"dc_weight": 0.5}))
    with contextlib.suppress(pytest.skip.Exception):
        cases.append((m4raw((3, 8))[0], uniform(H, W, 2, 24), {}))
    for k, mask, kw in cases:
        host = solvers.solve(name, k * mask.unsqueeze(-3), mask=mask, **kw)
        dev = solvers.solve(name, (k * mask.unsqueeze(-3)).cuda(), mask=mask.cuda(), **kw)
        assert dev.outputs["kspace"].is_cuda and dev.status() == host.status()
        err = max(
            peak(d, h)
            for d, h in zip(dev.outputs["kspace"].cpu(), host.outputs["kspace"], strict=True)
        )
        print(f"{name} {tuple(k.shape)}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= 1e-4
        for key in ("residual", "data_residual", "objective", "iterations"):
            a, b = dev.info[key].cpu(), host.info[key]
            assert torch.allclose(a, b, rtol=1e-2, atol=1e-6, equal_nan=True), (key, a, b)
