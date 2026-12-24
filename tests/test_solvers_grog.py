"""``solver:grog`` on samples of an exactly known shift operator, against a float64 NumPy gridding
on a noisy calibration block, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import peak
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)

C, H, W = 4, 24, 20


def signal(kh, kw, seed=0, spread=0.7):
    """``(C, n)``: ``s(k) = V diag(exp(i (th kh + tw kw))) b``, for which ``s(k + d) = G^d s(k)``
    holds for any real ``d``."""
    g = np.random.default_rng(seed)
    v = g.standard_normal((C, C)) + 1j * g.standard_normal((C, C)) + 3 * np.eye(C)
    b = g.standard_normal(C) + 1j * g.standard_normal(C)
    th = np.linspace(-spread, spread, C)
    tw = g.permutation(np.linspace(-0.7, 0.8, C) * spread)
    return v @ (np.exp(1j * (np.outer(th, kh) + np.outer(tw, kw))) * b[:, None])


def tensor(a, dtype):
    return torch.from_numpy(np.ascontiguousarray(a).astype(dtype))


def problem(seed=0, m=700, noise=0.0, spread=0.7):
    """``(samples, trajectory, calibration)`` of one item; k in grid units from the centre."""
    g = np.random.default_rng(100 + seed)
    k = np.stack([g.uniform(-n / 2, n / 2 - 0.6, m) for n in (H, W)])
    rows, cols = np.meshgrid(np.arange(8) - 4, np.arange(9) - 4, indexing="ij")
    cal = signal(rows.ravel(), cols.ravel(), seed, spread).reshape(C, 8, 9)
    cal = cal + noise * (g.standard_normal(cal.shape) + 1j * g.standard_normal(cal.shape))
    traj = 2 * np.pi * k / np.array([[H], [W]])
    y = signal(*k, seed, spread)
    return tensor(y, np.complex64), tensor(traj, np.float32), tensor(cal, np.complex64)


def solve(y, traj, cal, **kw):
    arrays = {"trajectory": traj, "calibration": cal}
    return solvers.solve("grog", y, arrays=arrays, image_shape=(H, W), **kw)


def reference(y, traj, cal):
    """``(kspace, counts)`` in float64: the operators by least squares, one sample at a time."""
    y, traj, cal = (
        t.numpy().astype(np.complex128 if t.is_complex() else np.float64) for t in (y, traj, cal)
    )
    operators = []
    for source, target in ((cal[:, :-1], cal[:, 1:]), (cal[:, :, :-1], cal[:, :, 1:])):
        g = np.linalg.lstsq(source.reshape(C, -1).T, target.reshape(C, -1).T, rcond=None)[0].T
        operators.append(np.linalg.eig(g))
    k = traj * np.array([[H], [W]]) / (2 * np.pi)
    near = np.round(k)
    at = (near.astype(int) + np.array([[H // 2], [W // 2]])) % np.array([[H], [W]])
    out, counts = np.zeros((C, H, W), np.complex128), np.zeros((H, W))
    for s in range(y.shape[1]):
        v = y[:, s]
        for axis in (1, 0):
            values, vectors = operators[axis]
            v = vectors @ (values ** (near[axis, s] - k[axis, s]) * np.linalg.solve(vectors, v))
        out[:, at[0, s], at[1, s]] += v
        counts[at[0, s], at[1, s]] += 1
    return out / np.maximum(counts, 1), counts


@pytest.mark.parametrize("spread", [0.7, 2.8])
def test_samples_of_a_known_operator_are_recovered_on_the_grid(spread):
    y, traj, cal = problem(spread=spread)
    out = solve(y, traj, cal, lam=0.0)
    got, counts = out.outputs["kspace"].numpy(), out.outputs["counts"].numpy()
    rows, cols = np.meshgrid(np.arange(H) - H // 2, np.arange(W) - W // 2, indexing="ij")
    truth = signal(rows.ravel(), cols.ravel(), spread=spread).reshape(C, H, W)
    truth = truth * (counts > 0)
    error = np.abs(got - truth).max() / np.abs(truth).max()
    print(f"grog recovery {error:.2e}, {int((counts > 0).sum())} of {H * W} points")
    assert counts.sum() == y.shape[1]
    assert error < (1e-4 if spread < 1 else 1e-3)


def test_it_is_the_numpy_gridding():
    y, traj, cal = problem(seed=1, noise=0.05)
    out = solve(y, traj, cal, lam=0.0)
    want, counts = reference(y, traj, cal)
    got = out.outputs["kspace"].numpy()
    error = np.abs(got - want).max() / np.abs(want).max()
    print(f"grog against NumPy {error:.2e}")
    assert np.array_equal(out.outputs["counts"].numpy(), counts)
    assert error < 1e-4


def test_items_batches_and_refusals():
    a, b = problem(0), problem(1)
    y = torch.stack([a[0], torch.zeros_like(a[0]), b[0]])
    traj = torch.stack([a[1], a[1], b[1]])
    cal = torch.stack([a[2], a[2], b[2]])
    whole = solve(y, traj, cal)
    assert not whole.outputs["kspace"][1].any()
    for i, item in ((0, a), (2, b)):
        one = solve(*item)
        for name in ("kspace", "counts"):
            assert torch.equal(one.outputs[name], whole.outputs[name][i])
    y, traj, cal = a
    with pytest.raises(ValueError, match="calibration"):
        solve(y, traj, cal[:3])
    with pytest.raises(ValueError, match="fewer shift pairs"):
        solve(y, traj, cal[:, :2, :2])
    flat = cal.clone()
    flat[3] = flat[2]
    with pytest.raises(ValueError, match="singular"):
        solve(y, traj, flat, lam=0.0)
    with pytest.raises(ValueError, match="trajectory"):
        solvers.solve("grog", y, arrays={"calibration": cal}, image_shape=(H, W))


def test_a_shift_without_an_eigendecomposition_is_refused():
    """``Gh`` a Jordan block: ``s(k) = Gh^kh Gw^kw b`` has no fractional powers to trust."""
    gh = np.diag([1, 1, np.exp(0.4j), np.exp(-0.5j)]).astype(complex)
    gh[0, 1] = 1
    gw = np.diag([np.exp(0.2j), np.exp(0.2j), np.exp(0.6j), np.exp(-0.3j)])
    power = np.linalg.matrix_power
    cal = np.stack(
        [power(gh, r) @ power(gw, c) @ np.ones(C) for r in range(-4, 4) for c in range(-4, 5)], 1
    )
    y, traj, _ = problem()
    with pytest.raises(ValueError, match="nearly parallel"):
        solve(y, traj, tensor(cal.reshape(C, 8, 9), np.complex64), lam=0.0)


@CUDA
def test_cuda_agrees_with_the_host():
    a, b = problem(0, noise=0.02), problem(1, noise=0.02)
    y, traj, cal = (torch.stack([p, q]) for p, q in zip(a, b, strict=True))
    host = solve(y, traj, cal)
    dev = solve(y.cuda(), traj.cuda(), cal.cuda())
    for name in ("kspace", "counts"):
        err = peak(dev.outputs[name].cpu(), host.outputs[name])
        print(f"grog {name}: cuda against host {err:.2e}")
        assert err < 1e-5
