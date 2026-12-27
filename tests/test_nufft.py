"""``kernels::nufft`` against the exact non-uniform DFT and against the owners' ``torchkbnufft``
(``KbNufft``/``KbNufftAdjoint`` defaults, ``calc_density_compensation_function``): forward and
adjoint errors of both against the exact sum, the difference between them, adjointness, thread
independence, the GIL, a forked child and the refusals."""

from __future__ import annotations

import math
import os
import signal
import threading

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
tkbn = pytest.importorskip("torchkbnufft")

#: Of the exact sum's peak. The native error is the window's truncation (measured <= 3e-5);
#: ``torchkbnufft``'s own error against the exact sum is up to 1.2e-3 (measured).
EXACT_TOL = 1e-4
OWNER_EXACT = 2e-3
#: Native against ``torchkbnufft``, of the owner's peak: bounded by the two errors above.
OWNER_TOL = 2e-3
#: Pipe DCF, relative per sample, against ``calc_density_compensation_function`` (measured 9.5e-4).
DCF_RTOL = 2e-3


def _traj(m: int, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return ((g.random((2, m)) * 2 - 1) * math.pi).astype(np.float32)


def _image(shape, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)


def _exact(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    h, w = x.shape
    n0 = np.arange(h) - h // 2
    n1 = np.arange(w) - w // 2
    kk = k.astype(np.float64)
    ph = kk[0][:, None, None] * n0[None, :, None] + kk[1][:, None, None] * n1[None, None, :]
    return (x[None].astype(np.complex128) * np.exp(-1j * ph)).sum((1, 2))


def _forward(k, x, threads=None):
    out = np.empty((*x.shape[:-2], k.shape[1]), np.complex64)
    native.nufft2d_forward_into(k, np.ascontiguousarray(x), out, threads=threads)
    return out


def _adjoint(k, y, shape, weights=None, threads=None):
    out = np.empty((*y.shape[:-1], *shape), np.complex64)
    native.nufft2d_adjoint_into(k, np.ascontiguousarray(y), out, weights=weights, threads=threads)
    return out


def _owner_forward(k, x):
    op = tkbn.KbNufft(im_size=x.shape)
    return op(torch.from_numpy(x)[None, None], torch.from_numpy(k))[0, 0].numpy()


def _owner_adjoint(k, y, shape):
    op = tkbn.KbNufftAdjoint(im_size=shape)
    return op(torch.from_numpy(y)[None, None], torch.from_numpy(k))[0, 0].numpy()


def _err(got, want) -> float:
    return float(np.abs(got - want).max() / np.abs(want).max())


@pytest.mark.parametrize(("h", "w", "m"), [(9, 13, 300), (16, 16, 400), (15, 12, 250)])
def test_forward_and_adjoint_against_the_exact_sum_and_the_owner(h, w, m) -> None:
    k, x, y = _traj(m, h), _image((h, w), w), _image((m,), m)
    exact = _exact(x, k)
    got, owner = _forward(k, x), _owner_forward(k, x)
    assert _err(got, exact) <= EXACT_TOL
    assert _err(owner, exact) <= OWNER_EXACT
    assert _err(got, owner) <= OWNER_TOL
    n0 = np.arange(h)[:, None] - h // 2
    n1 = np.arange(w)[None, :] - w // 2
    kk = k.astype(np.float64)
    adj_exact = np.einsum(
        "j,jab->ab", y.astype(np.complex128),
        np.exp(1j * (kk[0][:, None, None] * n0 + kk[1][:, None, None] * n1)),
    )  # fmt: skip
    adj, adj_owner = _adjoint(k, y, (h, w)), _owner_adjoint(k, y, (h, w))
    assert _err(adj, adj_exact) <= EXACT_TOL
    assert _err(adj, adj_owner) <= OWNER_TOL


def test_adjointness() -> None:
    k, x, y = _traj(700, 1), _image((3, 20, 17), 2), _image((3, 700), 3)
    ax, ahy = _forward(k, x), _adjoint(k, y, (20, 17))
    lhs = np.vdot(y.astype(np.complex128), ax.astype(np.complex128))
    rhs = np.vdot(ahy.astype(np.complex128), x.astype(np.complex128))
    assert abs(lhs - rhs) <= 1e-5 * abs(lhs)


@pytest.mark.parametrize("pattern", ["radial", "spiral"])
def test_owner_trajectories_match_the_owner(pattern) -> None:
    from spectramr.infrastructure.physics.trajectories import TrajectoryFactory

    kw = {"num_spokes": 16} if pattern == "radial" else {"num_arms": 6}
    k, dcf = getattr(TrajectoryFactory, f"get_{pattern}_trajectory")((40, 36), **kw)
    k, dcf = k.numpy(), dcf.numpy()
    x = _image((2, 40, 36), 5)
    owner = tkbn.KbNufft(im_size=(40, 36))(torch.from_numpy(x)[None], torch.from_numpy(k))[0]
    assert _err(_forward(k, x), owner.numpy()) <= OWNER_TOL
    y = owner.numpy()
    adj = tkbn.KbNufftAdjoint(im_size=(40, 36))(
        torch.from_numpy(y * dcf)[None], torch.from_numpy(k)
    )[0].numpy()
    assert _err(_adjoint(k, y, (40, 36), weights=dcf), adj) <= OWNER_TOL


def test_pipe_dcf_matches_the_owner() -> None:
    from spectramr.infrastructure.physics.trajectories import TrajectoryFactory

    k, _ = TrajectoryFactory.get_spiral_trajectory((32, 28), num_arms=4, num_turns=2.0)
    want = tkbn.calc_density_compensation_function(ktraj=k, im_size=(32, 28), num_iterations=10)
    got = native.nufft2d_dcf(k.numpy(), 32, 28, 10)
    want = want.reshape(-1).numpy()
    assert float(np.abs(got / want - 1).max()) <= DCF_RTOL


def test_bytes_do_not_depend_on_the_thread_count() -> None:
    k, x, y = _traj(30_000, 7), _image((2, 64, 60), 8), _image((2, 30_000), 9)
    wt = np.abs(_traj(30_000, 10)[0])
    f1, f4 = _forward(k, x, threads=1), _forward(k, x, threads=4)
    a1 = _adjoint(k, y, (64, 60), weights=wt, threads=1)
    a4 = _adjoint(k, y, (64, 60), weights=wt, threads=4)
    assert f1.tobytes() == f4.tobytes() and a1.tobytes() == a4.tobytes()


def test_call_releases_the_gil() -> None:
    k, y = _traj(200_000, 1), _image((4, 200_000), 2)
    ticks, done = [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(1)

    t = threading.Thread(target=tick)
    t.start()
    _adjoint(k, y, (256, 256), threads=1)
    done.set()
    t.join()
    assert len(ticks) > 10


def test_runs_in_a_forked_child_after_the_parent_ran_it() -> None:
    k, x = _traj(20_000, 3), _image((96, 96), 4)
    want = _forward(k, x, threads=4)
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = _forward(k, x, threads=4).tobytes() == want.tobytes()
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"


@pytest.mark.parametrize("bad", [np.nan, np.inf, 3.2, -7.0])
def test_bad_trajectory_values_raise(bad) -> None:
    k = _traj(10, 1)
    k[1, 4] = bad
    with pytest.raises(ValueError, match=r"\[-pi, pi\]"):
        _forward(k, _image((8, 8), 1))


def test_bad_shapes_and_overlap_raise() -> None:
    k, x = _traj(10, 1), _image((8, 8), 1)
    with pytest.raises(ValueError):
        native.nufft2d_forward_into(k, x, np.empty((11,), np.complex64))
    with pytest.raises(ValueError, match="2, M"):
        native.nufft2d_forward_into(k[:1], x, np.empty((10,), np.complex64))
    with pytest.raises(ValueError):
        native.nufft2d_adjoint_into(k, _image((10,), 2), np.empty((8, 8), np.complex64),
                                    weights=np.ones(9, np.float32))  # fmt: skip
    with pytest.raises(ValueError, match="narrower"):
        _forward(k, _image((2, 2), 1))
    buf = np.zeros(64, np.complex64)
    with pytest.raises((TypeError, ValueError), match=r"borrowed|overlap"):
        native.nufft2d_adjoint_into(k, buf[:10], buf.reshape(8, 8))
