"""``grasp`` on golden-angle radial series: against BART's ``pics -R T``, against solving each frame
alone. Its optimality is certified in ``dynamic/tests_grasp.rs``; CUDA against the host is in
``test_solvers_dynamic_cuda.py``."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import exact, grasp, moving, radial_problem
from _lowrank_problems import bart
from _solver_problems import rel
from spectramr_io import solvers


def test_it_agrees_with_barts_temporal_tv():
    k, maps, traj, _ = radial_problem()
    # BART's NUFFT is inaccurate at the edge of k-space (test_solvers_noncart.py): no sample there.
    e, (h, w) = len(k), maps.shape[-2:]
    traj = 0.85 * traj
    k = exact(traj, maps, moving(e)[3])
    scale = float((grasp(k, maps, traj, lam=0.0, max_iter=1, tol=0.0)).info["data_scale"].max())
    lam = 0.02 * scale
    ours = grasp(
        k, maps, traj, lam=lam, lambda_scale="absolute", boundary="periodic", max_iter=4000, tol=0.0
    )
    # Frames are BART's dim 10; its differences are periodic and its NUFFT is A / sqrt(H W).
    t = np.zeros((3, traj.shape[-1], *[1] * 8, e), np.complex64)
    t[0] = (traj[:, 0].numpy().T * h / (2 * np.pi)).reshape(t.shape[1:])
    t[1] = (traj[:, 1].numpy().T * w / (2 * np.pi)).reshape(t.shape[1:])
    y = (k.numpy() / np.sqrt(h * w)).transpose(2, 1, 0)
    y = y.reshape(1, traj.shape[-1], 1, k.shape[1], *[1] * 6, e)
    s = maps[0].permute(1, 2, 0).numpy()[:, :, None, :]
    ref = bart(f"pics -S -w 1 -m -u 0.1 -i 2000 -R T:1024:0:{lam / (h * w)} -t", t, y, s)
    ref = torch.from_numpy(np.ascontiguousarray(ref.reshape(h, w, e).transpose(2, 0, 1)))
    err = rel(ref, ours.image)
    print(f"grasp against BART pics -R T: {err:.2e}")
    assert err < 2e-3


def test_a_moving_object_gains_over_each_frame_alone():
    k, maps, traj, truth = radial_problem()
    alone = solvers.solve(
        "cg_sense_nufft", k, maps=maps, arrays={"trajectory": traj}, mu=1e-3, max_iter=100
    )
    r = grasp(k, maps, traj, lam=0.005, max_iter=1000)
    a, b = rel(alone.image, truth), rel(r.image, truth)
    print(f"moving disc, 7 spokes: grasp {b:.3f}, each frame alone {a:.3f}")
    assert b < 0.7 * a


def test_the_units_of_the_data_change_neither_the_image_nor_the_count():
    k, maps, traj, _ = radial_problem()
    kw = {"lam": 0.01, "tol": 1e-3, "max_iter": 2000}
    one, big = grasp(k, maps, traj, **kw), grasp(1024 * k, maps, traj, **kw)
    assert one.status() == ["converged"]
    assert torch.equal(one.info["iterations"], big.info["iterations"])
    assert rel(big.image / 1024, one.image) < 1e-5


def test_a_cycle_has_no_first_frame():
    k, maps, traj, _ = radial_problem()
    kw = {"lam": 0.01, "max_iter": 200, "tol": 0.0}
    a = grasp(k, maps, traj, boundary="periodic", **kw).image
    b = grasp(k.roll(1, 0), maps, traj.roll(1, 0), boundary="periodic", **kw).image
    assert rel(b.roll(-1, 0), a) < 1e-5
    c = grasp(k, maps, traj, **kw).image
    assert rel(c, a) > 1e-3


def test_refusals():
    k, maps, traj, _ = radial_problem()
    with pytest.raises(ValueError, match="one for each frame"):
        grasp(k, maps, traj[:1], lam=0.01)
    with pytest.raises(ValueError, match="couples the frames"):
        grasp(k[:1], maps, traj[:1], lam=0.01)
