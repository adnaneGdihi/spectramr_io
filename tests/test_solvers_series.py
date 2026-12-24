"""The methods with differences along the frames (``grasp``, ``xd_grasp``, ``complex_difference``,
``kt_slr``): against a float64 ADMM over explicit matrices, ``grasp`` against BART's ``pics -R T``
and each frame alone. CUDA against the host is in ``test_solvers_dynamic_cuda.py``."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import (
    Dense,
    exact,
    grasp,
    lattice,
    moving,
    radial_problem,
    scattered_problem,
)
from _lowrank_problems import bart
from _series_problems import (
    admm,
    cartesian_system,
    clip_rows,
    difference,
    objective,
    radial_system,
    soft,
    svt,
)
from _solver_problems import rel
from spectramr_io import solvers

ABSOLUTE = {"lambda_scale": "absolute", "max_iter": 6000, "tol": 0.0}


def scale_of(b):
    return float(np.abs(b).max())


def held(name, got, twice, a, y, terms, image=None):
    """``got`` reaches the ADMM's objective, ``twice`` (every weight doubled) misses it, and the
    reported objective is the true one. ``image`` bounds the distance to the minimiser where the
    data determine it."""
    b = a.conj().T @ y
    want = admm(a, b, terms)
    x, other = (r.image.numpy().astype(np.complex128).ravel() for r in (got, twice))
    best, own = objective(a, y, terms, want), objective(a, y, terms, x)
    missed = objective(a, y, terms, other) / best - 1
    said = float(got.info["objective"].flatten()[0])
    err = np.linalg.norm(x - want) / np.linalg.norm(want)
    print(
        f"{name}: objective gap {own / best - 1:.1e}, image {err:.1e}; twice the weight {missed:.1e}"
    )
    assert abs(own - best) < 1e-4 * best
    assert missed > 1e-3
    assert image is None or err < image
    assert said == pytest.approx(own, rel=1e-4)


def test_xd_grasp_reaches_the_minimum_of_a_dense_admm():
    k, maps, traj, _ = radial_problem(frames=6, spokes=6, h=12, w=10)
    a, y = radial_system(traj, maps), k.numpy().astype(np.complex128).ravel()
    lam = 0.02 * scale_of(a.conj().T @ y)
    n = 120
    frame = np.kron(np.eye(2), np.kron(difference(3), np.eye(n)))
    state = np.kron(difference(2, cyclic=True), np.eye(3 * n))
    terms = [(frame, *soft(lam)), (state, *soft(0.5 * lam))]
    r, twice = (
        solvers.solve(
            "xd_grasp",
            k.unflatten(0, (2, 3)),
            maps=maps,
            arrays={"trajectory": traj.unflatten(0, (2, 3))},
            lam=f * lam,
            lam_motion=f * 0.5 * lam,
            boundary_motion="periodic",
            **ABSOLUTE,
        )
        for f in (1, 2)
    )
    assert r.image.shape == (2, 3, 12, 10)
    assert float(r.info["lambda_motion"].max()) == pytest.approx(0.5 * lam)
    assert r.info["lambda_sparse"].isnan().all()
    held("xd_grasp", r, twice, a, y, terms)


@pytest.mark.parametrize("cyclic", [False, True])
def test_grasp_reaches_the_minimiser_of_a_dense_admm(cyclic):
    k, maps, traj, _ = scattered_problem()
    a, y = radial_system(traj, maps), k.numpy().astype(np.complex128).ravel()
    lam = 0.02 * scale_of(a.conj().T @ y)
    terms = [(np.kron(difference(4, cyclic), np.eye(120)), *soft(lam))]
    kw = ABSOLUTE | {"max_iter": 3000, "boundary": "periodic" if cyclic else "neumann"}
    r, twice = (grasp(k, maps, traj, lam=f * lam, **kw) for f in (1, 2))
    held(f"grasp cyclic={cyclic}", r, twice, a, y, terms, image=1e-4)


def test_complex_difference_reaches_the_minimum_of_a_dense_admm():
    """The encodings share the lines between them: on the same lines of both, the common part of
    the images is undetermined (condition 2e4) and the minimiser its noise. The two images differ:
    of equal ones, any weight above the right one has the same minimiser."""
    _, _, maps, truth = moving(frames=4, h=16, w=12)
    truth = truth[:2]
    assert not torch.equal(truth[0], truth[1])
    mask = lattice(2, 12, 2, h=16)
    g = torch.Generator().manual_seed(1)
    k = Dense(maps[:1] * truth[:, None], torch.ones(2, 16, 12), maps).forward(
        truth.to(torch.complex128)
    )
    k = (k + 0.01 * torch.randn(k.shape, dtype=k.dtype, generator=g)) * mask[:, None]
    k = k.to(torch.complex64)
    a, y = cartesian_system(mask, maps), k.numpy().astype(np.complex128).ravel()
    lam = 0.02 * scale_of(a.conj().T @ y)
    terms = [(np.kron(difference(2), np.eye(192)), *soft(lam))]
    kw = {"mask": mask, "maps": maps} | ABSOLUTE
    r, twice = (solvers.solve("complex_difference", k, lam=f * lam, **kw) for f in (1, 2))
    held("complex_difference", r, twice, a, y, terms, image=1e-5)


@pytest.mark.parametrize("cyclic", [False, True])
def test_kt_slr_reaches_the_minimum_of_a_dense_admm(cyclic):
    e, h, w = 4, 12, 10
    k, mask, maps, _ = moving(frames=e, h=h, w=w, noise=0.01)
    a, y = cartesian_system(mask, maps), k.numpy().astype(np.complex128).ravel()
    top = scale_of(a.conj().T @ y)
    low, sparse, weight = 0.3 * top, 0.02 * top, 2.0
    one = np.eye
    d = np.concatenate(
        [
            np.kron(one(e), np.kron(difference(h, cyclic), one(w))),
            np.kron(one(e * h), difference(w, cyclic)),
            np.sqrt(weight) * np.kron(difference(e, cyclic), one(h * w)),
        ]
    )
    terms = [(one(e * h * w), *svt(low, e)), (d, *clip_rows(sparse, 3))]
    r, twice = (
        solvers.solve(
            "kt_slr",
            k,
            mask=mask,
            maps=maps,
            lam_low_rank=f * low,
            lam_sparse=f * sparse,
            temporal_weight=weight,
            boundary="periodic" if cyclic else "neumann",
            **ABSOLUTE,
        )
        for f in (1, 2)
    )
    assert float(r.info["lambda_sparse"].max()) == pytest.approx(sparse)
    held(f"kt_slr cyclic={cyclic}", r, twice, a, y, terms)


def test_it_agrees_with_barts_temporal_tv():
    """On what the samples see. Seven spokes leave part of the image undetermined, where both walk
    towards a far minimiser for as long as they run (20 x 16, 4 frames: still 0.3 % above a dense
    ADMM's objective after 20000 iterations of either), so the images are not compared, and neither is a
    reference: ``test_grasp_reaches_the_minimiser_of_a_dense_admm`` has one."""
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
    a, y = radial_system(traj, maps), k.numpy().astype(np.complex128).ravel()
    terms = [(np.kron(difference(e, cyclic=True), np.eye(h * w)), *soft(lam))]
    theirs, own = (v.numpy().astype(np.complex128).ravel() for v in (ref, ours.image))
    err = np.linalg.norm(a @ (own - theirs)) / np.linalg.norm(a @ theirs)
    gap = objective(a, y, terms, own) / objective(a, y, terms, theirs) - 1
    print(f"grasp against BART pics -R T: samples {err:.2e}, objective {gap:+.1e}")
    assert err < 2e-4
    assert gap < 1e-4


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
    # The operator does not depend on the order, but the seeded start of the power iteration does
    # not roll with the frames, so the bound and the step change a little and with them the iterate.
    k, maps, traj, _ = radial_problem(spokes=40)
    kw = {"lam": 0.01, "max_iter": 200, "tol": 0.0}
    first = grasp(k, maps, traj, boundary="periodic", **kw)
    rolled = grasp(k.roll(1, 0), maps, traj.roll(1, 0), boundary="periodic", **kw)
    a, err = first.image, rel(rolled.image.roll(-1, 0), first.image)
    bounds = [float(r.info["lipschitz"].max()) for r in (first, rolled)]
    print(f"rolled frames: image {err:.1e}, lipschitz {bounds[0]:.1f} and {bounds[1]:.1f}")
    assert err < 1e-5
    c = grasp(k, maps, traj, **kw).image
    assert rel(c, a) > 1e-3


def test_refusals():
    k, maps, traj, _ = radial_problem()
    with pytest.raises(ValueError, match=r"trajectory must be \(\d+, 2, any\) per item"):
        grasp(k, maps, traj[:1], lam=0.01)
    with pytest.raises(ValueError, match="couples the frames"):
        grasp(k[:1], maps, traj[:1], lam=0.01)


def test_xd_grasp_refuses_one_axis_of_frames():
    k, maps, traj, _ = radial_problem(frames=4)
    with pytest.raises(ValueError, match="grasp takes one axis"):
        solvers.solve(
            "xd_grasp",
            k[None],
            maps=maps,
            arrays={"trajectory": traj[None]},
            lam=0.01,
            lam_motion=0.01,
        )
