"""The non-Cartesian solvers against the exact non-uniform DFT, a float64 NumPy FISTA, BART's
``pics -t`` and, on CUDA, the host.

``inputs.npz`` of the solver goldens holds M4Raw-derived maps and samples of an exact NDFT;
``$SPECTRAMR_SOLVER_GOLDENS`` points elsewhere. BART runs when ``$BART_TOOLBOX_PATH`` names a build.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _golden import GOLDENS
from _lowrank_problems import bart
from _solver_problems import rel
from spectramr_io import solvers

SOLVER_GOLDENS = Path(os.environ.get("SPECTRAMR_SOLVER_GOLDENS", GOLDENS / "solvers"))
METHODS = ["cg_sense_nufft", "gridding", "l1_wavelet_nufft", "l1_image_nufft"]


@pytest.fixture(scope="module")
def golden():
    if not (SOLVER_GOLDENS / "inputs.npz").exists():
        pytest.skip(f"no solver goldens at {SOLVER_GOLDENS}")
    d, out = np.load(SOLVER_GOLDENS / "inputs.npz"), np.load(SOLVER_GOLDENS / "outputs.npz")
    row = json.loads((SOLVER_GOLDENS / "manifest.json").read_text())["goldens"][
        "cg_sense_nufft_dense"
    ]
    k, maps, traj = (torch.from_numpy(d[f"nufft_{n}"].copy()) for n in ("samples", "maps", "traj"))
    return k, maps, traj.float(), torch.from_numpy(out["cg_sense_nufft_dense"]), row


def assert_same_record(dev, host):
    assert dev.status() == host.status()
    for key in ("iterations", "data_residual", "objective"):
        a, b = dev.info[key].cpu(), host.info[key]
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-6, equal_nan=True)


def ndft(traj, shape):
    n = [np.arange(s) - s // 2 for s in shape]
    r, c = (g.ravel() for g in np.meshgrid(*n, indexing="ij"))
    return np.exp(-1j * (np.outer(traj[0], r) + np.outer(traj[1], c)))


def system(maps, traj):
    e = ndft(traj.double().numpy(), maps.shape[-2:])
    return np.concatenate([e * s.ravel()[None] for s in maps.numpy().astype(np.complex128)])


def run(name, k, maps, traj, device="cpu", **kw):
    kw = {key: v.to(device) if isinstance(v, torch.Tensor) else v for key, v in kw.items()}
    return solvers.solve(
        name, k.to(device), maps=maps.to(device), arrays={"trajectory": traj.to(device)}, **kw
    )


def test_cg_sense_nufft_is_the_dense_golden(golden):
    k, maps, traj, want, row = golden
    mu = row["params"]["mu_abs"]
    r = run("cg_sense_nufft", k, maps, traj, mu=mu, lambda_scale="absolute", max_iter=100, tol=1e-7)
    err = rel(r.image, want)
    print(f"cg_sense_nufft against the dense NDFT golden: {err:.2e}, {r.status()}")
    assert err < row["tolerance"]["rel_l2"]
    a, y = system(maps, traj), k.numpy().astype(np.complex128).ravel()
    x = r.image.numpy().astype(np.complex128).ravel()
    true = np.linalg.norm(a @ x - y) / np.linalg.norm(y)
    assert float(r.info["data_residual"]) == pytest.approx(true, rel=1e-3)
    # algo/power.rs: the estimate (||N^32 v|| / ||v|| sqrt(n) / 0.01)^(1/32) bounds L from above,
    # and ||N^32 v|| <= L^32 ||v||, so it is at most L (sqrt(n) / 0.01)^(1/32).
    top, n = row["params"]["norm_sq"], maps.shape[-2] * maps.shape[-1]
    assert top <= float(r.info["lipschitz"]) <= top * (n**0.5 / 0.01) ** (1 / 32)


def test_gridding_is_the_weighted_exact_adjoint(golden):
    k, maps, traj, _, _ = golden
    m = k.shape[-1]
    w = torch.linalg.vector_norm(traj, dim=0).clamp_min(0.05)
    r = run("gridding", k, maps, traj, weights=w, density="given")
    a = system(maps, traj)
    weights = np.tile(w.numpy(), maps.shape[0]).astype(np.float64)
    want = a.conj().T @ (weights * k.numpy().ravel()) / w.double().sum().item()
    err = rel(r.image, torch.from_numpy(want.reshape(maps.shape[-2:])))
    print(f"gridding against the exact weighted adjoint: {err:.2e}, M = {m}")
    assert err < 1e-5


@pytest.mark.parametrize("name", ["l1_image_nufft", "l1_wavelet_nufft"])
def test_l1_over_the_nufft_reaches_the_objective_of_a_dense_fista(golden, name):
    k, maps, traj, _, row = golden
    shape = maps.shape[-2:]
    a, y = system(maps, traj), k.numpy().astype(np.complex128).ravel()
    lam = 0.01 * np.abs(a.conj().T @ y).max()
    if name == "l1_wavelet_nufft":
        pywt = pytest.importorskip("pywt")

        def analyse(x):
            return pywt.wavedec2(x.reshape(shape), "haar", mode="periodization", level=2)

        def penalty(x):
            return sum(np.abs(b).sum() for level in analyse(x)[1:] for b in level)

        def prox(x, t):
            c = analyse(x)
            soft = lambda b: b * np.maximum(1 - t / np.maximum(np.abs(b), 1e-30), 0)  # noqa: E731
            c = [c[0]] + [tuple(soft(b) for b in level) for level in c[1:]]
            return pywt.waverec2(c, "haar", mode="periodization").ravel()

        kw = {"wavelet": "haar", "levels": 2}
    else:

        def penalty(x):
            return np.abs(x).sum()

        def prox(x, t):
            return x * np.maximum(1 - t / np.maximum(np.abs(x), 1e-30), 0)

        kw = {}

    def objective(x):
        return 0.5 * np.linalg.norm(a @ x - y) ** 2 + lam * penalty(x)

    step = 1.0 / row["params"]["norm_sq"]
    x = z = np.zeros(a.shape[1], np.complex128)
    t = 1.0
    for _ in range(600):
        new = prox(z - step * (a.conj().T @ (a @ z - y)), step * lam)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    r = run(name, k, maps, traj, lam=lam, lambda_scale="absolute", max_iter=600, tol=0, **kw)
    got = r.image.numpy().astype(np.complex128).ravel()
    gap = (objective(got) - objective(x)) / objective(x)
    print(
        f"{name}: objective gap to a dense float64 FISTA {gap:.2e}, image {rel(r.image, torch.from_numpy(x.reshape(shape))):.2e}"
    )
    assert abs(gap) < 1e-4


def test_cg_sense_nufft_agrees_with_bart_pics(golden):
    k, maps, traj, _, row = golden
    # BART's NUFFT is inaccurate at the edge of k-space: with every sample pics is 2.7e-2 from the
    # exact dense solution (its nufft 8e-2 from its own nufft -s), without |k| >= 0.9 pi 1.1e-4.
    keep = torch.linalg.vector_norm(traj, dim=0) < 0.9 * np.pi
    k, traj = k[:, keep].contiguous(), traj[:, keep].contiguous()
    h, w = maps.shape[-2:]
    assert h % 2 == 0 and w % 2 == 0
    # BART: trajectory (3, M) in cycles per field of view, data (1, M, 1, C), maps (H, W, 1, C),
    # and an orthonormal NUFFT, A_b = A / sqrt(H W).
    t = np.zeros((3, traj.shape[1]), np.complex64)
    t[0], t[1] = traj[0].numpy() * h / (2 * np.pi), traj[1].numpy() * w / (2 * np.pi)
    y = (k.numpy() / np.sqrt(h * w)).T[None, :, None, :]
    s = maps.numpy().transpose(1, 2, 0)[:, :, None, :]
    mu = row["params"]["mu_abs"] / (h * w)
    ref = bart(f"pics -S -w 1 -l2 -r {mu} -i 200 -t", t, y, s).reshape(h, w)
    ours = run(
        "cg_sense_nufft",
        k,
        maps,
        traj,
        mu=row["params"]["mu_abs"],
        lambda_scale="absolute",
        tol=1e-7,
    ).image
    err = rel(torch.from_numpy(np.ascontiguousarray(ref)), ours)
    print(f"cg_sense_nufft against BART pics -t, {int(keep.sum())} samples: {err:.2e}")
    assert err < 5e-4


def test_cg_sense_nufft_takes_the_adjoint_for_kspace(golden):
    k, maps, traj, _, row = golden
    b = system(maps, traj).conj().T @ k.numpy().ravel().astype(np.complex128)
    b = torch.from_numpy(b.reshape(maps.shape[-2:]).astype(np.complex64))
    kw = {"mu": row["params"]["mu_abs"], "lambda_scale": "absolute", "tol": 1e-7, "max_iter": 100}
    arrays = {"trajectory": traj}
    from_b = solvers.solve("cg_sense_nufft", adjoint=b, maps=maps, arrays=arrays, **kw)
    assert rel(from_b.image, run("cg_sense_nufft", k, maps, traj, **kw).image) < 1e-4
    with pytest.raises(ValueError, match="adjoint"):
        solvers.solve("gridding", adjoint=b, maps=maps, arrays=arrays)


@pytest.mark.parametrize("name", METHODS)
def test_strict_refuses_cycles_per_voxel_and_too_few_samples(golden, name):
    k, maps, traj, _, _ = golden
    kw = options(name) | ({"density": "pipe"} if name == "gridding" else {})
    cycles = traj / (2 * np.pi)
    assert run(name, k, maps, cycles, **kw).info["quality"]["extent_radians"]["ok"] is False
    with pytest.raises(ValueError, match="extent_radians"):
        run(name, k, maps, cycles, strict=True, **kw)
    with pytest.raises(ValueError, match="samples_per_pixel"):
        run(name, k[:, :100], maps, traj[:, :100], strict=True, **kw)
    good = run(name, k, maps, traj, strict=True, **kw).info["quality"]
    assert good["extent_radians"]["ok"] and good["samples_per_pixel"]["ok"]


def test_a_batch_item_with_shared_trajectory_equals_it_alone(golden):
    k, maps, traj, _, _ = golden
    both = torch.stack([k, k.flip(-1)])
    for name in METHODS:
        kw = {"lam": 0.01} if name.startswith("l1") else {}
        if name == "l1_wavelet_nufft":
            kw["levels"] = 2
        together = run(name, both, maps, traj, **kw).image
        for i in range(2):
            alone = run(name, both[i], maps, traj, **kw).image
            assert rel(together[i], alone) < 1e-6, (name, i)


def test_an_item_with_all_zero_weights_is_refused(golden):
    k, maps, traj, _, _ = golden
    w = torch.ones(2, k.shape[-1])
    w[1] = 0
    for name in ("gridding", "cg_sense_nufft"):
        kw = {"density": "given"} if name == "gridding" else {}
        with pytest.raises(ValueError, match="item 1 has no sample"):
            run(name, torch.stack([k, k]), maps, traj, weights=w, **kw)


def test_refusals(golden):
    k, maps, traj, _, _ = golden
    with pytest.raises(ValueError, match="weights=, not mask="):
        run("cg_sense_nufft", k, maps, traj, mask=torch.ones(1, 1))
    with pytest.raises(ValueError, match="requires the array trajectory"):
        solvers.solve("cg_sense_nufft", k, maps=maps)
    with pytest.raises(ValueError, match="image shape"):
        solvers.solve("cg_sense_nufft", k[:1], arrays={"trajectory": traj})
    with pytest.raises(ValueError, match="weights"):
        run("cg_sense_nufft", k, maps, traj, weights=-torch.ones(k.shape[-1]))


def two_items(golden):
    """Two items that differ in data, trajectory and weights."""
    k, maps, traj, _, _ = golden
    data = torch.stack([k, (0.3 - 0.8j) * k.flip(-1)])
    trajs = torch.stack([traj, 0.9 * traj.flip(0)])
    radius = torch.linalg.vector_norm(trajs, dim=-2)
    return data, maps, trajs, torch.stack([radius[0] + 0.1, 1.5 - radius[1] / 4])


def options(name):
    kw = {"lam": 0.01} if name.startswith("l1") else {}
    if name == "l1_wavelet_nufft":
        kw["levels"] = 2
    return {**kw, **({"density": "given"} if name == "gridding" else {})}


@pytest.mark.parametrize("shared", [True, False], ids=["one_trajectory", "per_item_trajectory"])
@pytest.mark.parametrize("name", METHODS)
def test_per_item_weights_give_each_item_its_own_solve(golden, name, shared):
    data, maps, trajs, w = two_items(golden)
    traj = trajs[0] if shared else trajs
    together = run(name, data, maps, traj, weights=w, **options(name)).image
    for i in range(2):
        own = traj if shared else traj[i]
        alone = run(name, data[i], maps, own, weights=w[i], **options(name)).image
        assert rel(together[i], alone) < 1e-6, i


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", METHODS)
def test_cuda_matches_the_host(golden, name):
    data, maps, trajs, w = two_items(golden)
    cases = [(data[0], trajs[0], w[0]), (data, trajs[0], w[0]), (data, trajs, w)]
    for k, traj, weights in cases:
        host = run(name, k, maps, traj, weights=weights, **options(name))
        dev = run(name, k, maps, traj, device="cuda", weights=weights, **options(name))
        err = rel(dev.image, host.image)
        print(f"{name} {tuple(k.shape)} {tuple(traj.shape)}: CUDA against the host {err:.2e}")
        assert err < 5e-5
        assert_same_record(dev, host)
    if name == "gridding":  # Pipe-Menon on the device, per item
        host = run(name, data, maps, trajs)
        assert rel(run(name, data, maps, trajs, device="cuda").image, host.image) < 5e-5


def off_resonance(golden):
    """Exact samples of the golden maps and trajectory with a field map: 20 ms, +-150 Hz."""
    k, maps, traj, image, _ = golden
    h, w = maps.shape[-2:]
    m = k.shape[-1]
    t = torch.linspace(0, 0.02, m)
    y, x = torch.meshgrid(torch.arange(h) / h, torch.arange(w) / w, indexing="ij")
    field = 150.0 * torch.sin(4 * y - 2 + x)
    a = system(maps, traj)
    turn = np.exp(2j * np.pi * np.outer(t.double().numpy(), field.double().numpy().ravel()))
    a *= np.tile(turn, (maps.shape[0], 1))
    data = a @ image.numpy().astype(np.complex128).ravel()
    data = torch.from_numpy(data.reshape(k.shape).astype(np.complex64))
    return data, maps, traj, field, t, a


def solve_b0(data, maps, traj, field, t, device="cpu", **kw):
    arrays = {"trajectory": traj, "field_map": field, "sample_times": t}
    return solvers.solve(
        "cg_sense_b0",
        data.to(device),
        maps=maps.to(device),
        arrays={n: v.to(device) for n, v in arrays.items()},
        **kw,
    )


def test_cg_sense_b0_is_the_dense_solution_of_the_exact_off_resonance_system(golden):
    data, maps, traj, field, t, a = off_resonance(golden)
    mu = golden[4]["params"]["mu_abs"]
    normal = a.conj().T @ a + mu * np.eye(a.shape[1])
    want = np.linalg.solve(normal, a.conj().T @ data.numpy().ravel())
    want = torch.from_numpy(want.reshape(maps.shape[-2:]))
    kw = {"mu": mu, "lambda_scale": "absolute", "max_iter": 100, "tol": 1e-7}
    r = solve_b0(data, maps, traj, field, t, segments=16, **kw)
    err = rel(r.image, want)
    plain = run("cg_sense_nufft", data, maps, traj, **kw).image
    print(
        f"cg_sense_b0 against the exact dense solution: {err:.2e}; uncorrected {rel(plain, want):.2e}"
    )
    assert err < 1e-4
    assert rel(plain, want) > 0.2
    # The segment count the docs recommend comes from this sweep: 20 ms at +-150 Hz.
    for segments in (6, 8, 10, 12, 14, 16):
        e = rel(solve_b0(data, maps, traj, field, t, segments=segments, **kw).image, want)
        print(f"cg_sense_b0 segments={segments}: {e:.2e}")
    both = solve_b0(torch.stack([data, data]), maps, traj, field, t, segments=16, **kw).image
    assert rel(both[1], r.image) < 1e-6


def test_cg_sense_b0_items_equal_their_own_solves(golden):
    data, maps, traj, field, t, _ = off_resonance(golden)
    data = torch.stack([data, (0.3 - 0.8j) * data.flip(-1)])
    kw = {"segments": 12, "max_iter": 8}
    # One field map for all items, and one for each.
    for fields in (field, torch.stack([field, -0.5 * field.flip(-1)])):
        for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
            together = solve_b0(data, maps, traj, fields, t, device=device, **kw).image
            for i in range(2):
                own = fields if fields.ndim == 2 else fields[i]
                alone = solve_b0(data[i], maps, traj, own, t, device=device, **kw).image
                bound = 1e-6 if device == "cpu" else 5e-5
                assert rel(together[i], alone) < bound, (device, fields.ndim, i)


def test_cg_sense_b0_refusals(golden):
    data, maps, traj, field, t, _ = off_resonance(golden)
    with pytest.raises(ValueError, match="segments is required"):
        solve_b0(data, maps, traj, field, t)
    with pytest.raises(ValueError, match="field_map must be"):
        solve_b0(data, maps, traj, field[:-1], t, segments=8)
    with pytest.raises(ValueError, match="sample_times"):
        solve_b0(data, maps, traj, field, t[:-1], segments=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_b0_matches_the_host(golden):
    data, maps, traj, field, t, _ = off_resonance(golden)
    # Two items that differ in data, trajectory and field.
    data = torch.stack([data, (0.3 - 0.8j) * data.flip(-1)])
    traj = torch.stack([traj, 0.9 * traj.flip(0)])
    field = torch.stack([field, -0.5 * field.flip(-1)])
    host = solve_b0(data, maps, traj, field, t, segments=16)
    dev = solve_b0(data, maps, traj, field, t, segments=16, device="cuda")
    err = rel(dev.image, host.image)
    print(f"cg_sense_b0: CUDA against the host {err:.2e}")
    assert err < 5e-5
    assert_same_record(dev, host)


def solve_cp(data, maps, traj, field, t, device="cpu", **kw):
    arrays = {"trajectory": traj, "field_map": field, "sample_times": t}
    return solvers.solve(
        "conjugate_phase",
        data.to(device),
        maps=maps.to(device),
        arrays={n: v.to(device) for n, v in arrays.items()},
        **{n: v.to(device) if torch.is_tensor(v) else v for n, v in kw.items()},
    )


def test_conjugate_phase_is_the_weighted_exact_adjoint(golden):
    data, maps, traj, field, t, a = off_resonance(golden)
    w = torch.linalg.vector_norm(traj, dim=0).clamp_min(0.05)
    weights = np.tile(w.numpy(), maps.shape[0]).astype(np.float64)
    want = a.conj().T @ (weights * data.numpy().ravel()) / w.double().sum().item()
    want = torch.from_numpy(want.reshape(maps.shape[-2:]))
    r = solve_cp(data, maps, traj, field, t, segments=16, weights=w, density="given")
    err = rel(r.image, want)
    plain = run("gridding", data, maps, traj, weights=w, density="given").image
    print(
        f"conjugate_phase against the exact adjoint: {err:.2e}; uncorrected {rel(plain, want):.2e}"
    )
    assert err < 1e-4 and r.status() == ["converged"]
    assert rel(plain, want) > 0.2
    for scale in (1e-6, 1e6):
        scaled = solve_cp(data * scale, maps, traj, field, t, segments=16).image / scale
        assert rel(scaled, solve_cp(data, maps, traj, field, t, segments=16).image) < 1e-5
    with pytest.raises(ValueError, match="contradict"):
        solve_cp(data, maps, traj, field, t, segments=16, density="given")
    with pytest.raises(ValueError, match="field_map must be"):
        solve_cp(data, maps, traj, field[:-1], t, segments=8)
    with pytest.raises(ValueError, match="segments is required"):
        solve_cp(data, maps, traj, field, t)


def test_conjugate_phase_items_equal_their_own_solves(golden):
    data, maps, traj, field, t, _ = off_resonance(golden)
    data = torch.stack([data, (0.3 - 0.8j) * data.flip(-1)])
    traj = torch.stack([traj, 0.9 * traj.flip(0)])
    field = torch.stack([field, -0.5 * field.flip(-1)])
    together = solve_cp(data, maps, traj, field, t, segments=16).image
    for i in range(2):
        alone = solve_cp(data[i], maps, traj[i], field[i], t, segments=16).image
        assert rel(together[i], alone) < 1e-6, i
    if torch.cuda.is_available():
        dev = solve_cp(data, maps, traj, field, t, device="cuda", segments=16)
        err = rel(dev.image, together)
        print(f"conjugate_phase: CUDA against the host {err:.2e}")
        assert err < 5e-5
