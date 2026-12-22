"""CUDA against host for every method of ``spectramr_io.solvers``: ``solver:cg_sense``,
``solver:l1_wavelet``, ``solver:l1_image`` and ``solver:zero_filled`` (``precision_table.rs``).

Bounds, as the largest difference over the host image's peak: 1e-6 for the adjoint, 5e-5 for the
iterative methods (a P100 measured 2.7e-7 and 2.0e-5). The backends share the algorithm and its float32 products; the DFT and the order
of the float64 sums differ. On one device a slice has the same bits alone and in a batch as long as
cuFFT transforms its planes alike, which it need not across batch sizes: that is held to the same
bound, and two runs of one call bitwise.
"""

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import (
    line_mask,
    m4raw,
    peak,
    sense_methods,
    synthetic,
)
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
BOUND = {"zero_filled": 1e-6}
CASES = {
    "zero_filled": [{}],
    "cg_sense": [{}, {"tol": 1e-3, "check_every": 1}, {"mu": 0.0, "max_iter": 10}],
    "l1_wavelet": [
        {"lam": 0.005, "levels": 2},
        {"lam": 0.02, "wavelet": "haar", "restart": "gradient", "tol": 1e-3, "check_every": 5},
        {"lam": 0.01, "wavelet": "db2", "threshold_approximation": True, "momentum": "none"},
    ],
    "l1_image": [{"lam": 0.02}, {"lam": 0.01, "restart": "gradient", "tol": 1e-3}],
    "tv_sense_pdhg": [
        {"lam": 0.003, "max_iter": 60},
        {"lam": 0.01, "tv": "anisotropic", "boundary": "neumann", "constraint": "nonneg"},
    ],
    "tv_sense_admm": [
        {"lam": 0.003, "max_iter": 20},
        {"lam": 0.01, "tv": "anisotropic", "tol": 1e-2, "check_every": 1},
    ],
    "split_bregman_tv": [{"lam": 0.003, "max_iter": 20, "cg_iter": 1}],
    "condat_vu_tv": [{"lam": 0.003, "max_iter": 60}, {"lam": 0.01, "constraint": "real"}],
    "pogm_l1_wavelet": [{"lam": 0.005, "levels": 2}],
    "lsqr_sense": [{}, {"mu": 0.05, "tol": 1e-3, "check_every": 1}],
    "pcg_sense": [{}, {"mu": 0.05, "tol": 1e-3, "check_every": 1}],
    "tgv_sense_pdhg": [{"lam": 0.003, "max_iter": 60}],
}


def both(name, k, mask, maps, **kw):
    host = solvers.solve(name, k, mask=mask, maps=maps, **kw)
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert dev.image.is_cuda and dev.info["status"].is_cuda and dev.info["backend"] == "cuda"
    return host, dev


def held(name, host, dev):
    err = max(
        peak(d, h)
        for d, h in zip(dev.image.cpu().flatten(0, -3), host.image.flatten(0, -3), strict=True)
    )
    print(f"{name}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= BOUND.get(name, 5e-5)
    for key in ("data_residual", "objective", "lambda_absolute", "lipschitz", "step", "data_scale"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7, equal_nan=True), key
    assert dev.status() == host.status()


@pytest.mark.parametrize(
    ("name", "kw"), [(n, kw) for n in sense_methods(solvers) for kw in CASES.get(n, [{}])]
)
@pytest.mark.parametrize("shape", [(64, 48), (56, 40)])
def test_a_method_agrees_with_the_host(name, kw, shape):
    k, maps = synthetic(items=3, coils=5, h=shape[0], w=shape[1])
    k[1] *= 1e4
    host, dev = both(name, k, line_mask(shape[1], 2, 8), maps, **kw)
    held(name, host, dev)
    if kw.get("tol"):  # the tests fall on the same iteration, up to one test's rounding
        gap = (dev.info["iterations"].cpu() - host.info["iterations"]).abs().max()
        assert gap <= kw.get("check_every", 10), gap


@pytest.mark.parametrize("name", sense_methods(solvers))
def test_m4raw_agrees_with_the_host(name):
    k, maps = m4raw((3, 8, 13))
    host, dev = both(name, k, line_mask(256, 3, 20), maps, **CASES.get(name, [{}])[0])
    held(name, host, dev)


@pytest.mark.parametrize(
    ("name", "axis"),
    [("joint_l1_wavelet", None)] + [(n, a) for n in ("homodyne", "pocs_pf") for a in "hw"],
)
def test_coupled_and_partial_fourier_methods_agree(name, axis):
    k, maps = synthetic(items=3, coils=5, h=64, w=48)
    if name == "joint_l1_wavelet":
        mask = line_mask(48, 2, 8)
        kw = {"maps": maps, "lam": 0.005, "levels": 2}
    elif axis == "w":
        mask = (torch.arange(48) >= 16).float().expand(64, 48)
        kw = {"pe_axis": "w"}
    else:
        # The lower side of the other axis, the Nyquist line with it.
        mask = (torch.arange(64) < 44).float()[:, None].expand(64, 48)
        kw = {"pe_axis": "h"}
    host = solvers.solve(name, k, mask=mask, **kw)
    kw = {key: v.cuda() if torch.is_tensor(v) else v for key, v in kw.items()}
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), **kw)
    (a,), (b,) = host.outputs.values(), (v.cpu() for v in dev.outputs.values())
    err = peak(b, a)
    print(f"{name}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= 5e-5


def test_weights_sets_references_and_an_odd_plane_agree():
    k, maps = synthetic(items=2, coils=3, h=45, w=35)
    mask = line_mask(35, 2, 7)
    w = torch.rand(2, 45, 35)
    ref = torch.randn(2, 45, 35, dtype=torch.complex64) * 0.01
    kw = {"mu": 0.05, "max_iter": 20}
    host = solvers.solve(
        "cg_sense", k, mask=mask, maps=maps, weights=w, x_ref=ref, x_init=ref, **kw
    )
    dev = solvers.solve(
        "cg_sense",
        k.cuda(),
        mask=mask.cuda(),
        maps=maps.cuda(),
        weights=w.cuda(),
        x_ref=ref.cuda(),
        x_init=ref.cuda(),
        **kw,
    )
    held("cg_sense", host, dev)
    two = torch.stack([maps, maps.flip(-1)], 1)
    host, dev = both("cg_sense", k, mask, two, map_sets=True, **kw)
    assert dev.image.shape == (2, 2, 45, 35)
    held("cg_sense", host, dev)


@pytest.mark.parametrize("name", ["cg_sense", "l1_wavelet"])
def test_a_run_repeats_and_a_slice_does_not_depend_on_its_batch(name):
    k, maps = synthetic(items=4, h=64, w=64)
    k[2] *= 1e5
    mask = line_mask(64, 2, 8).cuda()
    k, maps = k.cuda(), maps.cuda()
    kw = {"levels": 2, "lam": 0.01} if name == "l1_wavelet" else {}
    kw |= {"tol": 1e-3, "check_every": 1}
    a, b = (solvers.solve(name, k, mask=mask, maps=maps, **kw) for _ in range(2))
    assert torch.equal(a.image, b.image)
    early = solvers.solve(name, k, mask=mask, maps=maps, early_exit=True, **kw)
    assert torch.equal(a.image, early.image)
    assert torch.equal(a.info["iterations"], early.info["iterations"])
    same = True
    for i in range(4):
        one = solvers.solve(name, k[i], mask=mask, maps=maps[i], **kw)
        same &= torch.equal(one.image, a.image[i])
        assert peak(one.image, a.image[i]) <= 1e-5
    print(f"{name}: alone and in a batch bitwise equal: {same}")


def test_the_workspace_goes_back_to_torch():
    k, maps = synthetic(items=2)
    k, maps, mask = k.cuda(), maps.cuda(), line_mask(48, 2, 8).cuda()
    solvers.solve("cg_sense", k, mask=mask, maps=maps, max_iter=2)
    before = torch.cuda.memory_allocated()
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps, max_iter=400, tol=0.0)
    image = r.image.numel() * 8 + r.info["status"].numel() * 8 * 16
    assert torch.cuda.memory_allocated() - before <= image + 4096  # the workspace is returned


def test_a_cuda_call_refuses_host_threads_nan_and_mixed_devices():
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    with pytest.raises(ValueError, match="threads"):
        solvers.solve("cg_sense", k.cuda(), mask=mask.cuda(), maps=maps.cuda(), threads=2)
    with pytest.raises(ValueError, match="mixes devices"):
        solvers.solve("cg_sense", k.cuda(), mask=mask, maps=maps.cuda())
    k[1, 2, 3, 4] = float("inf")
    with pytest.raises(ValueError, match="kspace holds a NaN"):
        solvers.solve("cg_sense", k.cuda(), mask=mask.cuda(), maps=maps.cuda())
