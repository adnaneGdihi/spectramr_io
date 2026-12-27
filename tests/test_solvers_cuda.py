"""CUDA against host for every method of ``spectramr_io.solvers``: ``solver:cg_sense``,
``solver:l1_wavelet``, ``solver:l1_image`` and ``solver:zero_filled`` (``precision_table.rs``).

Bounds, as the largest difference over the host image's peak: 1e-6 for the adjoint, 5e-5 for the
iterative methods (a P100 measured 2.7e-7 and 2.0e-5). The backends share the algorithm and its float32 products; the DFT and the order
of the float64 sums differ. On one device a slice has the same bits alone and in a batch as long as
cuFFT transforms its planes alike, which it need not across batch sizes; for the sizes tested here it
does, and that is asserted bitwise, like two runs of one call. The reductions alone are held to
1e-12.
"""

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import (
    call_of,
    line_mask,
    m4raw,
    on_cuda,
    peak,
    required_options,
    sense_methods,
    synthetic,
)
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
#: The methods that reconstruct k-space; the voxelwise fits are held in ``test_solvers_fit_cuda.py``
#: and the coupled methods in their own tests.
#: ``dlmri`` needs noisy data for a determined answer: ``test_solvers_sparsity_cuda.py``.
RECON = [n for n in sense_methods(solvers) if n != "dlmri"]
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
    "nlinv": [{"newton_steps": 7}, {}],
    "tv_sense_pdhg": [
        {"lam": 0.003, "max_iter": 60},
        {"lam": 0.01, "tv": "anisotropic", "boundary": "neumann", "constraint": "nonneg"},
    ],
    "tv_sense_admm": [
        {"lam": 0.003, "max_iter": 20},
        {"lam": 0.01, "tv": "anisotropic", "tol": 1e-2, "check_every": 1},
    ],
    "split_bregman_tv": [{"lam": 0.003, "max_iter": 20, "cg_iter": 1}],
    # ADMM's few warm-started CG steps amplify rounding with the iterations, here as for TV: M4Raw
    # moves by 3e-6 at 15 and by 5e-3 at 100 for one ulp of the data on the host.
    "uwt_sense_admm": [{"lam": 0.005, "max_iter": 15}],
    "shearlet_sense_admm": [{"lam": 0.005, "max_iter": 15}],
    "condat_vu_tv": [{"lam": 0.003, "max_iter": 60}, {"lam": 0.01, "constraint": "real"}],
    "pogm_l1_wavelet": [{"lam": 0.005, "levels": 2}],
    "lsqr_sense": [{}, {"mu": 0.05, "tol": 1e-3, "check_every": 1}],
    "pcg_sense": [{}, {"mu": 0.05, "tol": 1e-3, "check_every": 1}],
    "tgv_sense_pdhg": [{"lam": 0.003, "max_iter": 60}],
    "iht": [{"lam": 0.05, "max_iter": 30}],
    "nlcg": [{"smoothing": 1e-2, "max_iter": 30}],
    "bicgstab_sense_b0": [{"mu": 0.2}],
}
#: Where rounding decides, the image is not determined to the bound on any device: M4Raw at
#: ``lam=0.005`` moves by 7e-4 on the host for a change of 6e-8 in the data, a detail of ``iht``
#: having switched, and ``nlcg`` with ``smoothing=1e-3`` as much. Above, both stay below 5e-6.
#: ``bicgstab_sense_b0`` at the default ``mu`` moves by 1.2e-3 on the small problem, and
#: M4Raw at 0.1 by 4e-5 and at 0.2 by 1e-6; SciPy's in complex64 loses as much.
SENSITIVE = ["iht", "nlcg", "bicgstab_sense_b0"]
#: For the small synthetic problem only: at the default ``map_ridge`` a change of 6e-8 in the data moves
#: ``jsense`` there by 1.5e-2 on the host, at this one by 5e-6 (M4Raw at the default: 2e-5).
SMALL = {"jsense": {"map_ridge": 0.1}}


def both(name, k, mask, maps, **kw):
    data, kw = call_of(solvers, name, k, mask, maps, **(required_options(name) | kw))
    host = solvers.solve(name, data, **kw)
    dev = solvers.solve(name, data.cuda(), **on_cuda(kw))
    assert dev.image.is_cuda and dev.info["status"].is_cuda and dev.info["backend"] == "cuda"
    return host, dev


def held(name, host, dev):
    planes = zip(dev.image.cpu().flatten(0, -3), host.image.flatten(0, -3), strict=True)
    errors = torch.tensor([peak(d, h) for d, h in planes])
    print(f"{name}: max |cuda - cpu| / peak = {errors.max():.2e}")
    bound = torch.full_like(errors, BOUND.get(name, 5e-5))
    assert (errors <= bound).all(), (errors, bound)
    # Near a tolerance the residual is rounding: it is held to float32's resolution as well.
    a, b = dev.info["residual"].cpu(), host.info["residual"]
    assert torch.allclose(a, b, rtol=1e-2, atol=5e-7, equal_nan=True), (a, b)
    for key in ("data_residual", "objective", "lambda_absolute", "lipschitz", "step", "data_scale"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7, equal_nan=True), key
    assert dev.status() == host.status()


@pytest.mark.parametrize(("name", "kw"), [(n, kw) for n in RECON for kw in CASES.get(n, [{}])])
@pytest.mark.parametrize("shape", [(64, 48), (56, 40)])
def test_a_method_agrees_with_the_host(name, kw, shape):
    k, maps = synthetic(items=3, coils=5, h=shape[0], w=shape[1])
    k[1] *= 1e4
    host, dev = both(name, k, line_mask(shape[1], 2, 8), maps, **(SMALL.get(name, {}) | kw))
    held(name, host, dev)
    if kw.get("tol"):  # the tests fall on the same iteration, up to one test's rounding
        gap = (dev.info["iterations"].cpu() - host.info["iterations"]).abs().max()
        assert gap <= kw.get("check_every", 10), gap


@pytest.mark.parametrize("name", RECON)
def test_m4raw_agrees_with_the_host(name):
    k, maps = m4raw((3, 8, 13))
    kw = CASES.get(name, [{}])[0]
    host, dev = both(name, k, line_mask(256, 3, 20), maps, **kw)
    held(name, host, dev)


@pytest.mark.parametrize("name", SENSITIVE)
def test_the_m4raw_case_is_determined_and_sees_a_wrong_weight(name):
    k, maps = m4raw((3, 8, 13))
    noise = torch.randn(k.shape, generator=torch.Generator().manual_seed(0))

    def image_of(k, **more):
        options = required_options(name) | CASES[name][0] | more
        data, kw = call_of(solvers, name, k, line_mask(256, 3, 20), maps, **options)
        return solvers.solve(name, data, **kw).image

    weight = "lam" if "lam" in CASES[name][0] or name == "nlcg" else "mu"
    value = (required_options(name) | CASES[name][0])[weight]
    image, near = image_of(k), image_of(k * (1 + 6e-8 * noise))
    wrong = image_of(k, **{weight: 1.01 * value})
    for a, b, c in zip(image, near, wrong, strict=True):
        assert peak(b, a) < 1e-5 and peak(c, a) > 5e-4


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
    g = torch.Generator().manual_seed(0)
    w = torch.rand(2, 45, 35, generator=g)
    ref = torch.randn(2, 45, 35, dtype=torch.complex64, generator=g) * 0.01
    # Both items are below `tol` before iteration 25, so the check at 30 is not a matter of the last bit.
    kw = {"mu": 0.05, "max_iter": 40}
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
    host, dev = both(
        "l1_wavelet",
        k[..., :32, :32],
        mask[..., :32, :32],
        two[..., :32, :32],
        map_sets=True,
        lam=0.01,
        levels=2,
    )
    held("l1_wavelet", host, dev)


@pytest.mark.parametrize("name", ["cg_sense", "l1_wavelet"])
def test_a_run_repeats_and_a_slice_does_not_depend_on_its_batch(name):
    k, maps = synthetic(items=4, h=64, w=64)
    k[2] *= 1e5
    mask = line_mask(64, 2, 8).cuda()
    k, maps = k.cuda(), maps.cuda()
    kw = required_options(name) | ({"levels": 2, "lam": 0.01} if name == "l1_wavelet" else {})
    kw |= {"tol": 1e-3, "check_every": 1}
    a, b = (solvers.solve(name, k, mask=mask, maps=maps, **kw) for _ in range(2))
    assert torch.equal(a.image, b.image)
    early = solvers.solve(name, k, mask=mask, maps=maps, early_exit=True, **kw)
    assert torch.equal(a.image, early.image)
    assert torch.equal(a.info["iterations"], early.info["iterations"])
    for i in range(4):
        one = solvers.solve(name, k[i], mask=mask, maps=maps[i], **kw)
        assert torch.equal(one.image, a.image[i]), peak(one.image, a.image[i])


def test_more_rows_than_a_grid_holds():
    """65,600 coil planes and 16,400 items: past the 65,535 blocks of a launch's y dimension."""
    k, maps = synthetic(items=1, h=8, w=8)
    n = 16_400
    scale = 1 + torch.arange(n)[:, None, None, None] % 7
    k = (k * scale).contiguous()
    host, dev = both("cg_sense", k, line_mask(8, 2, 2), maps, max_iter=5, tol=0.0)
    held("cg_sense", host, dev)
    assert peak(dev.image[-1], dev.image[(n - 1) % 7]) < 1e-6
    k = k[:, :1].expand(n, 5, 8, 8).flatten(0, 1).contiguous()  # and past it in items
    host, dev = both("zero_filled", k[:, None], line_mask(8, 2, 2), maps[:, :1], **{})
    held("zero_filled", host, dev)
