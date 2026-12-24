"""``spectramr_io.solvers`` on the host: sigpy's ``SenseRecon`` and ``L1WaveletRecon`` objective, gan_mri's
FISTA and wavelet, pywt, the batch rules and every refusal.

The references run on real M4Raw slices when ``$SPECTRAMR_DATABASES`` names them; gan_mri's needs its
``src`` importable (``$SPECTRAMR_ROOT``).
"""

import importlib
import logging
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _denoisers import soft_haar
from _solver_problems import (
    CALIBRATED,
    any_call,
    call_of,
    fft2c,
    line_mask,
    m4raw,
    rel,
    required_options,
    sense_methods,
    synthetic,
)
from spectramr_io import coverage, solvers

ITERATIVE = ["cg_sense", "l1_wavelet", "l1_image"]
#: The methods that reconstruct k-space; the voxelwise fits are held in ``test_solvers_fit*.py``.
RECON = sense_methods(solvers)


def gan_mri(module):
    root = os.environ.get("SPECTRAMR_ROOT")
    if root and f"{root}/src" not in sys.path:
        sys.path.append(f"{root}/src")
    try:
        return importlib.import_module(f"spectramr.infrastructure.physics.{module}")
    except ImportError as e:
        pytest.skip(f"needs gan_mri's src: {e}")


# ---- references ----


def test_cg_sense_is_sigpys_sense_recon():
    app = pytest.importorskip("sigpy.mri.app")
    k, maps = m4raw()
    mask = line_mask(256, 3, 20)
    bound = float(maps.abs().square().sum(1).max())
    mu = 0.02 * bound
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps, mu=0.02)
    y = (k * mask)[0].numpy()
    ref = app.SenseRecon(
        y,
        maps[0].numpy(),
        lamda=mu,
        max_iter=100,
        tol=0,
        show_pbar=False,
        weights=mask.expand(4, 256, 256).numpy(),
    ).run()
    err = rel(r.image[0], torch.from_numpy(ref))
    print(f"cg_sense against sigpy SenseRecon: {err:.2e}, {r.info['iterations'].item():.0f} its")
    assert r.status() == ["converged"]
    assert err < 2e-5
    assert float(r.info["lambda_absolute"]) == pytest.approx(mu, rel=1e-6)


@pytest.mark.parametrize("wavelet", ["haar", "db4"])
@pytest.mark.parametrize("at", [6, 9])
def test_l1_wavelet_is_gan_mris_fista_iterate_for_iterate(wavelet, at):
    mbir, ops = gan_mri("mbir"), gan_mri("wavelet_ops")
    k, maps = m4raw((at,))
    mask = line_mask(256, 3, 20)

    class Sense(torch.nn.Module):
        def forward(self, x):
            return mask * fft2c(maps * x)

        def adjoint(self, y):
            return (maps.conj() * fft2c(mask * y, inverse=True)).sum(1, keepdim=True)

    lam = 0.01 * float(Sense().adjoint(k).abs().max())
    fista = mbir.FISTAMBIRSolver(
        Sense(),
        num_iterations=40,
        lambda_reg=lam,
        step_size=None,
        regularization="wavelet",
        wavelet=ops.OrthogonalWavelet2D(wavelet, 3),
        lipschitz=float(maps.abs().square().sum(1).max()),
    )
    with torch.no_grad():
        ref = fista(k * mask)
    r = solvers.solve(
        "l1_wavelet", k, mask=mask, maps=maps, lam=0.01, wavelet=wavelet, max_iter=40, tol=0.0
    )
    err = rel(r.image, ref)
    print(f"l1_wavelet {wavelet} slice {at} against gan_mri FISTA, 40 iterations: {err:.2e}")
    assert err < 1e-5


@pytest.mark.parametrize("wavelet", ["haar", "db4"])
def test_l1_wavelet_is_sigpys_accelerated_gradient_method(wavelet):
    """The iterates of ``sigpy.alg.GradientMethod`` on numpy's FFT and pywt's periodised transform
    in double precision. sigpy's ``L1WaveletRecon`` is no reference: its transform pads."""
    alg, pywt = pytest.importorskip("sigpy.alg"), pytest.importorskip("pywt")
    k, maps = m4raw()
    mask = line_mask(256, 3, 20)
    y, s, m = ((t[0] if t.dim() == 4 else t).numpy().astype(np.complex128) for t in (k, maps, mask))
    ax = {"axes": (-2, -1), "norm": "ortho"}

    def dft(x, f):
        return np.fft.fftshift(f(np.fft.ifftshift(x, ax["axes"]), **ax), ax["axes"])

    def adjoint(d):
        return (s.conj() * dft(m * d, np.fft.ifft2)).sum(0)

    def prox(step, x):
        c = pywt.wavedec2(x, wavelet, mode="periodization", level=3)
        size = [[np.maximum(np.abs(d), 1e-300) for d in band] for band in c[1:]]
        c[1:] = [
            tuple(d * np.maximum(1 - step * lam / a, 0) for d, a in zip(band, at, strict=True))
            for band, at in zip(c[1:], size, strict=True)
        ]
        return pywt.waverec2(c, wavelet, mode="periodization")

    b = adjoint(y)
    lam, bound = 0.01 * np.abs(b).max(), (np.abs(s) ** 2).sum(0).max()
    x = b.copy()
    method = alg.GradientMethod(
        lambda x: adjoint(dft(s * x, np.fft.fft2)) - b,
        x,
        1 / bound,
        proxg=prox,
        accelerate=True,
        max_iter=40,
    )
    while not method.done():
        method.update()
    r = solvers.solve(
        "l1_wavelet", k, mask=mask, maps=maps, lam=0.01, wavelet=wavelet, max_iter=40, tol=0.0
    )
    err = rel(r.image[0], torch.from_numpy(method.x))
    print(f"l1_wavelet {wavelet} against sigpy GradientMethod, 40 iterations: {err:.2e}")
    assert err < 1e-5


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4"])
def test_the_wavelet_is_pywts_and_gan_mris(wavelet):
    """One step on full single-coil data is the prox alone, ``Psi^H S(Psi F^H y)``."""
    pywt = pytest.importorskip("pywt")
    g = np.random.default_rng(1)
    x = (g.standard_normal((64, 96)) + 1j * g.standard_normal((64, 96))).astype(np.complex64)
    full, kw = fft2c(torch.from_numpy(x))[None], {"lambda_scale": "absolute", "wavelet": wavelet}
    # No threshold: the round trip.
    r = solvers.solve(
        "l1_wavelet", full, mask=torch.ones(64, 96), lam=0.0, levels=2, max_iter=1, tol=0.0, **kw
    )
    assert rel(r.image, torch.from_numpy(x)) < 1e-6
    r = solvers.solve(
        "l1_wavelet",
        full,
        mask=torch.ones(64, 96),
        lam=0.5,
        levels=2,
        max_iter=1,
        tol=0.0,
        **kw,
    )
    c = pywt.wavedec2(x, wavelet, mode="periodization", level=2)

    def shrink(z):
        return z * np.maximum(1 - 0.5 / np.maximum(np.abs(z), 1e-30), 0)

    want = pywt.waverec2([c[0], *[tuple(map(shrink, d)) for d in c[1:]]], wavelet, "periodization")
    assert rel(r.image, torch.from_numpy(want)) < 2e-6


# ---- batches ----


@pytest.mark.parametrize("name", RECON)
def test_a_slice_alone_and_in_a_batch_has_the_same_bits(name):
    k, maps = synthetic(items=3)
    k[1] *= 300
    mask = line_mask(48, 2, 8)
    parameters = solvers.solver_meta(name)["parameters"]
    kw = {"tol": 1e-3, "check_every": 1} if "tol" in parameters else {}
    kw |= required_options(name) | ({"levels": 2} if "levels" in parameters else {})

    def run(k, maps, **more):
        data, kwargs = call_of(solvers, name, k, mask, maps, **(kw | more))
        return solvers.solve(name, data, **kwargs)

    whole = run(k, maps, threads=5)
    # Extra leading dims are items; shared maps and mask are the spread ones.
    extra = run(k[:, None], maps[:1, None], threads=1)
    assert extra.image.shape == (3, 1, *whole.image.shape[1:]) and extra.info["status"].shape == (
        3,
        1,
    )
    assert torch.equal(extra.image[:, 0], whole.image)
    for i in range(3):
        one = run(k[i], maps[i])
        assert torch.equal(one.image, whole.image[i])
        for key in ("iterations", "residual", "objective"):
            assert torch.equal(one.info[key].nan_to_num(-1), whole.info[key][i].nan_to_num(-1))


def test_map_sets_weights_and_masks_of_every_shape():
    k, maps = synthetic(items=2)
    mask = line_mask(48, 2, 8)
    base = solvers.solve("cg_sense", k, mask=mask, maps=maps)
    for m in (mask.bool(), mask[0], mask.expand(64, 48), mask.expand(2, 1, 64, 48), mask.long()):
        assert torch.equal(solvers.solve("cg_sense", k, mask=m, maps=maps).image, base.image)
    quarter = torch.full_like(mask, 0.25)
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps, weights=quarter)
    # A constant weight scales the data term and the relative mu alike: the same minimiser.
    assert rel(r.image, base.image) < 1e-5
    assert torch.allclose(r.info["objective"], base.info["objective"] / 4, rtol=1e-4)
    two = torch.stack([maps, maps.flip(-1)], 1)
    r = solvers.solve("cg_sense", k, mask=mask, maps=two, map_sets=True)
    assert r.image.shape == (2, 2, 64, 48)
    y = (two * r.image[:, :, None]).sum(1)
    res = (mask * (fft2c(y) - k)).flatten(1).norm(dim=1) / (mask * k).flatten(1).norm(dim=1)
    assert torch.allclose(r.info["data_residual"], res.double(), rtol=1e-3)


def test_l1_wavelet_on_two_map_sets_is_fista_in_float64():
    """Soft SENSE: one image per set, the penalty on both, ``L`` the largest eigenvalue of the 2 x 2
    matrices ``S^H S``."""
    k, maps = synthetic(items=2)
    two = torch.stack([maps, 0.6 * maps.flip(-1)], 1)
    mask = line_mask(48, 2, 8)
    kw = {"wavelet": "haar", "levels": 1, "lam": 0.01, "tol": 0, "max_iter": 15}
    r = solvers.solve("l1_wavelet", k, mask=mask, maps=two, map_sets=True, **kw)
    s, y = two.to(torch.complex128), mask * k.to(torch.complex128)

    def f(x, inverse=False):
        op = torch.fft.ifft2 if inverse else torch.fft.fft2
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        return torch.fft.fftshift(op(x, norm="ortho"), dim=(-2, -1))

    def adjoint(d):
        return (s.conj() * f(mask * d, True)[:, None]).sum(2)

    gram = torch.einsum("bmchw,bnchw->bhwmn", s.conj(), s)
    top = torch.linalg.eigvalsh(gram)[..., -1].flatten(1).amax(1)
    assert torch.allclose(r.info["lipschitz"], top, rtol=1e-5)
    b = adjoint(y)
    step = (1 / top)[:, None, None, None]
    weight = 0.01 * b.abs().flatten(1).amax(1)[:, None, None, None] * step
    x, z, t = b, b, 1.0
    for _ in range(15):
        grad = adjoint(f((s * z[:, :, None]).sum(1)) - y)
        new = soft_haar(z - step * grad, weight[..., 0, 0])
        t, last = (1 + (1 + 4 * t * t) ** 0.5) / 2, t
        x, z = new, new + (last - 1) / t * (new - x)
    assert r.image.shape == (2, 2, 64, 48)
    assert rel(r.image, x) < 5e-6


def test_convergence_is_the_true_residual():
    """SPEC F.4: four coils at R = 2 from a random start 100 times the image."""
    k, maps = synthetic(items=2)
    mask = line_mask(48, 2, 8)
    g = torch.Generator().manual_seed(3)
    x0 = 100 * torch.randn(2, 64, 48, dtype=torch.complex64, generator=g)
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps, x_init=x0, tol=1e-6, max_iter=400)
    s, x = maps.to(torch.complex128), r.image.to(torch.complex128)

    def f(x, inverse=False):
        op = torch.fft.ifft2 if inverse else torch.fft.fft2
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        return torch.fft.fftshift(op(x, norm="ortho"), dim=(-2, -1))

    def adjoint(y):
        return (s.conj() * f(mask * y, True)).sum(1)

    b = adjoint(k.to(torch.complex128))
    left = b - adjoint(f(s * x[:, None])) - r.info["lambda_absolute"][:, None, None] * x
    true = left.flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)
    print(f"cg_sense residual reported {r.info['residual'].tolist()}, true {true.tolist()}")
    assert r.status() == ["converged"] * 2
    assert (true <= 1.3e-6).all() and torch.allclose(r.info["residual"], true, atol=4e-7)


def test_an_item_without_a_sample_or_without_maps():
    k, maps = synthetic(items=2)
    mask, w = torch.ones(2, 64, 48), torch.ones(2, 64, 48)
    mask[1] = 0
    with pytest.raises(ValueError, match="item 1 has no sample"):
        solvers.solve("cg_sense", k, mask=mask, maps=maps)
    mask[1, :, :24], w[1, :, :24] = 1, 0
    with pytest.raises(ValueError, match="mask times weights"):
        solvers.solve("cg_sense", k, mask=mask, maps=maps, weights=w)
    maps[0] = 0
    r = solvers.solve("cg_sense", k, mask=torch.ones(64, 48), maps=maps)
    assert r.status() == ["no_signal", "converged"] and not r.image[0].any()


@pytest.mark.parametrize("name", [*RECON, *CALIBRATED])
def test_an_item_with_all_zero_data_has_no_signal_and_a_zero_image(name):
    k, maps = synthetic(items=2)
    k = k.clone()
    k[0] = 0
    kw = required_options(name)
    if "x_init" in solvers.solver_meta(name)["optional"]:
        kw["x_init"] = torch.ones(2, 64, 48, dtype=torch.complex64)
    data, kwargs = call_of(solvers, name, k, line_mask(48, 2, 8), maps, **kw)
    r = solvers.solve(name, data, **kwargs)
    assert r.status()[0] == "no_signal" != r.status()[1]
    image = r.outputs["kspace" if "kspace" in r.outputs else "image"]
    assert not image[0].any() and image[1].any()


def test_maps_of_two_sets_need_map_sets():
    """``(2, C, H, W)`` maps of two items are one per item, the documented shape; nothing in them
    tells two sets apart from that, so ``map_sets=True`` has to be said. For another number of items
    they are refused."""
    k, maps = synthetic(items=2)
    maps[1] *= torch.polar(torch.ones(64, 48), torch.linspace(0, 3, 48).expand(64, 48))
    mask = line_mask(48, 2, 8)
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps)
    for i in range(2):
        assert torch.equal(
            r.image[i], solvers.solve("cg_sense", k[i], mask=mask, maps=maps[i]).image
        )
    for n in (1, 3):
        with pytest.raises(ValueError, match="leading dims of maps"):
            solvers.solve("cg_sense", k[:1].expand(n, -1, -1, -1), mask=mask, maps=maps)
    r = solvers.solve("cg_sense", k[:1], mask=mask, maps=maps[None], map_sets=True)
    assert r.image.shape == (1, 2, 64, 48)


# ---- metadata and refusals ----


def test_the_table_describes_every_solver():
    assert {"zero_filled", *ITERATIVE} <= set(solvers.list_solvers())
    for name in RECON:
        m = solvers.solver_meta(name)
        assert m["dtype"] == "complex64" and m["citation"] and m["doc"]
        # Off the grid there is no mask.
        assert ("mask" in m["required"]) == (m["trajectory"] == "cartesian"), name
    m = solvers.solver_meta("l1_wavelet")
    assert m["parameters"]["wavelet"]["choices"] == ["haar", "db2", "db4"]
    assert m["quality"] == [("incoherence", "<=", 0.55, "warn")]
    m["parameters"].clear()  # a copy: the table does not change
    assert solvers.solver_meta("l1_wavelet")["parameters"]
    assert not [v for v in coverage.violations() if "solvers" in v]


@pytest.mark.parametrize("name", RECON)
def test_a_missing_requirement_names_the_method_and_what_was_given(name):
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    meta = solvers.solver_meta(name)
    reads_maps, masked = "maps" in meta["required"], "mask" in meta["required"]
    data, kw = call_of(solvers, name, k, mask, maps)
    lam = required_options(name)

    def without(key):
        return {k: v for k, v in kw.items() if k != key}

    for call in (solvers.solve, solvers.check):
        if reads_maps:
            with pytest.raises(ValueError, match=rf"{name}: requires maps.*4 coil"):
                # Off the grid the maps give the image size, so it is given in their place.
                shape = {} if masked else {"image_shape": (64, 48)}
                call(name, data, **without("maps"), **shape)
            with pytest.raises(ValueError, match=rf"{name}: the leading dims of maps"):
                call(name, data, **(kw | {"maps": maps[[0, 0, 0]]}))
        with pytest.raises(ValueError, match=rf"{name}.*no option .iters."):
            call(name, data, iters=3, **kw)
        with pytest.raises(TypeError, match=rf"{name}: kspace must be a complex64"):
            call(name, data.to(torch.complex128), **kw)
        if not masked:  # off the grid: the refusals are in test_solvers_noncart.py
            continue
        with pytest.raises(ValueError, match=rf"{name}: requires mask"):
            call(name, data, **without("mask"))
        with pytest.raises(ValueError, match="only 0 and 1"):
            call(name, data, **(kw | {"mask": mask * 0.5} | lam))
        if reads_maps:
            with pytest.raises(ValueError, match=rf"{name}: maps must be"):
                call(name, data, **(kw | {"maps": maps[..., :40]}))
        with pytest.raises(ValueError, match=rf"{name}: mask .*does not broadcast"):
            call(name, data, **(kw | {"mask": mask[:, :40]}))
    with pytest.raises(ValueError, match="requires grad"):
        solvers.solve(name, data.clone().requires_grad_(), **kw)


def test_other_refusals():
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    with pytest.raises(ValueError, match="l1_wavelet: lam is required"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="unknown solver 'cg'.*cg_sense"):
        solvers.solve("cg", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="zero_filled.*x_init"):
        solvers.solve("zero_filled", k, mask=mask, maps=maps, x_init=k[:, 0])
    with pytest.raises(ValueError, match="one map set only"):
        solvers.solve(
            "l1_image", k, mask=mask, maps=torch.stack([maps, maps], 1), map_sets=True, lam=0.1
        )
    with pytest.raises(ValueError, match="divisible by 32.*at most 4"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps, levels=5, lam=0.1)
    for what, bad in (("kspace", k), ("maps", maps)):
        t = {"kspace": k, "maps": maps} | {what: bad.clone()}
        t[what][1, 2, 3, 4] = float("nan")
        with pytest.raises(ValueError, match=f"{what} holds a NaN"):
            solvers.solve("cg_sense", t["kspace"], mask=mask, maps=t["maps"])


def test_a_coherent_mask_is_reported_and_strict_refuses_it(caplog):
    k, maps = synthetic()
    mask = torch.zeros(1, 48)
    mask[:, ::2] = 1
    with caplog.at_level(logging.WARNING, logger="spectramr_io.solvers"):
        q = solvers.check("l1_wavelet", k, mask=mask, maps=maps, levels=2, lam=0.1)["quality"]
    assert q["incoherence"]["ok"] is False and q["incoherence"]["value"] == pytest.approx(1)
    assert "incoherence" in caplog.text
    with pytest.raises(ValueError, match="l1_wavelet needs incoherence"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps, levels=2, lam=0.1, strict=True)
    q = solvers.check("cg_sense", k, mask=mask, maps=maps, strict=True)["quality"]
    assert list(q) == ["g_factor_p95"] and 1 < q["g_factor_p95"]["value"] < 4


@pytest.mark.parametrize("kind", ["lines", "columns", "plane"])
def test_the_incoherence_is_the_weighted_side_lobe(kind):
    """Against numpy: lines weighted by half the distance between their sampled neighbours."""
    g = np.random.default_rng(3)
    k, maps = synthetic(items=1, h=64, w=48)
    n = 48 if kind == "lines" else 64
    p = g.random(n) < 0.3
    p[n // 2 - 3 : n // 2 + 3] = True
    q = np.flatnonzero(p)
    d = np.zeros(n)
    d[q] = ((q - np.roll(q, 1)) % n + (np.roll(q, -1) - q) % n) / 2
    m = {"lines": p[None, :], "columns": p[:, None], "plane": g.random((64, 48)) < 0.3}[kind]
    f = np.abs(np.fft.ifft2(m) if kind == "plane" else np.fft.ifft(d)).ravel()
    out = solvers.check(
        "l1_image",
        k,
        mask=torch.from_numpy(np.broadcast_to(m, (64, 48)).copy()),
        maps=maps,
        lam=0.1,
    )
    assert out["quality"]["incoherence"]["value"] == pytest.approx(f[1:].max() / f[0], rel=1e-4)


#: Every row that stops on ``tol``, of any lane: each reports ``residual``.
STOPPING = [n for n in solvers.list_solvers() if "tol" in solvers.solver_meta(n)["parameters"]]


@pytest.mark.parametrize("name", STOPPING)
def test_at_tol_0_the_residual_is_that_of_the_returned_iterate_or_nan(name):
    k, kw = any_call(name)
    # Seven full iterations of these reach 1e-6, which would end the second solve.
    long = {"gmres_sense_b0": "restart", "prox_newton_l1_wavelet_tv": "inner"}
    if name in long:
        kw[long[name]] = 2
    none, some = (solvers.solve(name, k, tol=t, max_iter=7, **kw) for t in (0.0, 1e-6))
    got, want = (float(r.info["residual"].flatten()[0]) for r in (none, some))
    for key, out in none.outputs.items():
        same = np.array_equal(out.numpy(), some.outputs[key].numpy(), equal_nan=True)
        assert same, f"{key} depends on tol at a fixed count"
    assert none.status() == ["max_iter"]
    assert want > 0
    assert np.isnan(got) or abs(got - want) <= 0.01 * want, f"{got:e} against {want:e}"
