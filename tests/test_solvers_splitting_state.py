"""What the splitting lane reports, against the same quantities computed outside in float64: a
``converged`` status and its residual, the iterations of a direct method, and partial Fourier on
either side and along either axis.
"""

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, rel, synthetic
from spectramr_io import solvers

C128 = torch.complex128
TOL = 1e-3


def problem(h=32, w=32, coils=4):
    k, maps = synthetic(items=1, coils=coils, h=h, w=w)
    return k, maps, line_mask(w, 2, 8)


def adjoint(y, mask, maps):
    return (maps.to(C128).conj() * fft2c(mask.double() * y, inverse=True)).sum(-3)


def normal_residual(x, k, mask, maps, mu=0.0, x_ref=0.0):
    """``||A^H (y - A x) - mu (x - x_ref)|| / ||A^H y||``."""
    x = x.to(C128)
    y = mask.double() * k.to(C128)
    ax = mask.double() * fft2c(maps.to(C128) * x[:, None])
    r = adjoint(y - ax, mask, maps) - mu * (x - x_ref)
    return float(r.norm() / adjoint(y, mask, maps).norm())


LEAST_SQUARES = [
    ("tv_sense_pdhg", {"lam": 0.0}),
    ("condat_vu_tv", {"lam": 0.0}),
    ("tv_sense_admm", {"lam": 0.0, "rho": 1e-4, "cg_iter": 1}),
    ("split_bregman_tv", {"lam": 0.0, "rho": 1e-4}),
    ("tv_sense_admm", {"lam": 0.0}),
    ("tgv_sense_pdhg", {"lam": 0.0}),
    ("pogm_l1_wavelet", {"lam": 0.0, "levels": 2}),
    ("joint_l1_wavelet", {"lam": 0.0, "levels": 2}),
    ("lsqr_sense", {"mu": 0.0}),
]


@pytest.mark.parametrize(("name", "kw"), LEAST_SQUARES)
def test_converged_means_the_true_residual_is_small(name, kw):
    k, maps, mask = problem()
    r = solvers.solve(name, k, mask=mask, maps=maps, tol=TOL, check_every=1, max_iter=500, **kw)
    true = normal_residual(r.image.reshape(1, 32, 32), k, mask, maps)
    print(f"{name} {kw}: {r.status()}, {r.info['residual'].item():.2e}, true {true:.2e}")
    if "converged" in r.status():
        # A primal-dual residual bounds the normal one within 1 + ||A||.
        assert true <= 2 * TOL


def test_pogm_does_not_converge_on_the_previous_gradient():
    k = torch.randn(1, 1, 16, 16, dtype=torch.complex64, generator=torch.Generator().manual_seed(1))
    maps, mask = torch.ones_like(k), torch.ones(16, 16)
    r = solvers.solve(
        "pogm_l1_wavelet",
        k,
        mask=mask,
        maps=maps,
        lam=0.0,
        levels=1,
        lipschitz=2.51,
        x_init=torch.zeros(1, 16, 16, dtype=torch.complex64),
        tol=TOL,
        check_every=1,
        max_iter=200,
    )
    true = normal_residual(r.image.reshape(1, 16, 16), k, mask, maps)
    assert r.status() == ["converged"]
    assert true <= TOL * 1.01
    assert r.info["residual"].item() == pytest.approx(true, rel=1e-2)


@pytest.mark.parametrize("name", ["lsqr_sense", "pcg_sense"])
def test_the_least_squares_residual_is_relative_to_the_adjoint_of_the_data(name):
    k, maps, mask = problem()
    ref = solvers.solve("cg_sense", k, mask=mask, maps=maps, mu=0.05, max_iter=50).image
    x_ref = {"x_ref": ref} if name == "lsqr_sense" else {}
    r = solvers.solve(name, k, mask=mask, maps=maps, mu=0.05, tol=TOL, check_every=1, **x_ref)
    mu = float(r.info["lambda_absolute"])
    got = r.image.reshape(1, 32, 32)
    true = normal_residual(got, k, mask, maps, mu, x_ref.get("x_ref", 0.0))
    if name == "pcg_sense":
        d = 1 / (maps.abs().double().square().sum(1) + mu)
        y = mask.double() * k.to(C128)
        ax = mask.double() * fft2c(maps.to(C128) * got.to(C128)[:, None])
        res = adjoint(y - ax, mask, maps) - mu * got
        true = float((d.sqrt() * res).norm() / (d.sqrt() * adjoint(y, mask, maps)).norm())
    print(f"{name}: {r.status()}, {r.info['residual'].item():.3e}, true {true:.3e}")
    assert r.status() == ["converged"]
    assert r.info["residual"].item() == pytest.approx(true, rel=5e-2)


def test_the_pocs_residual_is_its_last_step():
    k = problem()[0]
    mask = (torch.arange(32) >= 12).float().expand(32, 32)
    kw = {"mask": mask, "pe_axis": "w", "tol": 1e-6, "check_every": 1}
    a, b = (solvers.solve("pocs_pf", k, max_iter=n, **kw) for n in (4, 5))
    x, y = (r.outputs["coil_images"].to(C128) for r in (a, b))
    assert b.info["residual"].item() == pytest.approx(float((y - x).norm() / y.norm()), rel=1e-3)
    assert b.status() == ["max_iter"]


def test_admm_names_its_penalty_and_has_no_step():
    k, maps, mask = problem()
    r = solvers.solve("tv_sense_admm", k, mask=mask, maps=maps, lam=0.003, max_iter=3)
    assert float(r.info["rho"]) == pytest.approx(0.1 * float(r.info["lipschitz"]), rel=1e-6)
    assert r.info["step"].isnan().all()


def test_a_direct_method_reports_that_it_ended():
    k = problem()[0]
    mask = (torch.arange(32) >= 12).float().expand(32, 32)
    r = solvers.solve("homodyne", k, mask=mask, pe_axis="w")
    assert r.status() == ["converged"]
    assert r.info["iterations"].item() == 0


def real_image(n, axis, nyquist):
    """Positive, band limited to ``|k| <= 1``, plus ``nyquist`` times the Nyquist pattern of ``axis``."""
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    smooth = (1.5 - torch.cos(2 * torch.pi * x / n)) * (1.5 - torch.cos(2 * torch.pi * y / n))
    return (smooth + nyquist * (-1.0) ** (x if axis == "w" else y)).to(torch.complex64)


@pytest.mark.parametrize("axis", ["h", "w"])
@pytest.mark.parametrize("side", ["low", "high"])
@pytest.mark.parametrize("name", ["homodyne", "pocs_pf"])
def test_a_real_image_is_recovered_from_partial_kspace(name, side, axis):
    n = 32
    lines = torch.arange(n) < 24 if side == "low" else torch.arange(n) >= 8
    # The high side leaves out the Nyquist line, which is its own mirror: no method can have it.
    image = real_image(n, axis, 0.05 if side == "low" else 0.0)
    k = fft2c(image)[None, None]
    mask = lines.float().expand(n, n)
    mask = mask if axis == "w" else mask.mT
    kw = {} if name == "homodyne" else {"max_iter": 200, "tol": 0.0}
    r = solvers.solve(name, k, mask=mask, pe_axis=axis, **kw)
    err = rel(r.outputs["coil_images"][0, 0], image)
    print(f"{name} keeps the {side} side along {axis}: {err:.2e}")
    assert err < 1e-4


@pytest.mark.parametrize("name", ["homodyne", "pocs_pf"])
def test_half_of_the_lines_or_fewer_is_refused(name):
    k = problem()[0]
    mask = ((torch.arange(32) >= 16) & (torch.arange(32) < 25)).float().expand(32, 32)
    with pytest.raises(ValueError, match="partial_fourier_support"):
        solvers.solve(name, k, mask=mask, pe_axis="w")


# joint_l1_wavelet couples its leading axis, so it has no second item here.
PER_ITEM = [c for c in LEAST_SQUARES if c[0] != "joint_l1_wavelet"]
PER_ITEM += [("pcg_sense", {"mu": 0.01})]
PER_ITEM += [("pogm_l1_wavelet", {"lam": 0.0, "levels": 2, "lipschitz": 2.0})]


@pytest.mark.parametrize(("name", "kw"), PER_ITEM)
def test_zero_maps_are_no_signal_and_an_empty_mask_is_refused(name, kw):
    k, maps = synthetic(items=2, coils=4, h=32, w=32)
    mask = torch.ones(2, 32, 32)
    maps[0] = 0
    r = solvers.solve(name, k, mask=mask, maps=maps, max_iter=5, **kw)
    assert r.status()[0] == "no_signal" and r.status()[1] != "no_signal"
    assert not r.image[0].any()
    mask[1] = 0
    with pytest.raises(ValueError, match="item 1 has no sample"):
        solvers.solve(name, k, mask=mask, maps=maps, **kw)
