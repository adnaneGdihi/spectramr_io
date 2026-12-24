"""The methods that ask for a denoiser, on the host: against a registered method, a dense solve and
the rules every method obeys."""

import pytest

torch = pytest.importorskip("torch")
from _denoisers import drive, smooth, soft_haar
from _dynamic_problems import Dense, dft2
from _solver_problems import line_mask, rel, synthetic
from spectramr_io import solvers

NAMES = solvers.list_solvers(denoiser=True)
LAM = 0.01


def problem(items=2, h=32, w=24):
    k, maps = synthetic(items=items, coils=4, h=h, w=w)
    mask = line_mask(w, 2, 6).expand(items, h, w).contiguous()
    return k * mask[:, None], {"mask": mask, "maps": maps}


def own(name):
    return {"lam": 0.5} if name == "red" else {}


def test_the_registry_keeps_them_apart():
    assert NAMES == ["pnp_fista", "pnp_admm", "red"]
    assert not set(NAMES) & set(solvers.list_solvers())
    k, kw = problem()
    for name in NAMES:
        assert solvers.solver_meta(name)["denoiser"]
        with pytest.raises(ValueError, match="asks for a denoiser"):
            solvers.solve(name, k, **kw, **own(name))
    with pytest.raises(ValueError, match="cg_sense runs through"):
        solvers.steps("cg_sense", k, **kw)


@pytest.mark.parametrize("momentum", ["none", "nesterov"])
def test_a_haar_threshold_gives_l1_wavelet_iteration_for_iteration(momentum):
    k, kw = problem()
    it = solvers.steps("pnp_fista", k, momentum=momentum, tol=0.0, max_iter=12, **kw)
    t = LAM * it.stat("data_scale") * it.stat("step")
    for n in range(1, 13):
        assert it.step(soft_haar(it.point, t)) == (n < 12)
        want = solvers.solve(
            "l1_wavelet", k, wavelet="haar", levels=1, lam=LAM, momentum=momentum,
            tol=0.0, max_iter=n, **kw,
        )  # fmt: skip
        got = it.result()
        assert rel(got.image, want.image) < 2e-6, n
        assert torch.equal(got.info["iterations"], want.info["iterations"])
        assert torch.allclose(got.info["data_residual"], want.info["data_residual"], rtol=1e-4)


@pytest.mark.parametrize("form", ["fixed_point", "gradient"])
def test_red_ends_where_its_gradient_is_zero(form):
    """The gradient is computed apart from the solver, in complex128."""
    k, kw = problem()
    it = solvers.steps("red", k, lam=0.3, form=form, tol=1e-5, max_iter=2000, **kw)
    r = drive(it, smooth)
    assert r.status() == ["converged"] * 2
    d, x = Dense(k, kw["mask"], kw["maps"]), r.image.to(torch.complex128)
    lam = r.info["lambda_absolute"][:, None, None]
    g = torch.linalg.vector_norm(d.normal(x) - d.b + lam * (x - smooth(x)), dim=(-2, -1))
    # The test is on the iterate before the one returned, which is no worse for this denoiser.
    assert (g <= 1.3e-5 * torch.linalg.vector_norm(d.b, dim=(-2, -1))).all()


def test_red_and_pnp_with_the_matching_prox_agree():
    """``D = (1 + t (1 - smooth))^-1`` is the prox of RED's quadratic for the linear ``smooth``."""
    k, kw = problem(items=1)
    red = drive(solvers.steps("red", k, lam=0.3, tol=1e-6, max_iter=500, **kw), smooth)
    lam = red.info["lambda_absolute"]
    delta = torch.zeros(1, *k.shape[-2:], dtype=torch.complex128)
    delta[..., 0, 0] = 1
    response = torch.fft.fft2(delta - smooth(delta)).real

    def prox(t):
        gain = 1 / (1 + t[:, None, None] * response)
        return lambda v: torch.fft.ifft2(gain * torch.fft.fft2(v)).to(torch.complex64)

    for name, scale in (("pnp_fista", "step"), ("pnp_admm", "rho")):
        it = solvers.steps(name, k, tol=1e-6, max_iter=1000, **kw)
        t = lam * it.stat("step") if scale == "step" else lam / it.stat("rho")
        assert rel(drive(it, prox(t)).image, red.image) < 1e-4, name


def test_the_fixed_point_of_red_is_half_quadratic_splitting():
    """``x = argmin 1/2 ||A x - y||^2 + lam/2 ||x - z||^2``, ``z = D(x)``. One coil: the data step is a
    division in k-space, so each iterate has a closed form, taken here in complex128. The fixed point
    is not that of ADMM."""
    k, kw = problem(items=1)
    k, mask = k[:, :1], kw["mask"]

    def data_step(z, lam):
        return dft2((mask * k[:, 0] + lam * dft2(z)) / (mask + lam), inverse=True)

    options = {"mask": mask, "lam": 3.0}
    it = solvers.steps("red", k, tol=0.0, max_iter=12, **options)
    lam = float(it.stat("lambda_absolute")[0])
    x = dft2(mask * k[:, 0].to(torch.complex128), inverse=True)
    for n in range(1, 13):
        x = data_step(smooth(x), lam)
        assert it.step(smooth(it.point)) == (n < 12)
        assert rel(it.result().image, x) < 2e-6, n
    stop = {"mask": mask, "tol": 1e-6, "max_iter": 2000}
    hqs = drive(solvers.steps("red", k, lam=3.0, **stop), smooth)
    # Some gains of `smooth` are negative, and ADMM itself diverges on them for a small rho.
    admm = drive(solvers.steps("pnp_admm", k, rho=3.0, **stop), smooth)
    assert hqs.status() == admm.status() == ["converged"]
    x = hqs.image.to(torch.complex128)
    assert rel(data_step(smooth(x), lam).to(torch.complex64), hqs.image) < 3e-6
    assert rel(admm.image, hqs.image) > 1e-3


def test_admm_reports_the_data_step_on_the_last_denoised_image():
    k, kw = problem(items=1)
    long, short = (solvers.steps("pnp_admm", k, rho=3.0, tol=0.0, max_iter=n, **kw) for n in (3, 2))
    for it in (long, short):
        it.step(smooth(it.point))
    ahead = long.result().image
    short.step(smooth(short.point))
    assert torch.equal(ahead, short.result().image)


@pytest.mark.parametrize("name", NAMES)
def test_items_threads_scale_and_no_signal(name):
    k, kw = problem(items=1)
    batch = torch.cat([k, 300 * k, 0 * k])
    options = {"max_iter": 8, "tol": 0.0, **own(name)}
    whole = drive(solvers.steps(name, batch, threads=4, **kw, **options), smooth)
    assert whole.status() == ["max_iter", "max_iter", "no_signal"]
    assert not whole.image[2].any()
    for i in range(2):
        one = drive(solvers.steps(name, batch[i : i + 1], threads=1, **kw, **options), smooth)
        assert torch.equal(one.image[0], whole.image[i])
    assert rel(whole.image[1] / 300, whole.image[0]) < 1e-5


@pytest.mark.parametrize("name", NAMES)
def test_the_adjoint_and_a_change_in_place_give_the_same_solve(name):
    k, kw = problem()
    options = {"max_iter": 6, **own(name)}
    want = drive(solvers.steps(name, k, **kw, **options), smooth)
    b = Dense(k, kw["mask"], kw["maps"]).b.to(torch.complex64)
    from_b = drive(solvers.steps(name, adjoint=b, **kw, **options), smooth)
    assert rel(from_b.image, want.image) < 1e-5
    assert from_b.info["data_residual"].isnan().all()
    it = solvers.steps(name, k, **kw, **options)
    while it.running:
        point = it.point
        point.copy_(smooth(point))
        it.step(point)
    assert torch.equal(it.result().image, want.image)


@pytest.mark.parametrize("name", NAMES)
def test_what_a_step_refuses(name):
    k, kw = problem()
    it = solvers.steps(name, k, max_iter=1, **kw, **own(name))
    x = it.point
    with pytest.raises(TypeError, match="complex64"):
        it.step(x.real)
    with pytest.raises(ValueError, match="must be"):
        it.step(x[:1])
    with pytest.raises(ValueError, match="requires grad"):
        it.step(x.clone().requires_grad_())
    with pytest.raises(ValueError, match="unknown number"):
        it.stat("nothing")
    assert not it.step(x)
    with pytest.raises(ValueError, match="ended"):
        it.step(x)
    with pytest.raises(ValueError, match="NaN"):
        solvers.steps(name, k * float("nan"), **kw, **own(name))
