"""``kt_blast`` on the host against the published closed form in float64, and the rules every
method obeys."""

import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import Dense, frames_dft, lattice, low_resolution, moving, tsao
from _solver_problems import rel
from spectramr_io import solvers

SMALL = {"frames": 4, "h": 12, "w": 12}


def problem(accel=4, centre=0, frames=8, h=32, w=24, noise=0.003):
    """The moving disc on a k-t lattice: ``(kspace, mask, maps, truth, training)``."""
    _, _, maps, truth = moving(frames, h, w)
    d = Dense(maps[:1] * truth[:, None], torch.ones(frames, h, w), maps)
    g = torch.Generator().manual_seed(3)
    k = d.forward(truth.to(torch.complex128))
    k = k + noise * torch.randn(k.shape, dtype=k.dtype, generator=g)
    k = k.to(torch.complex64)
    mask = lattice(frames, w, accel, centre, h)
    return k * mask[:, None], mask, maps, truth, low_resolution(k, maps, 5)


def scaled(k, name="lambda_absolute"):
    return float(k.info[name].max())


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("centre", [0, 4])
def test_it_is_the_published_closed_form(centre, baseline):
    k, mask, maps, _, training = problem(accel=3, centre=centre, **SMALL)
    kw = {"x_ref": training.mean(0, keepdim=True).expand(4, -1, -1).contiguous()}
    kw = kw if baseline else {}
    call = {"mask": mask, "maps": maps, "arrays": {"training": training}, **kw}
    r = solvers.solve("kt_blast", k, mu=1e-3, tol=1e-7, max_iter=400, **call)
    top = frames_dft(training.to(torch.complex128) - kw.get("x_ref", 0)).abs().max()
    want_mu = 1e-3 * scaled(r, "lipschitz") * float(top) ** 2
    assert scaled(r) == pytest.approx(want_mu, rel=1e-5)
    want = tsao(k, mask, maps, training, want_mu, kw.get("x_ref"))
    assert rel(r.image, want) < 1e-4
    absolute = {"mu": want_mu, "lambda_scale": "absolute", "tol": 1e-7, "max_iter": 400}
    assert rel(solvers.solve("kt_blast", k, **absolute, **call).image, want) < 1e-4


@pytest.mark.parametrize("hostile", [False, True])
def test_the_reported_residual_and_objective_hold_outside_the_solver(hostile):
    k, mask, maps, _, training = problem()
    kw = {"mu": 1e-3, "tol": 1e-4, "max_iter": 1 if hostile else 200}
    r = solvers.solve("kt_blast", k, mask=mask, maps=maps, arrays={"training": training}, **kw)
    d, x = Dense(k, mask, maps), r.image.to(torch.complex128)
    w = frames_dft(training.to(torch.complex128)).abs()
    q = frames_dft(x) / w
    left = w * frames_dft(d.b - d.normal(x)) - scaled(r) * q
    truth = float(torch.linalg.vector_norm(left) / torch.linalg.vector_norm(w * frames_dft(d.b)))
    assert float(r.info["residual"].max()) == pytest.approx(truth, rel=1e-2, abs=1e-6)
    assert r.status() == (["max_iter"] if hostile else ["converged"])
    assert truth > 1e-4 if hostile else truth <= 1.3e-4
    value = d.fit(x) + 0.5 * scaled(r) * float(q.abs().square().sum())
    assert float(r.info["objective"].max()) == pytest.approx(value, rel=1e-5)


def test_items_threads_scale_and_a_shared_training_series():
    k, mask, maps, _, training = problem()
    kw = {"mask": mask, "maps": maps, "mu": 1e-3}
    batch = torch.stack([k, 300 * k, 0 * k])
    own = torch.stack([training, 300 * training, 0 * training])
    whole = solvers.solve("kt_blast", batch, arrays={"training": own}, threads=4, **kw)
    assert whole.status() == ["converged", "converged", "no_signal"]
    assert not whole.image[2].any()
    for i in range(2):
        one = solvers.solve("kt_blast", batch[i], arrays={"training": own[i]}, threads=1, **kw)
        assert torch.equal(one.image, whole.image[i])
    assert rel(whole.image[1] / 300, whole.image[0]) < 1e-5
    # The relative mu does not read the units of the training data.
    shared = solvers.solve("kt_blast", batch, arrays={"training": training[None]}, **kw)
    assert torch.equal(shared.image[0], whole.image[0])
    assert rel(shared.image[1], whole.image[1]) < 1e-5


def test_it_helps_where_the_coils_no_longer_separate_the_aliases():
    """Each at the best weight of one grid. In float64: 0.098 against 0.134 at four times, and at
    three times, where SENSE alone resolves the aliases, 0.074 against 0.023."""
    best = {}
    for accel in (3, 4):
        k, mask, maps, truth, training = problem(accel)
        kw = {"mask": mask, "maps": maps}
        given = {"arrays": {"training": training}}
        for name, more in (("kt_blast", given), ("cg_sense", {})):
            runs = [solvers.solve(name, k, mu=10.0**-m, **kw, **more) for m in range(3, 7)]
            best[name, accel] = min(rel(r.image, truth) for r in runs)
    print(best)
    assert best["kt_blast", 4] < 0.9 * best["cg_sense", 4]
    assert best["kt_blast", 3] > best["cg_sense", 3]


def test_refusals_and_the_lattice():
    k, mask, maps, _, training = problem()
    kw = {"mask": mask, "maps": maps, "mu": 1e-3}
    given = {"training": training}
    with pytest.raises(ValueError, match="kt_blast: requires the array training"):
        solvers.solve("kt_blast", k, **kw)
    with pytest.raises(ValueError, match="kt_blast: mu is required"):
        solvers.solve("kt_blast", k, mask=mask, maps=maps, arrays=given)
    with pytest.raises(ValueError, match=r"kt_blast: training must be \(\d+, \d+, \d+\) per item"):
        solvers.solve("kt_blast", k, arrays={"training": training[:, :8]}, **kw)
    said = {
        "the training data of item 0": 0 * training,
        "training holds a NaN": training + torch.nan,
    }
    for what, bad in said.items():
        with pytest.raises(ValueError, match=f"kt_blast: {what}"):
            solvers.solve("kt_blast", k, arrays={"training": bad}, **kw)
    with pytest.raises(ValueError, match="kt_blast.*no sample"):
        solvers.solve("kt_blast", k, arrays=given, **kw | {"mask": 0 * mask})
    solvers.solve("kt_blast", k, arrays=given, strict=True, **kw)
    fixed = mask[:1].expand_as(mask).contiguous()
    with pytest.raises(ValueError, match="off_kt_lattice"):
        solvers.solve("kt_blast", k, arrays=given, strict=True, **kw | {"mask": fixed})
