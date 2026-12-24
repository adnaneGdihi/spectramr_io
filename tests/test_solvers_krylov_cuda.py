"""CUDA against the host for every row of the Krylov lane and the Douglas-Rachford and SDMM options
of ``tv_sense_admm`` (``precision_table.rs``): the largest difference over the host image's peak."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
from _prior_problems import problem
from _solver_problems import columns, m4raw, on_cuda, peak, synthetic
from spectramr_io import gpu, solvers
from test_solvers_krylov import scattered
from test_solvers_krylov_stops import diverging
from test_solvers_vdamp import density, drawn, fft2c

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
BOUND = 1e-4

WAVE: dict[str, Any] = {"lam": 0.02, "wavelet": "db4", "levels": 2}
ROWS: dict[str, tuple[str, dict[str, Any]]] = {
    "lsmr": ("lsmr_sense", {}),
    "minres": ("minres_sense", {}),
    "chebyshev": ("chebyshev_sense", {}),
    "chebyshev_power": ("chebyshev_sense", {"bound": "power"}),
    "kaczmarz": ("kaczmarz_sense", {"blocks": 3, "relaxation": 1.3}),
    "spdhg": ("spdhg_tv_sense", {"lam": 0.01, "seed": 5}),
    "spdhg_all": ("spdhg_tv_sense", {"lam": 0.01, "seed": 0, "order": "all", "blocks": 2}),
    "saga": ("os_l1_wavelet", {"seed": 5, **WAVE}),
    "subsets": ("os_l1_wavelet", {"seed": 0, "correction": "none", "blocks": 2, **WAVE}),
    "lbfgs": ("lbfgs", {"smoothing": 1e-2, **WAVE}),
    "prox_newton": ("prox_newton_l1_wavelet_tv", {"lam_tv": 0.01, "max_iter": 4, **WAVE}),
    "douglas_rachford": ("tv_sense_admm", {"lam": 0.01, "relaxation": 1.6}),
    "sdmm": ("tv_sense_admm", {"lam": 0.01, "data_rho": 0.5, "relaxation": 1.4}),
}


def held(name, data, output="image", empty=True, **kw: Any):
    kw: dict[str, Any] = {"tol": 0.0, "max_iter": 30} | kw
    host, dev = solvers.solve(name, data, **kw), solvers.solve(name, data.cuda(), **on_cuda(kw))
    a, b = dev.outputs[output], host.outputs[output]
    assert a.is_cuda and dev.info["backend"] == "cuda" and dev.status() == host.status()
    items = len(b) - 1 if empty else len(b)
    err = max(peak(a[i].cpu(), b[i]) for i in range(items))
    print(f"{name}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= BOUND
    if empty:
        assert not a[-1].any()
    for key in ("data_residual", "objective", "lambda_absolute"):
        got, want = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(got, want, rtol=1e-3, atol=1e-6, equal_nan=True), key
    return host


@pytest.mark.parametrize("case", ROWS)
def test_a_cartesian_row_agrees_with_the_host(case):
    name, kw = ROWS[case]
    k, mask, maps, _ = problem(h=40, w=24)
    k = torch.cat([k, 1e3 * k.flip(-1) * mask, 0 * k])
    held(name, k, mask=mask, maps=maps, **kw)


def test_the_bound_sees_one_part_in_a_hundred_of_the_weight():
    k, mask, maps, _ = problem(h=40, w=24)
    for name, key in (("minres_sense", "mu"), ("spdhg_tv_sense", "lam"), ("lbfgs", "lam")):
        kw: dict[str, Any] = {"mask": mask, "maps": maps, "tol": 0.0, "max_iter": 30}
        if solvers.solver_meta(name)["draws"]:
            kw["seed"] = 5
        calls: list[dict[str, Any]] = [kw | {key: v} for v in (0.05, 0.0505)]
        a, b = (solvers.solve(name, k, **call).image for call in calls)
        assert peak(b, a) > BOUND, name


@pytest.mark.parametrize("name", ["gmres_sense_b0", "bicgstab_sense_b0"])
def test_off_resonance_agrees_with_the_host(name):
    data, maps, arrays, *_ = scattered(20.0)
    data = torch.cat([data, 1e3 * data.flip(-1), 0 * data])
    kw: dict[str, Any] = {"maps": maps, "arrays": arrays, "segments": 8, "mu": 0.02}
    held(name, data, max_iter=4 if name.startswith("gmres") else 20, **kw)


@pytest.mark.parametrize("name", ["gmres_spirit", "bicgstab_spirit"])
def test_the_spirit_rows_agree_with_the_host(name):
    k, _ = synthetic(items=1, coils=5, h=40, w=32)
    g = torch.Generator().manual_seed(2)
    k = k + 0.01 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    mask = columns(32, 2, 14, 40)
    data = torch.cat([k, 1e3 * k.flip(-2)]) * mask
    steps: dict[str, Any] = (
        {"max_iter": 2, "restart": 8} if name.startswith("gmres") else {"max_iter": 12}
    )
    host = held(name, data, output="kspace", empty=False, mask=mask, **steps)
    # The held samples set the peak of k-space: the values solved for against their own.
    dev = solvers.solve(name, data.cuda(), mask=mask.cuda(), tol=0.0, **steps)
    a, b = (r.outputs["kspace"].cpu() * (1 - mask) for r in (dev, host))
    err = max(peak(x, y) for x, y in zip(a, b, strict=True))
    print(f"{name}: over the unsampled points {err:.2e}")
    assert err <= BOUND


@pytest.mark.parametrize("onsager", ["fitted", "alpha"])
@pytest.mark.parametrize("shared", [True, False])
def test_vdamp_agrees_with_the_host(onsager, shared):
    """The thresholds come from a grid, so a tie between two of them would part the devices."""
    image = fft2c(synthetic(items=1, coils=1, h=64, w=64)[0], inverse=True)[0, 0]
    p = density(64)
    k, mask = drawn(image / image.abs().max(), p, 0.03)
    k = torch.cat([k, 1e3 * k, 0 * k])
    prob = p if shared else torch.stack([p, 0.9 * p, p])
    kw: dict[str, Any] = {
        "mask": mask,
        "arrays": {"probability": prob},
        "onsager": onsager,
        "levels": 3,
    }
    held("vdamp", k, noise_std=0.03, max_iter=10, **kw)


def test_a_diverging_vdamp_gives_back_the_same_estimate():
    _, k, kw = diverging()
    host = held("vdamp", torch.cat([k, 0 * k]), max_iter=60, **kw)
    dev = solvers.solve("vdamp", k.cuda(), max_iter=60, tol=0.0, **on_cuda(kw))
    assert host.status()[0] == dev.status()[0] == "diverged"
    assert float(dev.info["residual"][0]) == pytest.approx(
        float(host.info["residual"][0]), rel=1e-3
    )


def test_m4raw_agrees_with_the_host():
    k, maps = m4raw()
    g = torch.Generator().manual_seed(1)
    mask = (torch.rand(256, 256, generator=g) < density(256)).float()
    kw: dict[str, Any] = {"mask": mask, "maps": maps, "empty": False, "max_iter": 20}
    for name, more in ROWS.values():
        held(name, k, **(kw | more | {"max_iter": 3 if "newton" in name else 20}))
    held("vdamp", k[:, :1], empty=False, mask=mask, arrays={"probability": density(256)})
