"""CUDA against host for the lane's methods: ``solver:nuclear``, ``solver:llr``,
``solver:temporal_fft``, ``solver:l_plus_s`` and ``solver:subspace_cg`` (``precision_table.rs``).

The bound is on the largest difference over the host image's peak.
"""

import pytest

torch = pytest.importorskip("torch")
from _lowrank_problems import full, series, svt
from _solver_problems import line_mask, peak, synthetic
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
CASES = {
    "nuclear": {"lam": 0.02},
    "llr": {"lam": 0.02, "seed": 5, "block": 7},
    "temporal_fft": {"lam": 0.02},
    "l_plus_s": {"lam_low_rank": 0.02, "lam_sparse": 0.01},
    "subspace_cg": {"mu": 0.01},
}


@pytest.mark.parametrize("frames", [2, 3, 32])
@pytest.mark.parametrize("name", CASES)
def test_a_method_agrees_with_the_host(name, frames):
    k, maps = synthetic(items=2 * frames, coils=4, h=40, w=36)
    k = k.reshape(2, frames, 4, 40, 36).clone()
    k[1] *= 1e3
    maps, mask = maps[:1], line_mask(36, 2, 8)
    kw = {"max_iter": 20, "tol": 0.0} | CASES[name]
    if name == "subspace_cg":
        g = torch.Generator().manual_seed(1)
        a = torch.randn(frames, 2, dtype=torch.complex64, generator=g)
        kw["arrays"] = {"basis": torch.linalg.qr(a)[0].contiguous()}
    host = solvers.solve(name, k, mask=mask, maps=maps, **kw)
    if "arrays" in kw:
        kw["arrays"] = {n: v.cuda() for n, v in kw["arrays"].items()}
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert dev.image.is_cuda and dev.info["backend"] == "cuda"
    for key, want in host.outputs.items():
        err = max(peak(d, h) for d, h in zip(dev.outputs[key].cpu(), want, strict=True))
        print(f"{name} {frames} {key}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= 1e-4
    assert dev.status() == host.status()
    assert torch.equal(dev.info["iterations"].cpu(), host.info["iterations"])
    # The residual is a difference of float32 iterates: two digits are what they share.
    assert torch.allclose(dev.info["residual"].cpu(), host.info["residual"], rtol=0.1, atol=1e-6)
    for key in ("data_residual", "objective", "lambda_absolute", "lipschitz"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), key
    again = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert torch.equal(again.image, dev.image)


@pytest.mark.parametrize("name", CASES)
def test_a_tolerance_stops_both_devices_at_the_same_test(name):
    k, maps = synthetic(items=8, coils=4, h=40, w=36)
    k = k.reshape(2, 4, 4, 40, 36)
    maps, mask = maps[:1], line_mask(36, 2, 8)
    kw = {"tol": 3e-3, "check_every": 1, "max_iter": 200} | CASES[name]
    if name == "llr":
        kw["shift"] = "fixed"
    if name == "subspace_cg":
        kw["arrays"] = {"basis": torch.eye(4, 2, dtype=torch.complex64)}
    host = solvers.solve(name, k, mask=mask, maps=maps, **kw)
    if "arrays" in kw:
        kw["arrays"] = {n: v.cuda() for n, v in kw["arrays"].items()}
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert host.status() == ["converged"] * 2 and dev.status() == host.status()
    assert (dev.info["iterations"].cpu() - host.info["iterations"]).abs().max() <= 1
    assert peak(dev.image.cpu(), host.image) <= 1e-3


SPECTRA = {
    "zero": [0.0, 0.0, 0.0, 0.0],
    "rank_deficient": [4.0, 1.5, 0.0, 0.0],
    "repeated": [2.0, 2.0, 2.0, 0.5],
}


@pytest.mark.parametrize("spectrum", SPECTRA)
def test_thresholding_on_cuda_is_numpys(spectrum):
    x = series(SPECTRA[spectrum], h=80, w=48)
    k, mask = full(x)
    kw = {"lambda_scale": "absolute", "max_iter": 1, "tol": 0.0, "lam": 0.7}
    r = solvers.solve("nuclear", k.cuda(), mask=mask.cuda(), **kw)
    assert (r.image.cpu() - svt(x, 0.7)[0]).abs().max() < 2e-6


@pytest.mark.parametrize("name", CASES)
def test_cuda_reports_no_signal_and_an_empty_mask_as_the_host_does(name):
    k, maps = synthetic(items=8, coils=4, h=40, w=36)
    k = k.reshape(2, 4, 4, 40, 36).clone()
    k[1] = 0
    maps, mask = maps[:1], line_mask(36, 2, 8)
    kw = dict(CASES[name])
    host_kw, dev_kw = dict(kw), dict(kw)
    if name == "subspace_cg":
        basis = torch.eye(4, 2, dtype=torch.complex64)
        host_kw["arrays"], dev_kw["arrays"] = {"basis": basis}, {"basis": basis.cuda()}
    host = solvers.solve(name, k, mask=mask, maps=maps, **host_kw)
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **dev_kw)
    assert dev.status() == host.status()
    assert dev.status()[1] == "no_signal" != dev.status()[0]
    assert not dev.image[1].any() and dev.image[0].any()
    with pytest.raises(ValueError, match=name):
        solvers.solve(name, k.cuda(), mask=0 * mask.cuda(), maps=maps.cuda(), **dev_kw)
