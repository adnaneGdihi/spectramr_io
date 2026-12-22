"""CUDA against host for the lane's methods: ``solver:nuclear``, ``solver:llr``,
``solver:temporal_fft``, ``solver:l_plus_s`` and ``solver:subspace_cg`` (``precision_table.rs``).

The bound is on the largest difference over the host image's peak.
"""

import pytest

torch = pytest.importorskip("torch")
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
        kw["arrays"] = {"basis": torch.eye(frames, 2, dtype=torch.complex64)}
    host = solvers.solve(name, k, mask=mask, maps=maps, **kw)
    if "arrays" in kw:
        kw["arrays"] = {n: v.cuda() for n, v in kw["arrays"].items()}
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert dev.image.is_cuda and dev.info["backend"] == "cuda"
    for key, want in host.outputs.items():
        err = max(peak(d, h) for d, h in zip(dev.outputs[key].cpu(), want, strict=True))
        print(f"{name} {frames} {key}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= 1e-4
    for key in ("data_residual", "objective", "lambda_absolute", "lipschitz"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), key
    again = solvers.solve(name, k.cuda(), mask=mask.cuda(), maps=maps.cuda(), **kw)
    assert torch.equal(again.image, dev.image)
