"""A CUDA entry has no host thread pool, so a non-None ``threads`` raises before any GPU work."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import coverage, dispatch
from spectramr_io.csm_calibrated import _Request
from spectramr_io.masks import _budget

CUDA = torch.device("cuda", 0)
REQ = _Request("power_iter", False, 24, 6, 0.95, None, None, 1e-8, 4)
X = torch.zeros(1, 2, 4, 4)

CASES = {
    "nex_average": ((X,), {"registration": "none"}),
    "linalg:eigh": ((torch.zeros(1, 2, 2, dtype=torch.complex64),), {}),
    "select:percentile": ((X.reshape(-1),), {"percentiles": (50.0,)}),
    "coils:power_iter": ((X,), {"kernel_size": 3, "num_iter": 1}),
    "coils:calibrated_maps": ((X,), {"req": REQ}),
    "coils:espirit": ((X,), {"req": REQ}),
    "coils:unit_rss": ((X,), {"coil_axis": 1, "eps": 1e-8}),
    "coils:mix": ((torch.zeros(2, 1, dtype=torch.complex64), X), {}),
    "coils:sense_combine": ((X, X), {"coil_axis": 1, "min_support_frac": None}),
    "coils:rss": ((X,), {"axis": 1, "keepdim": True}),
    "coils:magnitude": ((X,), {}),
    "coils:mask_covariance": ((X, X), {}),
    "coils:coil_subset_keep": ((), {"coils": 2, "indices": [0]}),
    "window:extract": ((X,), {}),
    "window:accumulate": ((X, X, X), {"geo": ()}),
    "window:finish": ((X, X), {}),
    "resample:area": ((X,), {"size": (2, 2)}),
    "resample:grid": ((X,), {}),
    "resample:interpolate": ((X,), {"size": (2, 2)}),
    "resample:grid_sample": ((X, X), {}),
    "nufft:toeplitz_kernel": ((torch.zeros(2, 4),), {"size": (2, 2)}),
    "nufft:toeplitz_apply": ((torch.zeros(4, 4, dtype=torch.complex64), X), {}),
    "transform:gaussian_filter": ((X,), {"sigmas": (1.0, 1.0, 1.0, 1.0)}),
    "transform:correlate1d": ((X,), {"weights": [1.0], "axis": 0}),
    "norm:zscore": ((X,), {}),
    "norm:minmax": ((X,), {}),
    "norm:percentile": ((X,), {}),
    "norm:kspace_normalize": ((X,), {}),
    "norm:kspace_denormalize": ((X,), {"scale": 1.0}),
    "select:topk": ((X,), {"k": 1, "largest": True, "stable": True}),
    "select:kthvalue": ((X,), {"k": 1}),
    "select:argsort": ((X,), {"descending": False, "stable": True}),
    "saturation:prepare": ((X,), {"spec": None}),
    "scanner_twin:parcels": ((X,), {"flat": [], "scan": (), "shape": ()}),
    "scanner_twin:streamlines": ((X, X, X, X), {"most": 1}),
    "scanner_twin:noise": ((X, torch.zeros(4)), {"seed": 0}),
    "solvers:solve": ((X,), {"method": "zero_filled", "call": None, "params": {}}),
    "solvers:steps": ((X,), {"method": "pnp_fista", "call": None, "params": {}}),
}
#: Ops whose entries take no ``threads`` at all.
NO_THREADS = {
    "reorient",
    "nufft:forward3d",
    "nufft:adjoint3d",
    "window:weight",
    "scanner_twin:scan",
    "scanner_twin:play",
    "patient_twin:grow",
    "patient_twin:render",
    "spatial:register",
    "spatial:deform",
    "spatial:mask",
    "spatial:brain",
    "cleanup:deface",
    "cleanup:n4",
    "cleanup:unring",
    "cleanup:susceptibility",
    "cleanup:unwarp",
    "diffusion:kurtosis",
    "diffusion:response",
    "diffusion:csd",
    "diffusion:peaks",
    "diffusion:noddi",
    "diffusion:track",
    "diffusion:track_fod",
} | {f"transform:{n}" for n in ("flip", "crop", "pad", "unary", "shift_kspace", "fourier_shift")}


@pytest.fixture
def as_cuda(monkeypatch):
    monkeypatch.setattr(dispatch, "device_of", lambda *a, **k: CUDA)


def test_every_cuda_entry_that_ignores_threads_is_covered():
    assert set(CASES) == set(coverage.TENSOR_OPS) - coverage.CUDA_THREADS - NO_THREADS


@pytest.mark.parametrize("name", sorted(CASES))
def test_cuda_entry_refuses_threads_before_the_gpu(as_cuda, name):
    args, kw = CASES[name]
    kw = {"threads": 2, **kw} if name not in ("coils:calibrated_maps", "coils:espirit") else kw
    with pytest.raises(ValueError, match="threads is a host knob"):
        dispatch.op(name, *args, **kw)


def test_noise_fit_still_takes_threads():
    """The public entry on a real CUDA tensor accepts ``threads`` (the host calibration step reads it)."""
    from spectramr_io import gpu, noise_fit

    if not (gpu.available() and torch.cuda.is_available()):
        pytest.skip("needs a CUDA device and a --features cuda wheel")
    nf = pytest.importorskip(
        "test_noise_fit"
    )  # its synthetic scan builder; needs the owner modules
    k, sup = nf.make_kspace(2, 4, 64, 64, nf.make_sigma(4), cols=nf.band(64, 8, 55))
    k, sup = k.cuda(), sup.cuda()
    with_threads = noise_fit.fit_covariance(k, sup, threads=2)
    assert with_threads.backend == "cuda" and with_threads.covariance.is_cuda
    assert torch.equal(with_threads.covariance, noise_fit.fit_covariance(k, sup).covariance)
    with pytest.raises(ValueError, match="threads"):
        noise_fit.fit_covariance(k, sup, threads=0)


@pytest.mark.parametrize("fn", [_budget.timestep_masks, _budget.cascade])
def test_cuda_masks_refuse_threads(fn):
    with pytest.raises(ValueError, match="threads is a host knob"):
        if fn is _budget.cascade:
            fn("f", {}, {}, seed=0, shape=(4, 4), device=CUDA, threads=2)
        else:
            fn("f", {}, {}, [1], seed=0, indices=[0], shape=(4, 4), device=CUDA, threads=2)
