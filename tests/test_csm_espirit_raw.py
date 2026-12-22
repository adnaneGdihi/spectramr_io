"""``espirit_maps`` against the owner's torch ESPIRiT (``estimate_csm_espirit``): the
soft-weighted, unnormalised maps and the subspace outputs, on CPU and CUDA.

The owner takes its torch path for a k-space that requires grad (and on CUDA), so the reference
is independent of the host kernel. Both remove the reference coil's phase, so the maps compare
elementwise: ``max |a - b| <= TOL`` on unit-norm maps.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
owner = pytest.importorskip("spectramr.infrastructure.physics.coil_sensitivity")

import spectramr_io
from spectramr_io import csm_calibrated as cc
from spectramr_io import gpu
from test_csm_power_iter import needs_cuda, phantom

TOL = 1e-4
CASES = {
    "default": {},
    "sigma": {"sigma_threshold": 0.08},
    "keep": {"max_n_keep": 40},
    "ref": {"phase_ref_coil": 2},
    "rect": {"acs_size": (24, 32)},
    "threshold": {"eigen_threshold": 0.8, "kernel_size": 5},
}


def reference(k, return_subspace=False, **kw):
    """The owner's torch path (autograd input), detached."""
    made = owner.estimate_csm_espirit(
        k.clone().requires_grad_(), k.shape[1], return_subspace=return_subspace, **kw
    )
    return type(made)(*(t.detach() for t in made)) if return_subspace else made.detach()


def err(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype and got.device == want.device
    return (got - want).abs().max().item()


def check(k, ref_k, **kw):
    want = reference(ref_k, return_subspace=True, **kw)
    plain = spectramr_io.espirit_maps(k, **kw)
    made = spectramr_io.espirit_maps(k, return_subspace=True, **kw)
    assert torch.equal(plain, made.maps)
    for name, a, b in zip(made._fields, made, want, strict=True):
        assert err(a, b.to(a.device)) <= TOL, name


@pytest.mark.parametrize("case", CASES)
def test_cpu_matches_the_owner(case):
    k = phantom((2, 4, 64, 48), amp=50.0)
    check(k, k, **CASES[case])


def test_raw_maps_are_the_calibrated_ones_before_the_unit_rss_step():
    k = phantom((1, 4, 64, 48), amp=50.0)
    raw = spectramr_io.espirit_maps(k)
    unit = cc.estimate_smaps_calibrated(k, log_scaled=False, method="espirit")
    assert (raw.abs().square().sum(1) < 0.5).any()  # soft-weighted: the background stays small
    assert torch.equal(spectramr_io.coil_ops.unit_coil_rss(raw, 1), unit)


def test_the_options_are_stamped_and_bad_ones_raise():
    k = phantom((1, 4, 32, 32), amp=50.0)
    prov: dict = {}
    spectramr_io.espirit_maps(k, max_n_keep=9, acs_size=20, provenance=prov)
    assert prov["backends"] == {"coils:espirit": "cpu"}
    assert prov["options"]["coils:espirit"]["max_n_keep"] == 9
    assert prov["options"]["coils:espirit"]["acs_size"] == (20, 20)
    with pytest.raises(TypeError):
        spectramr_io.espirit_maps(k, sigma=0.1)
    for bad in (
        {"phase_ref_coil": 4},
        {"sigma_threshold": -1.0},
        {"eigen_threshold": 1.0},
        {"max_n_keep": -1},
        {"kernel_size": 0},
        {"acs_size": (8, 0)},
    ):
        with pytest.raises(ValueError):
            spectramr_io.espirit_maps(k, **bad)
    with pytest.raises(TypeError, match="complex64"):
        spectramr_io.espirit_maps(k.to(torch.complex128))


@needs_cuda
@pytest.mark.parametrize("case", CASES)
def test_cuda_matches_the_owner(case):
    k = phantom((2, 4, 64, 48), amp=50.0)
    # The owner runs on the host: its own CUDA path differs from its host path by up to 1e-3.
    check(k.cuda(), k, **CASES[case])
    gpu.check()


@needs_cuda
def test_cuda_raw_maps_do_not_synchronise():
    k = phantom((2, 8, 48, 40), amp=50.0).cuda()
    spectramr_io.espirit_maps(k, return_subspace=True, acs_size=(32, 24))
    torch.cuda.synchronize()
    prov: dict = {}
    torch.cuda.set_sync_debug_mode("error")
    try:
        made = spectramr_io.espirit_maps(
            k, return_subspace=True, acs_size=(32, 24), provenance=prov
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert prov["backends"] == {"coils:espirit": "cuda"}
    assert all(t.is_cuda for t in made)
    gpu.check()
