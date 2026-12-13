"""Calibrated coil maps against ``coil_sensitivity.estimate_smaps_calibrated``, synthetic and M4Raw.

The tolerances and the gauge are those of ``test_csm_power_iter.py`` (the power iteration dominates
the error; the confinement, decompression and unit-RSS steps add at most a few ulp). ``PARITY``
lines carry the measured maxima.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
owner = pytest.importorskip("spectramr.infrastructure.physics.coil_sensitivity")

from spectramr_io import csm_calibrated as cc  # noqa: E402
from test_csm_power_iter import (  # noqa: E402
    REAL,
    TOL_DEVICE,
    TOL_GAUGE,
    TOL_OWNER,
    gauge,
    needs_cuda,
    phantom,
    relerr,
    report,
)

#: (shape, acs_size, kernel_size): even/odd grids and windows, an ACS larger than the grid.
CASES = [
    ((2, 4, 64, 48), 24, 6),
    ((1, 3, 33, 47), 13, 7),
    ((2, 4, 40, 40), 9, 5),
    ((1, 4, 20, 18), 64, 6),
]
IDS = [f"{'x'.join(map(str, s))}_acs{a}_k{k}" for s, a, k in CASES]


def compress(k):
    """``log1p`` of the magnitude, what ``decompress_kspace_log`` undoes."""
    m = k.abs()
    return k * (torch.log1p(m) / m.clamp_min(1e-8))


def rss(maps) -> float:
    s = (np.abs(np.asarray(maps)) ** 2).sum(axis=1)
    return float(np.abs(s - 1).max())


def owner_calibrated(k, log_scaled, acs, ks, **kw):
    return owner.estimate_smaps_calibrated(
        k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks, **kw
    )


@pytest.mark.parametrize(("shape", "acs", "ks"), CASES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cpu_matches_the_owner(shape, acs, ks, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    want = owner_calibrated(k, log_scaled, acs, ks)
    made = cc.calibrated_maps(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cpu" and made.maps.shape == want.shape
    r, g = report(f"calibrated/cpu/{'x'.join(map(str, shape))}/{log_scaled}", made.maps, want)
    assert r < TOL_OWNER and g < TOL_GAUGE
    assert rss(made.maps) < 1e-5
    host = cc.estimate_smaps_calibrated(
        k.numpy(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks
    )
    assert np.array_equal(host, made.maps.numpy())


@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_the_owner(path):
    from test_csm_power_iter import _real

    k = _real(path)
    for log_scaled in (False, True):
        kk = compress(k) if log_scaled else k
        want = owner_calibrated(kk, log_scaled, 24, 6)
        got = cc.estimate_smaps_calibrated(kk, log_scaled=log_scaled)
        r, g = report(f"calibrated/real/{path[1]}/{log_scaled}", got, want)
        assert r < TOL_OWNER and g < TOL_GAUGE


def test_complex128_and_threads():
    k = phantom((2, 4, 32, 30), amp=50.0, dtype=torch.complex128)
    want = owner_calibrated(k, False, 12, 6)
    got = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=1)
    assert got.dtype == torch.complex128
    assert gauge(got, want) < TOL_GAUGE
    many = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=6)
    assert torch.equal(got, many)


def test_planted_violations_fail_the_checks():
    k = compress(phantom((2, 4, 48, 40), amp=50.0))
    got = cc.estimate_smaps_calibrated(k, log_scaled=True, acs_size=11)
    # the other band placement, (n - a) // 2, moves an odd block on an even grid by one bin
    shifted = torch.zeros_like(k)
    from spectramr.data.normalization.kspace_log import decompress_kspace_log

    lin = decompress_kspace_log(k)
    shifted[..., 18:29, 14:25] = lin[..., 18:29, 14:25]
    planted = owner.estimate_smaps(shifted, "power_iter", kernel_size=6)
    planted = planted / torch.sqrt((planted.abs() ** 2).sum(1, keepdim=True) + 1e-8)
    assert gauge(got, planted) > 30 * TOL_GAUGE
    assert gauge(got, owner_calibrated(k, False, 11, 6)) > 30 * TOL_GAUGE
    raw = owner.estimate_smaps(owner.confine_to_acs(lin, 11), "power_iter", kernel_size=6)
    assert relerr(got, raw) > TOL_OWNER and rss(raw.numpy()) > 1e-3
    assert gauge(got, owner_calibrated(k, True, 12, 6)) > 30 * TOL_GAUGE


def test_refusals_and_none():
    k = phantom((1, 2, 16, 16))
    assert cc.estimate_smaps_calibrated(k, log_scaled=False, method="none") is None
    with pytest.raises(NotImplementedError, match="autograd"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="pinn")
    with pytest.raises(ValueError, match="power_iter, espirit, rss"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="acs_hanning")
    with pytest.raises(NotImplementedError, match="out_size"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, out_size=(32, 32))
    same = cc.estimate_smaps_calibrated(k, log_scaled=False, out_size=(16, 16), eigen_threshold=0.1)
    assert same.shape == k.shape
    with pytest.raises(TypeError, match="bogus"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, bogus=1)
    for bad in ({"acs_size": 0}, {"kernel_size": 0}, {"eps": -1.0}, {"eps": float("nan")}):
        with pytest.raises(ValueError):
            cc.estimate_smaps_calibrated(k, log_scaled=False, **bad)
    with pytest.raises(ValueError, match="4D"):
        cc.estimate_smaps_calibrated(k[..., None], log_scaled=False)
    with pytest.raises(TypeError):
        cc.estimate_smaps_calibrated(k.real.contiguous(), log_scaled=False)
    with pytest.raises(ValueError, match="detach"):
        cc.estimate_smaps_calibrated(k.clone().requires_grad_(), log_scaled=False)


@needs_cuda
@pytest.mark.parametrize(("shape", "acs", "ks"), CASES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cuda_matches_host_and_the_owner(shape, acs, ks, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    host = cc.estimate_smaps_calibrated(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    made = cc.calibrated_maps(k.cuda(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cuda" and made.maps.is_cuda
    tag = f"{'x'.join(map(str, shape))}/{log_scaled}"
    r, _ = report(f"calibrated/cuda_vs_host/{tag}", made.maps, host)
    assert r < TOL_DEVICE
    _, g = report(
        f"calibrated/cuda_vs_owner_cpu/{tag}", made.maps, owner_calibrated(k, log_scaled, acs, ks)
    )
    assert g < 100 * TOL_GAUGE
    assert rss(made.maps.cpu().numpy()) < 1e-5


@needs_cuda
def test_cuda_never_synchronises_the_host():
    k = compress(phantom((4, 4, 64, 64), amp=50.0)).cuda()
    cc.estimate_smaps_calibrated(k, log_scaled=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = cc.estimate_smaps_calibrated(k, log_scaled=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda


@needs_cuda
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_cuda_real_scans(path):
    from test_csm_power_iter import _real

    k = _real(path)
    host = cc.estimate_smaps_calibrated(k, log_scaled=False)
    got = cc.estimate_smaps_calibrated(k.cuda(), log_scaled=False)
    r, _ = report(f"calibrated/cuda_vs_host/real/{path[1]}", got, host)
    assert r < TOL_DEVICE


@needs_cuda
def test_cuda_refusals_and_planted_violation():
    k = phantom((1, 4, 32, 32), amp=50.0)
    with pytest.raises(NotImplementedError, match="complex64"):
        cc.estimate_smaps_calibrated(k.to(torch.complex128).cuda(), log_scaled=False)
    host = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12)
    wrong = cc.estimate_smaps_calibrated(k.cuda(), log_scaled=False, acs_size=13)
    assert relerr(wrong, host) > 30 * TOL_DEVICE
