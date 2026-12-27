"""Calibrated coil maps against the sequence in complex128 (``_csm_truth``), synthetic and M4Raw.

Decompress, confine, estimate, unit RSS. ``PARITY`` lines carry the measured maxima.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _csm_truth import (
    calibrated_truth,
    check,
    decompress_kspace_log,
    fft2c,
    ifft2c,
    power_steps,
    relerr,
)
from spectramr_io import _native
from spectramr_io import csm_calibrated as cc
from test_csm_power_iter import (
    BACKGROUND,
    REAL,
    TOL,
    TOL_DEVICE,
    needs_cuda,
    needs_m4raw,
    phantom,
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


@pytest.mark.parametrize(("shape", "acs", "ks"), CASES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cpu_matches_float64(shape, acs, ks, log_scaled):
    k = phantom(shape, amp=50.0, background=BACKGROUND)
    k = compress(k) if log_scaled else k
    made = cc.calibrated_maps(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cpu" and made.maps.shape == k.shape
    truth = calibrated_truth(k, log_scaled, acs, ks)
    check(f"calibrated/cpu/{'x'.join(map(str, shape))}/{log_scaled}", made.maps, truth, TOL)
    assert rss(made.maps) < 1e-5
    host = cc.estimate_smaps_calibrated(
        k.numpy(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks
    )
    assert np.array_equal(host, made.maps.numpy())


@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_float64(path):
    from test_csm_power_iter import _real

    k = _real(path)
    for log_scaled in (False, True):
        kk = compress(k) if log_scaled else k
        got = cc.estimate_smaps_calibrated(kk, log_scaled=log_scaled)
        truth = calibrated_truth(kk, log_scaled, 24, 6)
        check(f"calibrated/real/{path[1]}/{log_scaled}", got, truth, 10 * TOL)


def test_complex128_and_threads():
    k = phantom((2, 4, 32, 30), amp=50.0, dtype=torch.complex128)
    got = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=1)
    assert got.dtype == torch.complex128
    check("calibrated/complex128", got, calibrated_truth(k, False, 12, 6), 1e-10)
    many = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=6)
    assert torch.equal(got, many)


def test_planted_violations_fail_the_checks():
    k = compress(phantom((2, 4, 48, 40), amp=50.0, background=BACKGROUND))
    got = cc.estimate_smaps_calibrated(k, log_scaled=True, acs_size=11)
    check("planted/none", got, calibrated_truth(k, True, 11, 6), TOL)
    lin = decompress_kspace_log(k)
    # the other band placement, (n - a) // 2, moves an odd block on an even grid by one bin
    shifted = torch.zeros_like(lin)
    shifted[..., 18:29, 14:25] = lin[..., 18:29, 14:25]
    planted = {
        "band_from_edge": power_steps(shifted, 6),
        "no_decompression": calibrated_truth(k, False, 11, 6),
        "acs_12": calibrated_truth(k, True, 12, 6),
    }
    for name, bad in planted.items():
        with pytest.raises(AssertionError):
            check(f"planted/{name}", got, bad, TOL)


def test_the_unit_rss_step_runs():
    """The estimate is of unit norm already, so only a floor as large as the maps shows the step."""
    k = phantom((1, 4, 32, 32))
    x = ifft2c(k)
    x[..., :16, :] = 0
    made = cc.estimate_smaps_calibrated(fft2c(x), log_scaled=False, acs_size=32, eps=3.0)
    energy = (made.abs() ** 2).sum(1)
    assert torch.allclose(energy[..., 24:, :], torch.tensor(0.25), atol=1e-5)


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
def test_cuda_matches_the_host_and_float64(shape, acs, ks, log_scaled):
    k = phantom(shape, amp=50.0, background=BACKGROUND)
    k = compress(k) if log_scaled else k
    host = cc.estimate_smaps_calibrated(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    made = cc.calibrated_maps(k.cuda(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cuda" and made.maps.is_cuda
    tag = f"{'x'.join(map(str, shape))}/{log_scaled}"
    assert report(f"calibrated/cuda_vs_host/{tag}", made.maps, host) < TOL_DEVICE
    check(f"calibrated/cuda/{tag}", made.maps, calibrated_truth(k, log_scaled, acs, ks), TOL)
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
@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_cuda_real_scans(path):
    from test_csm_power_iter import _real

    k = _real(path)
    host = cc.estimate_smaps_calibrated(k, log_scaled=False)
    got = cc.estimate_smaps_calibrated(k.cuda(), log_scaled=False)
    report(f"calibrated/cuda_vs_host/real/{path[1]}", got, host)
    check(f"calibrated/cuda/real/{path[1]}", got, calibrated_truth(k, False, 24, 6), 10 * TOL)


@needs_cuda
def test_cuda_refusals_and_planted_violation():
    k = phantom((1, 4, 32, 32), amp=50.0)
    with pytest.raises(NotImplementedError, match="complex64"):
        cc.estimate_smaps_calibrated(k.to(torch.complex128).cuda(), log_scaled=False)
    host = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12)
    wrong = cc.estimate_smaps_calibrated(k.cuda(), log_scaled=False, acs_size=13)
    assert relerr(wrong, host) > 30 * TOL_DEVICE


def test_the_log_decompression_constants_are_the_crates():
    """``coil_entries`` reads them from ``_native`` for its device decompression."""
    assert (_native.CSM_LOG_EPS, _native.CSM_LOG_CEILING) == (1e-8, 30.0)
