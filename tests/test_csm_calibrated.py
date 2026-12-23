"""Calibrated coil maps against the owner's sequence (``_csm_truth``), synthetic and M4Raw.

The tolerances and the gauge are those of ``test_csm_power_iter.py`` (the power iteration dominates
the error; the confinement, decompression and unit-RSS steps add at most a few ulp). ``PARITY``
lines carry the measured maxima.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _csm_truth import (
    bound_fractions,
    calibrated_truth,
    check,
    check_f64,
    confine_to_acs,
    decompress_kspace_log,
    owner_calibrated,
    owner_power_iter,
)
from spectramr_io import _native
from spectramr_io import csm_calibrated as cc
from test_csm_power_iter import (
    BACKGROUND,
    REAL,
    TOL_DEVICE,
    needs_cuda,
    needs_m4raw,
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


@pytest.mark.parametrize(("shape", "acs", "ks"), CASES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cpu_matches_the_owner(shape, acs, ks, log_scaled):
    k = phantom(shape, amp=50.0, background=BACKGROUND)
    k = compress(k) if log_scaled else k
    want = owner_calibrated(k, log_scaled, acs, ks)
    made = cc.calibrated_maps(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cpu" and made.maps.shape == want.shape
    truth = calibrated_truth(k, log_scaled, acs, ks)
    check(f"calibrated/cpu/{'x'.join(map(str, shape))}/{log_scaled}", made.maps, want, truth)
    assert rss(made.maps) < 1e-5
    host = cc.estimate_smaps_calibrated(
        k.numpy(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks
    )
    assert np.array_equal(host, made.maps.numpy())


@pytest.mark.parametrize(("shape", "acs", "ks"), CASES[:2], ids=IDS[:2])
def test_input_rounding_does_not_decide_the_check(shape, acs, ks):
    k0 = phantom(shape, amp=50.0, background=BACKGROUND)
    worst = [0.0, 0.0]
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        k = k0 * (1 + 6e-8 * torch.randn(k0.shape, generator=g))
        got = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=acs, kernel_size=ks)
        fractions = bound_fractions(
            got, owner_calibrated(k, False, acs, ks), calibrated_truth(k, False, acs, ks)
        )
        worst = [max(w, f) for w, f in zip(worst, fractions, strict=True)]
    print(f"PARITY margin/{'x'.join(map(str, shape))} rel={worst[0]:.2f} gauge={worst[1]:.2f}")
    assert max(worst) < 0.5


@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_the_owner(path):
    from test_csm_power_iter import _real

    k = _real(path)
    for log_scaled in (False, True):
        kk = compress(k) if log_scaled else k
        want = owner_calibrated(kk, log_scaled, 24, 6)
        got = cc.estimate_smaps_calibrated(kk, log_scaled=log_scaled)
        truth = calibrated_truth(kk, log_scaled, 24, 6)
        check(f"calibrated/real/{path[1]}/{log_scaled}", got, want, truth)


def test_complex128_and_threads():
    k = phantom((2, 4, 32, 30), amp=50.0, dtype=torch.complex128)
    got = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=1)
    assert got.dtype == torch.complex128
    check_f64("calibrated/complex128", got, calibrated_truth(k, False, 12, 6))
    many = cc.estimate_smaps_calibrated(k, log_scaled=False, acs_size=12, threads=6)
    assert torch.equal(got, many)


def test_planted_violations_fail_the_checks():
    k = compress(phantom((2, 4, 48, 40), amp=50.0, background=BACKGROUND))
    want = owner_calibrated(k, True, 11, 6)
    truth = calibrated_truth(k, True, 11, 6)
    check(
        "planted/none", cc.estimate_smaps_calibrated(k, log_scaled=True, acs_size=11), want, truth
    )
    lin = decompress_kspace_log(k)
    # the other band placement, (n - a) // 2, moves an odd block on an even grid by one bin
    shifted = torch.zeros_like(lin)
    shifted[..., 18:29, 14:25] = lin[..., 18:29, 14:25]
    band = owner_power_iter(shifted, 6)
    planted = {
        "band_from_edge": band / torch.sqrt((band.abs() ** 2).sum(1, keepdim=True) + 1e-8),
        "no_decompression": owner_calibrated(k, False, 11, 6),
        "acs_12": owner_calibrated(k, True, 12, 6),
    }
    for name, bad in planted.items():
        with pytest.raises(AssertionError):
            check(f"planted/{name}", bad, want, truth)
    # without the unit-RSS step: visible only where ||x s|| is near the power iteration's 1e-8 floor
    small = phantom((1, 4, 32, 32), amp=3e-4)
    raw = owner_power_iter(confine_to_acs(small, 11), 6)
    with pytest.raises(AssertionError):
        check(
            "planted/no_unit_rss",
            raw,
            owner_calibrated(small, False, 11, 6),
            calibrated_truth(small, False, 11, 6),
        )
    assert rss(raw.numpy()) > 1e-2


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
    k = phantom(shape, amp=50.0, background=BACKGROUND)
    k = compress(k) if log_scaled else k
    host = cc.estimate_smaps_calibrated(k, log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    made = cc.calibrated_maps(k.cuda(), log_scaled=log_scaled, acs_size=acs, kernel_size=ks)
    assert made.backend == "cuda" and made.maps.is_cuda
    tag = f"{'x'.join(map(str, shape))}/{log_scaled}"
    report(f"calibrated/cuda_vs_host/{tag}", made.maps, host)
    want, truth = owner_calibrated(k, log_scaled, acs, ks), calibrated_truth(k, log_scaled, acs, ks)
    check(f"calibrated/cuda/{tag}", made.maps, want, truth)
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
    check(
        f"calibrated/cuda/real/{path[1]}",
        got,
        owner_calibrated(k, False, 24, 6),
        calibrated_truth(k, False, 24, 6),
    )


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
