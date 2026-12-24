"""The other methods of ``estimate_smaps_calibrated`` against the owner, synthetic and M4Raw.

* ``rss``: the owner's maps carry a defined phase (each coil image over the crop's RSS), so they are
  compared elementwise, ``max |a - b| / max |b|`` (``TOL_RSS``; the FFTs differ, rustfft/cuFFT
  against pocketfft).
* ``espirit``: phase-canonical in both (reference coil real and non-negative), so elementwise and
  absolute like ``test_coils.py``'s ``ESPIRIT_TOL``, over the pixels whose unnormalised map has a
  coil RSS above ``SUPPORT``: the unit-RSS step divides a soft-thresholded map by its own norm, so
  outside the support it amplifies the eigen-solver's rounding by ``1 / weight``. The excluded
  fraction is printed.
* ``file``: within ``TOL_FINISH`` of the owner on the same file for an unchanged size, ``TOL_RSS``
  after a resize; ``pinn`` and unknown names raise.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
owner = pytest.importorskip("spectramr.infrastructure.physics.coil_sensitivity")

from _csm_truth import decompress_kspace_log
from spectramr_io import csm_calibrated as cc
from test_csm_calibrated import compress
from test_csm_power_iter import REAL, _np, _real, needs_cuda, needs_m4raw, phantom, relerr, report

TOL_RSS = 1e-4
#: The unit-RSS step against torch's: a few ulp (torch's vectorised complex ``abs`` depends on the
#: CPU's ISA, so the coil sum is not bitwise on every node).
TOL_FINISH = {torch.complex64: 5e-7, torch.complex128: 1e-14}
ESPIRIT_TOL = 1e-4
TOL_DEVICE = 1e-4
SUPPORT = 0.5

SHAPES = [(2, 4, 64, 48), (1, 3, 33, 47), (1, 4, 20, 18), (2, 8, 100, 90)]
IDS = ["x".join(map(str, s)) for s in SHAPES]


def owner_cal(k, method, log_scaled=False, **kw):
    return owner.estimate_smaps_calibrated(k, log_scaled=log_scaled, method=method, **kw)


def espirit_err(got, want, k, log_scaled, acs, ks):
    lin = k
    if log_scaled:
        lin = decompress_kspace_log(k)
    raw = owner.estimate_smaps(lin, "espirit", acs_size=acs, kernel_size=ks)
    keep = (raw.abs() ** 2).sum(1, keepdim=True).sqrt().expand_as(raw).numpy() > SUPPORT
    diff = np.abs(_np(got) - _np(want))
    return float(diff[keep].max()), float(1 - keep.mean())


@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_rss_matches_the_owner(shape, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    want = owner_cal(k, "rss", log_scaled)
    made = cc.calibrated_maps(k, log_scaled=log_scaled, method="rss")
    assert made.backend == "cpu" and made.method == "rss"
    r, _ = report(f"rss/cpu/{'x'.join(map(str, shape))}/{log_scaled}", made.maps, want)
    assert r < TOL_RSS


@pytest.mark.parametrize(("shape", "acs"), [((2, 4, 64, 48), 24), ((1, 4, 41, 37), 21)])
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_espirit_matches_the_owner(shape, acs, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    want = owner_cal(k, "espirit", log_scaled, acs_size=acs, kernel_size=6)
    got = cc.estimate_smaps_calibrated(
        k, log_scaled=log_scaled, method="espirit", acs_size=acs, kernel_size=6
    )
    e, out = espirit_err(got, want, k, log_scaled, acs, 6)
    print(
        f"PARITY espirit/cpu/{'x'.join(map(str, shape))}/{log_scaled} abs={e:.3e} excluded={out:.3f}"
    )
    assert e < ESPIRIT_TOL


@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_the_owner(path):
    k = _real(path)
    r, _ = report(
        f"rss/real/{path[1]}",
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="rss"),
        owner_cal(k, "rss"),
    )
    assert r < TOL_RSS
    got = cc.estimate_smaps_calibrated(k, log_scaled=False, method="espirit")
    e, out = espirit_err(got, owner_cal(k, "espirit"), k, False, 24, 6)
    print(f"PARITY espirit/real/{path[1]} abs={e:.3e} excluded={out:.3f}")
    assert e < ESPIRIT_TOL


@pytest.mark.parametrize("suffix", [".pt", ".npy", ".nii.gz", "_ri.npy"])
def test_file_matches_the_owner(tmp_path, suffix):
    maps = phantom((1, 4, 24, 20)).numpy()
    path = str(tmp_path / f"maps{suffix}")
    if suffix == ".pt":
        torch.save(torch.from_numpy(maps), path)
    elif suffix == "_ri.npy":
        np.save(path, np.stack([maps.real, maps.imag], -1).astype(np.float32))
    elif suffix == ".npy":
        np.save(path, maps)
    else:
        import nibabel as nib

        nib.save(nib.Nifti1Image(np.abs(maps).astype(np.float32), np.eye(4)), path)
    k = phantom((1, 4, 24, 20))
    for size in (None, (24, 20), (48, 36)):
        want = owner_cal(k, "file", maps_path=path, out_size=size)
        got = cc.estimate_smaps_calibrated(
            k, log_scaled=False, method="file", maps_path=path, out_size=size
        )
        assert not got.is_cuda and got.dtype == want.dtype and got.shape == want.shape
        if size == (48, 36):
            r, _ = report(f"file/{suffix}/resize", got, want)
            assert r < TOL_RSS
        else:
            r = relerr(got, want)
            print(f"PARITY file/{suffix}/{size} rel={r:.3e}")
            assert r < TOL_FINISH[got.dtype], suffix


def test_planted_violations_fail_the_checks(tmp_path):
    k = phantom((2, 4, 48, 40), amp=50.0)
    rss = cc.estimate_smaps_calibrated(k, log_scaled=False, method="rss")
    assert relerr(rss, owner_cal(k, "rss").conj()) > 30 * TOL_RSS
    assert relerr(rss, owner_cal(k, "power_iter")) > 30 * TOL_RSS
    # calibrating on log-compressed k-space (the owner's #2488) moves the ESPIRiT maps
    kc = compress(k)
    esp = cc.estimate_smaps_calibrated(kc, log_scaled=True, method="espirit", acs_size=24)
    assert espirit_err(esp, owner_cal(kc, "espirit", False), kc, True, 24, 6)[0] > 30 * ESPIRIT_TOL
    path = str(tmp_path / "m.npy")
    np.save(path, phantom((1, 4, 24, 20)).numpy())
    got = cc.estimate_smaps_calibrated(
        k, log_scaled=False, method="file", maps_path=path, out_size=(48, 36)
    )
    want = owner_cal(k, "file", maps_path=path, out_size=(48, 36))
    raw = torch.from_numpy(np.load(path))
    up = [
        torch.nn.functional.interpolate(p, size=(48, 36), mode="bilinear", align_corners=True)
        for p in (raw.real, raw.imag)
    ]
    corners = torch.complex(*up)
    corners = corners / torch.sqrt((corners.abs() ** 2).sum(1, keepdim=True) + 1e-8)
    assert relerr(got, corners) > 30 * TOL_RSS and relerr(got, want) < TOL_RSS


def test_table_and_refusals(tmp_path):
    assert list(cc.METHODS) == ["none", "power_iter", "espirit", "rss", "pinn", "file"]
    k = phantom((1, 2, 16, 16))
    with pytest.raises(NotImplementedError, match="autograd"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="pinn")
    with pytest.raises(ValueError, match="Unknown sensitivity estimation method 'bogus'"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="bogus")
    with pytest.raises(ValueError, match="maps_path"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="file")
    with pytest.raises(ValueError, match="Unsupported file format"):
        cc.estimate_smaps_calibrated(
            k, log_scaled=False, method="file", maps_path=str(tmp_path / "m.mat")
        )
    with pytest.raises(NotImplementedError, match="out_size"):
        cc.estimate_smaps_calibrated(k, log_scaled=False, method="rss", out_size=(8, 8))
    with pytest.raises(ValueError, match="4 x 4"):
        cc.estimate_smaps_calibrated(phantom((1, 2, 3, 16)), log_scaled=False, method="rss")
    with pytest.raises(Exception, match="complex64"):
        cc.estimate_smaps_calibrated(
            k.to(torch.complex128), log_scaled=False, method="espirit", acs_size=16
        )


@needs_cuda
@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cuda_rss_matches_host_and_the_owner(shape, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    host = cc.estimate_smaps_calibrated(k, log_scaled=log_scaled, method="rss")
    made = cc.calibrated_maps(k.cuda(), log_scaled=log_scaled, method="rss")
    assert made.backend == "cuda" and made.maps.is_cuda
    tag = f"{'x'.join(map(str, shape))}/{log_scaled}"
    r, _ = report(f"rss/cuda_vs_host/{tag}", made.maps, host)
    assert r < TOL_DEVICE
    r, _ = report(f"rss/cuda_vs_owner/{tag}", made.maps, owner_cal(k, "rss", log_scaled))
    assert r < TOL_RSS


@needs_cuda
def test_cuda_rss_never_synchronises():
    k = phantom((4, 4, 64, 64), amp=50.0).cuda()
    cc.estimate_smaps_calibrated(k, log_scaled=False, method="rss")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = cc.estimate_smaps_calibrated(k, log_scaled=False, method="rss")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda


@needs_cuda
@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_cuda_rss_real_scans(path):
    kr = _real(path)
    host = cc.estimate_smaps_calibrated(kr, log_scaled=False, method="rss")
    r, _ = report(
        f"rss/cuda_vs_host/real/{path[1]}",
        cc.estimate_smaps_calibrated(kr.cuda(), log_scaled=False, method="rss"),
        host,
    )
    assert r < TOL_DEVICE


@needs_cuda
@pytest.mark.parametrize(("shape", "acs"), [((2, 4, 64, 48), 24), ((1, 4, 41, 37), 21)])
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_cuda_espirit_matches_the_host(shape, acs, log_scaled):
    k = phantom(shape, amp=50.0)
    k = compress(k) if log_scaled else k
    kw = {"log_scaled": log_scaled, "method": "espirit", "acs_size": acs, "kernel_size": 6}
    host = cc.estimate_smaps_calibrated(k, **kw)
    made = cc.calibrated_maps(k.cuda(), **kw)
    assert made.backend == "cuda" and made.maps.is_cuda
    e, _ = espirit_err(made.maps.cpu(), host, k, log_scaled, acs, 6)
    print(f"PARITY espirit/cuda_vs_host/{'x'.join(map(str, shape))}/{log_scaled} abs={e:.3e}")
    assert e < ESPIRIT_TOL


@needs_cuda
def test_cuda_espirit_never_synchronises_and_reports_through_the_status_record():
    k = phantom((2, 4, 48, 48), amp=50.0).cuda()
    cc.estimate_smaps_calibrated(k, log_scaled=False, method="espirit")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = cc.estimate_smaps_calibrated(k, log_scaled=False, method="espirit")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda
    from spectramr_io import gpu

    gpu.check()
    bad = k.clone()
    bad[1, 1, 24, 24] = complex(float("inf"), 0.0)
    cc.estimate_smaps_calibrated(bad, log_scaled=False, method="espirit")
    with pytest.raises(ValueError, match="non-finite"):
        gpu.check()


@needs_cuda
def test_cuda_espirit_refuses_complex128_by_name_and_file_stays_on_the_host(tmp_path):
    k = phantom((1, 4, 32, 32), amp=50.0).cuda()
    with pytest.raises(NotImplementedError, match="complex64"):
        cc.estimate_smaps_calibrated(k.to(torch.complex128), log_scaled=False, method="espirit")
    path = str(tmp_path / "m.npy")
    np.save(path, phantom((1, 4, 32, 32)).numpy())
    made = cc.calibrated_maps(k, log_scaled=False, method="file", maps_path=path)
    assert made.backend == "cpu" and not made.maps.is_cuda
