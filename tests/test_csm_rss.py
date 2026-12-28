"""The ``rss`` coil maps: known sensitivities, and the definition in complex128 (``rss_truth``).

``Head`` gives the true sensitivities, so the first test holds whatever formula the estimator uses.
Every ``PARITY`` line is a measured maximum.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _csm_truth import (
    Head,
    check,
    coil_images_over_rss,
    confine_to_acs,
    decompress_kspace_log,
    ifft2c,
    relerr,
    rss_truth,
)
from spectramr_io import csm_calibrated as cc
from test_csm_calibrated import compress
from test_csm_power_iter import (
    BACKGROUND,
    DEVICES,
    REAL,
    TOL_DEVICE,
    _real,
    needs_cuda,
    needs_m4raw,
    phantom,
    report,
)

#: complex64 maps against the complex128 ones, relative to the largest map value.
TOL = 2e-5

#: (shape, acs_size): even/odd grids and windows, an ACS at and above the grid, 1 to 20 coils.
CASES = [
    ((2, 4, 64, 48), 24),
    ((2, 4, 48, 64), 13),
    ((1, 3, 33, 47), 24),
    ((1, 3, 47, 33), 13),
    ((1, 4, 20, 18), 64),
    ((1, 20, 41, 40), 41),
    ((3, 1, 3, 16), 24),
]
IDS = [f"{'x'.join(map(str, s))}_acs{a}" for s, a in CASES]


def maps(k, device="cpu", *, log_scaled=False, **kw):
    made = cc.calibrated_maps(k.to(device), log_scaled=log_scaled, method="rss", **kw)
    assert made.backend == made.maps.device.type == device and made.method == "rss"
    return made.maps


@pytest.fixture(scope="module", params=[128, 127])
def head(request):
    return Head(request.param)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("acs", [16, 24, 25, 32])
def test_the_maps_are_the_known_sensitivities(head, device, acs):
    got = maps(head.kspace, device, acs_size=acs)
    print(f"PARITY rss/known/{device}/{acs} sine={head.error(got):.4f}")
    assert head.error(got) < 0.035
    assert head.whirls(got) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("shape", "acs"), CASES, ids=IDS)
@pytest.mark.parametrize("log_scaled", [False, True], ids=["linear", "log"])
def test_matches_float64(shape, acs, log_scaled, device):
    k = phantom(shape, amp=50.0, background=BACKGROUND)
    k = compress(k) if log_scaled else k
    got = maps(k, device, log_scaled=log_scaled, acs_size=acs)
    tag = f"{'x'.join(map(str, shape))}_acs{acs}/{log_scaled}"
    check(f"rss/{device}/{tag}", got, rss_truth(k, log_scaled, acs), TOL)
    if device == "cuda":
        host = maps(k, log_scaled=log_scaled, acs_size=acs)
        assert report(f"rss/cuda_vs_host/{tag}", got, host) < TOL_DEVICE


@pytest.mark.parametrize("device", DEVICES)
def test_no_line_outside_the_window_enters(device):
    k = phantom((1, 4, 40, 36), amp=50.0, background=BACKGROUND)
    far = k + 1e3 * (torch.ones_like(k) - confine_to_acs(torch.ones_like(k), 11))
    assert torch.equal(maps(far, device, acs_size=11), maps(k, device, acs_size=11))
    inside = k.clone()
    inside[..., 20 - 5, 18] += 1e3
    assert relerr(maps(inside, device, acs_size=11), maps(k, device, acs_size=11)) > 30 * TOL


@pytest.mark.parametrize("device", DEVICES)
@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_float64(path, device):
    k = _real(path)
    for log_scaled in (False, True):
        kk = compress(k) if log_scaled else k
        got = maps(kk, device, log_scaled=log_scaled)
        check(f"rss/{device}/real/{path[1]}/{log_scaled}", got, rss_truth(kk, log_scaled), 10 * TOL)


def test_complex128_and_threads():
    k = phantom((2, 4, 32, 30), amp=50.0, dtype=torch.complex128)
    got = maps(k, acs_size=12, threads=1)
    assert got.dtype == torch.complex128
    check("rss/complex128", got, rss_truth(k, False, 12), 1e-10)
    assert torch.equal(got, maps(k, acs_size=12, threads=6))
    host = cc.estimate_smaps_calibrated(k.numpy(), log_scaled=False, method="rss", acs_size=12)
    assert np.array_equal(host, got.numpy())


def stretched_centre(k):
    """The former maps: the central 28 pixels of the coil images, stretched over the whole image."""
    h, w = k.shape[-2:]
    half = min(28, min(h, w) // 2) // 2
    x = ifft2c(k.to(torch.complex128))
    x = x[..., h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half]
    x = x / (torch.linalg.vector_norm(x, dim=1, keepdim=True) + 1e-8)
    up = [
        torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        for p in (x.real, x.imag)
    ]
    return torch.complex(*up)


def test_planted_violations_fail_the_checks(head):
    assert head.error(stretched_centre(head.kspace)) > 0.4
    assert head.error(coil_images_over_rss(confine_to_acs(head.kspace, 24))) > 0.05  # no taper
    k = compress(phantom((2, 4, 48, 40), amp=50.0, background=BACKGROUND))
    got = maps(k, log_scaled=True, acs_size=11)
    check("rss/planted/none", got, rss_truth(k, True, 11), TOL)
    lin = decompress_kspace_log(k)
    planted = {
        "old": stretched_centre(lin),
        "no_taper": coil_images_over_rss(confine_to_acs(lin, 11)),
        "off_centre": rss_truth(torch.roll(lin, 1, -1), False, 11),
        "no_decompression": rss_truth(k, False, 11),
        "acs_12": rss_truth(k, True, 12),
        "conjugate": rss_truth(k, True, 11).conj(),
    }
    for name, bad in planted.items():
        with pytest.raises(AssertionError):
            check(f"rss/planted/{name}", got, bad, TOL)


@pytest.mark.parametrize("device", DEVICES)
def test_both_floors_and_the_refused_resize(device):
    """With ``eps = 3`` a map of unit norm has the norm 1/2."""
    k = phantom((1, 4, 32, 32), amp=50.0, background=BACKGROUND)
    energy = maps(k, device, eps=3.0).abs().pow(2).sum(1)
    assert torch.allclose(energy, torch.full_like(energy, 0.25), atol=1e-5)
    empty = maps(torch.zeros_like(k), device)
    assert not empty.any()
    with pytest.raises(NotImplementedError, match="out_size"):
        maps(k, device, out_size=(8, 8))
    with pytest.raises(ValueError, match="acs_size"):
        maps(k, device, acs_size=0)


@needs_cuda
def test_cuda_never_synchronises():
    k = compress(phantom((4, 4, 64, 64), amp=50.0)).cuda()
    maps(k, "cuda", log_scaled=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = cc.estimate_smaps_calibrated(k, log_scaled=True, method="rss")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda
