"""Power-iteration coil maps: known sensitivities, the exact eigenvector, and the steps in float64.

``Head`` (``_csm_truth``) gives the true sensitivities, so the first tests hold whatever formula the
estimator uses. The rest compare with the method's definition in complex128, on synthetic and real
M4Raw k-space. Every ``PARITY`` line is a measured maximum.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _csm_truth import (  # noqa: F401
    Head,
    _np,
    check,
    coil_images_over_rss,
    confine_to_acs,
    fft2c,
    largest_eigenvector,
    power_steps,
    relerr,
    sine,
)
from _data_roots import DB
from spectramr_io import csm, gpu

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
M4RAW = Path(os.environ.get("M4RAW_DIR", f"{DB}/m4raw/data"))
needs_m4raw = pytest.mark.skipif(not M4RAW.is_dir(), reason="M4Raw is not mounted here")
REAL = [
    ("multicoil_val", "2022061203_T101.h5"),
    ("multicoil_val", "2022061203_T201.h5"),
    ("multicoil_val", "2022061203_FLAIR01.h5"),
]
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]

#: complex64 maps against the complex128 steps, relative to the largest map value.
TOL = 1e-4
#: The CUDA maps against the host maps (cuFFT against rustfft, same arithmetic after it).
TOL_DEVICE = 1e-4

#: (shape, kernel_size, num_iter): even/odd windows, odd and rectangular grids, k = 1, and one
#: coil count per device kernel.
CASES = [
    ((2, 4, 64, 48), 6, 10),
    ((1, 3, 33, 47), 7, 10),
    ((2, 4, 32, 32), 2, 3),
    ((1, 4, 24, 20), 1, 4),
    ((3, 8, 40, 36), 6, 1),
    ((1, 12, 28, 20), 12, 3),
    ((1, 20, 24, 28), 5, 3),
    ((1, 40, 16, 18), 5, 2),
    ((1, 70, 12, 14), 4, 2),
]
IDS = [f"{'x'.join(map(str, s))}_k{k}_it{n}" for s, k, n in CASES]


def report(tag, got, want) -> float:
    r = relerr(got, want)
    print(f"PARITY {tag} rel={r:.3e}")
    return r


#: Object level outside the ellipse for the parity cases: with an empty background the noisiest
#: pixels decide the check.
BACKGROUND = 0.4


def phantom(shape, *, amp=1.0, seed=1, dtype=torch.complex64, background=0.0):
    """k-space of smooth complex coil images of a smooth object, plus 1% complex noise."""
    b, c, h, w = shape
    g = torch.Generator().manual_seed(seed)
    fy = torch.linspace(-0.5, 0.5, h, dtype=torch.float64)[:, None]
    fx = torch.linspace(-0.5, 0.5, w, dtype=torch.float64)[None, :]
    obj = ((1.2 - 6.0 * (fy**2 + fx**2)).clamp(min=0) + background) * (1 + 0.3 * torch.sin(9 * fx))
    coils = []
    for ch in range(c):
        a = 1.7 * ch
        sens = torch.exp(-4 * ((fy - 0.35 * np.cos(a)) ** 2 + (fx - 0.35 * np.sin(a)) ** 2))
        coils.append(sens * torch.exp(1j * (a + fx)) * obj)
    img = torch.stack(coils)[None].repeat(b, 1, 1, 1)
    img = amp * (img + 0.01 * torch.randn(img.shape, dtype=torch.complex128, generator=g))
    return fft2c(img.to(dtype))


def _real(path):
    import h5py

    with h5py.File(M4RAW / path[0] / path[0] / path[1], "r") as f:
        d = f["kspace"].shape[0]
        lo = (d - 2) // 2
        return torch.from_numpy(np.ascontiguousarray(f["kspace"][lo : lo + 2]))


@pytest.fixture(scope="module")
def head():
    return Head()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("acs", "ks", "bound"), [(None, 7, 0.065), (None, 12, 0.035), (24, 7, 0.03), (24, 12, 0.032)]
)
def test_the_maps_are_the_known_sensitivities(head, device, acs, ks, bound):
    k = head.kspace if acs is None else confine_to_acs(head.kspace, acs)
    maps = csm.estimate_csm_power_iter(k.to(device), 8, ks)
    err, plain = head.error(maps), head.error(coil_images_over_rss(k))
    print(f"PARITY known/{device}/{acs}/{ks} error={err:.4f} coil_images={plain:.4f}")
    assert err < bound < 0.45 * plain
    assert head.whirls(maps) == 0


def test_whirls_are_counted(head):
    """The maps that this estimator once gave: the coil images with a phase from a random start."""
    x = coil_images_over_rss(head.kspace)
    g = torch.Generator().manual_seed(0)
    start = torch.randn(x.shape, dtype=x.dtype, generator=g)
    inner = (x.conj() * start).sum(1, keepdim=True)
    box = torch.ones(1, 1, 7, 7) / 49
    re, im = (torch.nn.functional.conv2d(p, box, padding=3) for p in (inner.real, inner.imag))
    assert head.whirls(x * torch.polar(torch.ones_like(re), torch.atan2(im, re))) > 5
    assert head.whirls(head.maps) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ks", [5, 12])
def test_many_steps_reach_the_largest_eigenvector(head, device, ks):
    k = head.kspace.to(device)
    exact = largest_eigenvector(k, ks)
    off = [
        sine(csm.estimate_csm_power_iter(k, 8, ks, n), exact)[0][head.inside] for n in (1, 10, 200)
    ]
    print("PARITY eigenvector " + " ".join(f"{o.max():.2e}" for o in off))
    assert off[2].max() < 2e-3
    assert off[2].mean() < 0.1 * off[1].mean() < 0.05 * off[0].mean()  # num_iter counts
    other = csm.estimate_csm_power_iter(k, 8, ks - 1, 200)
    assert sine(other, exact)[0][head.inside].mean() > 0.005  # and so does kernel_size


@pytest.mark.parametrize("device", DEVICES)
def test_there_is_no_seed_and_two_runs_agree(head, device):
    k = head.kspace.to(device)
    a, b = csm.estimate_csm_power_iter(k, 8), csm.estimate_csm_power_iter(k, 8)
    assert torch.equal(a, b)
    with pytest.raises(TypeError):
        csm.estimate_csm_power_iter(k, 8, seed=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("shape", "ks", "iters"), CASES, ids=IDS)
def test_the_steps_match_float64(shape, ks, iters, device):
    k = phantom(shape, background=BACKGROUND)
    got = csm.power_iter_maps(k.to(device), shape[1], ks, iters)
    assert got.backend == device == got.maps.device.type
    assert got.maps.dtype == torch.complex64 and got.maps.shape == k.shape
    check(f"{device}/{shape}_k{ks}_it{iters}", got.maps, power_steps(k, ks, iters), TOL)
    if device == "cuda":
        host = csm.estimate_csm_power_iter(k, shape[1], ks, iters)
        assert report(f"cuda_vs_host/{shape}", got.maps, host) < TOL_DEVICE
    else:
        from_numpy = csm.estimate_csm_power_iter(k.numpy(), shape[1], ks, iters)
        assert isinstance(from_numpy, np.ndarray) and np.array_equal(from_numpy, got.maps.numpy())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["acs", "tiny", "5d"])
def test_the_callers_inputs(case, device):
    k = phantom((2, 4, 64, 64), background=BACKGROUND)
    if case == "acs":  # estimate_smaps_calibrated's input
        k = confine_to_acs(k, 24)
    elif case == "tiny":  # |x|^4 is far below the smallest float32
        k = k * 1e-13
    else:
        k = phantom((1, 4, 32, 24), background=BACKGROUND).unsqueeze(-1)
        k = k.repeat(1, 1, 1, 1, 3) * torch.arange(1, 4)
    got = csm.estimate_csm_power_iter(k.to(device), 4, 6)
    assert got.shape == k.shape
    check(f"{device}/{case}", got, power_steps(k, 6), TOL)


def test_complex128():
    k = phantom((2, 4, 64, 64), background=BACKGROUND, dtype=torch.complex128)
    got = csm.estimate_csm_power_iter(k, 4, 6)
    assert got.dtype == torch.complex128
    check("cpu/complex128", got, power_steps(k, 6), 1e-10)


def test_planted_violations_fail_the_check():
    k = phantom((2, 4, 48, 40), background=BACKGROUND)
    truth = power_steps(k, 6)
    want = csm.estimate_csm_power_iter(k, 4, 6)
    check("planted/none", want, truth, TOL)
    planted = {
        "conj": want.conj(),
        "coils_reversed": want.flip(1),
        "kernel_5": csm.estimate_csm_power_iter(k, 4, 5),
        "coil_images": coil_images_over_rss(k),
    }
    for name, bad in planted.items():
        with pytest.raises(AssertionError):
            check(f"planted/{name}", bad, truth, TOL)


def test_bitwise_across_thread_counts():
    k = phantom((3, 4, 96, 80)).numpy()
    one = csm.estimate_csm_power_iter(k, 4, 6, threads=1)
    for t in (2, 5):
        assert np.array_equal(one, csm.estimate_csm_power_iter(k, 4, 6, threads=t))


@pytest.mark.parametrize("device", DEVICES)
def test_no_signal_is_zero_and_a_bad_slice_stays_alone(device):
    k = phantom((4, 4, 32, 32))
    k[0] = 0
    k[1, 1, 5, 7] = complex(float("nan"), 0.0)
    k[2, 2, 16, 16] = complex(float("inf"), 0.0)
    got = csm.estimate_csm_power_iter(k.to(device), 4, 6).cpu()
    assert (got[0] == 0).all() and torch.isnan(got[1:3].real).all()
    check(f"{device}/finite_slice", got[3:], power_steps(k[3:], 6), TOL)


@pytest.mark.parametrize("device", DEVICES)
def test_a_part_that_the_reference_does_not_see(device):
    """Two coils that see one half each: the reference is the stronger one alone."""
    x = torch.zeros(1, 2, 32, 24, dtype=torch.complex64)
    x[0, 0, :16], x[0, 1, 16:] = 1.0, 0.3j
    got = csm.estimate_csm_power_iter(fft2c(x).to(device), 2, 3).abs().cpu()[0]
    assert (got[0, :14] > 0.999).all() and (got[1, 19:] > 0.999).all()


@needs_m4raw
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
@pytest.mark.parametrize("acs", [False, True], ids=["full", "acs24"])
def test_real_scans(path, acs, device):
    k = _real(path)
    if acs:
        k = confine_to_acs(k, 24)
    got = csm.estimate_csm_power_iter(k.to(device), k.shape[1], 6)
    check(f"{device}/real/{path[1]}/{acs}", got, power_steps(k, 6), 10 * TOL)


def test_refusals():
    k = phantom((1, 4, 16, 16))
    meta = torch.empty(1, 4, 8, 8, dtype=torch.complex64, device="meta")
    for bad, exc in [
        (lambda: csm.estimate_csm_power_iter(k, 3), ValueError),
        (lambda: csm.estimate_csm_power_iter(k, 4, kernel_size=0), ValueError),
        (lambda: csm.estimate_csm_power_iter(k, 4, num_iter=0), ValueError),
        (lambda: csm.estimate_csm_power_iter(k[0], 4), ValueError),
        (lambda: csm.estimate_csm_power_iter(k.real, 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(k.numpy().real, 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(k.clone().requires_grad_(True), 4), ValueError),
        (lambda: csm.estimate_csm_power_iter(k.tolist(), 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(meta, 4), NotImplementedError),
    ]:
        with pytest.raises(exc):
            bad()


@needs_cuda
def test_cuda_never_synchronises_the_host():
    k = phantom((4, 4, 64, 64)).cuda()
    csm.estimate_csm_power_iter(k, 4, 6)  # opens the libraries
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = csm.estimate_csm_power_iter(k, 4, 6)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda


@needs_cuda
def test_cuda_bands_of_one_slice_match_the_host():
    """Twenty coils over 320 x 320 do not fit the planes' budget, so a slice takes two bands."""
    k = phantom((2, 20, 320, 320), background=BACKGROUND)
    host = csm.estimate_csm_power_iter(k, 20, 12, 3)
    assert report("cuda_vs_host/bands", csm.estimate_csm_power_iter(k.cuda(), 20, 12, 3), host) < (
        TOL_DEVICE
    )


@needs_cuda
def test_cuda_refusals():
    k = phantom((1, 4, 32, 32))
    with pytest.raises(NotImplementedError, match="complex64"):
        csm.estimate_csm_power_iter(k.to(torch.complex128).cuda(), 4)
    many = torch.zeros(1, 129, 4, 4, dtype=torch.complex64)
    assert csm.estimate_csm_power_iter(many, 129, 3).shape == many.shape
    with pytest.raises(Exception, match="at most 128 coils"):
        csm.estimate_csm_power_iter(many.cuda(), 129, 3)
