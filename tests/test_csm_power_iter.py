"""Power-iteration coil maps against their Python owner, on synthetic and real M4Raw k-space.

Owner: ``coil_sensitivity.estimate_csm_power_iter`` (dispatched by ``estimate_smaps`` and
``estimate_smaps_calibrated``). The start vector is torch's seeded CPU ``randn``, reproduced
bitwise; everything after it is allclose, not bitwise: the FFTs differ (rustfft/cuFFT against
pocketfft) and the box sums in float64 where the owner's ``conv2d`` sums float32 products. The
owner fixes no phase, so its maps carry a per-pixel phase that is ill-conditioned where the
smoothed inner product nearly cancels: a 1e-7 relative change of its own input moves them by up to
~3e-4. CPU parity is therefore judged against a float64 transcription of the owner's loop
(``_csm_truth.check``): the maps may be at most twice as far from it as the owner's own float32
maps. ``TOL_DEVICE`` remains for the device-only checks.
Every ``PARITY`` line is a measured maximum, so the tolerances can be re-derived.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
owner = pytest.importorskip("spectramr.infrastructure.physics.coil_sensitivity")
fft_ops = pytest.importorskip("spectramr.infrastructure.physics.fft_ops")

from _csm_truth import (  # noqa: F401
    FACTOR,
    FLOOR_GAUGE,
    _np,
    check,
    check_f64,
    gauge,
    power_iter_truth,
    relerr,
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

#: The CUDA maps against the host maps (cuFFT against rustfft, same arithmetic after it).
TOL_DEVICE = 1e-3

#: (shape, kernel_size, num_iter, seed): even/odd windows, odd and rectangular grids, k = 1.
CASES = [
    ((2, 4, 64, 48), 6, 10, 0),
    ((1, 3, 33, 47), 7, 10, 0),
    ((2, 4, 32, 32), 2, 3, 5),
    ((1, 4, 24, 20), 1, 4, 0),
    ((3, 8, 40, 36), 6, 1, 0),
    ((1, 4, 16, 16), 6, 0, 0),
    ((1, 12, 28, 20), 6, 3, 0),  # the device step holds up to 16 coils in registers
    ((1, 20, 24, 28), 5, 3, 0),  # and reads more than 16 twice
]
IDS = [f"{'x'.join(map(str, s))}_k{k}_it{n}_s{sd}" for s, k, n, sd in CASES]


def report(tag, got, want) -> tuple[float, float]:
    r, gg = relerr(got, want), gauge(got, want)
    print(f"PARITY {tag} rel={r:.3e} gauge={gg:.3e}")
    return r, gg


def phantom(shape, *, amp=1.0, seed=1, dtype=torch.complex64):
    """k-space of smooth complex coil images of a smooth object, plus 1% complex noise."""
    b, c, h, w = shape
    g = torch.Generator().manual_seed(seed)
    fy = torch.linspace(-0.5, 0.5, h, dtype=torch.float64)[:, None]
    fx = torch.linspace(-0.5, 0.5, w, dtype=torch.float64)[None, :]
    obj = (1.2 - 6.0 * (fy**2 + fx**2)).clamp(min=0) * (1 + 0.3 * torch.sin(9 * fx))
    coils = []
    for ch in range(c):
        a = 1.7 * ch
        sens = torch.exp(-4 * ((fy - 0.35 * np.cos(a)) ** 2 + (fx - 0.35 * np.sin(a)) ** 2))
        coils.append(sens * torch.exp(1j * (a + fx)) * obj)
    img = torch.stack(coils)[None].repeat(b, 1, 1, 1)
    img = amp * (img + 0.01 * torch.randn(img.shape, dtype=torch.complex128, generator=g))
    return fft_ops.fft2c(img.to(dtype))


def _real(path):
    import h5py

    with h5py.File(M4RAW / path[0] / path[0] / path[1], "r") as f:
        d = f["kspace"].shape[0]
        lo = (d - 2) // 2
        return torch.from_numpy(np.ascontiguousarray(f["kspace"][lo : lo + 2]))


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((2, 4, 64, 48), "complex64"), ((1, 3, 5, 7), "complex64"), ((4, 4, 256, 256), "complex64"),
     ((2, 4, 33, 21), "complex128"), ((1, 1, 2, 4), "complex64")],
)  # fmt: skip
def test_start_is_the_owners_normalised_draw(shape, dtype):
    b, c, h, w = shape
    tdt = getattr(torch, dtype)
    v = torch.randn(b, 1, h, w, c, dtype=tdt, generator=torch.Generator().manual_seed(3))[:, 0]
    want = (v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)).numpy()
    got = native.csm_power_start(3, shape, dtype)
    assert got.shape == (b, h, w, c) and got.dtype == np.dtype(dtype)
    err = np.abs(got - want).max()
    print(f"PARITY start/{dtype}/{'x'.join(map(str, shape))} max={err:.3e}")
    assert err < (1e-6 if dtype == "complex64" else 1e-14)


@pytest.mark.parametrize(("shape", "ks", "iters", "seed"), CASES, ids=IDS)
def test_cpu_matches_the_owner(shape, ks, iters, seed):
    k = phantom(shape)
    want = owner.estimate_csm_power_iter(k, shape[1], kernel_size=ks, num_iter=iters, seed=seed)
    got = csm.power_iter_maps(k, shape[1], ks, iters, seed)
    assert got.backend == "cpu" and got.maps.dtype == torch.complex64 and got.maps.shape == k.shape
    truth = power_iter_truth(k, ks, iters, seed)
    check(f"cpu/{'x'.join(map(str, shape))}_k{ks}_it{iters}", got.maps, want, truth)
    from_numpy = csm.estimate_csm_power_iter(k.numpy(), shape[1], ks, iters, seed)
    assert isinstance(from_numpy, np.ndarray)
    assert np.array_equal(from_numpy.view(np.uint64), got.maps.numpy().view(np.uint64))


@pytest.mark.parametrize("case", ["acs", "small_scale", "complex128", "5d"])
def test_cpu_matches_the_owner_on_the_callers_inputs(case):
    k = phantom((2, 4, 64, 64))
    if case == "acs":  # estimate_smaps_calibrated's input
        k = owner.confine_to_acs(k, 24)
    elif case == "small_scale":  # ||x s|| far below the 1e-8 floor: the maps shrink with the data
        k = k * 1e-4
    elif case == "complex128":
        # the owner raises here (its float32 box kernel against complex128): compare in float64
        k = k.to(torch.complex128)
        got = csm.estimate_csm_power_iter(k, 4, kernel_size=6)
        assert got.dtype == torch.complex128
        check_f64("cpu/complex128", got, power_iter_truth(k, 6))
        return
    else:
        k = phantom((1, 4, 32, 24)).unsqueeze(-1).repeat(1, 1, 1, 1, 3) * torch.arange(1, 4)
    want = owner.estimate_csm_power_iter(k, 4, kernel_size=6)
    got = csm.estimate_csm_power_iter(k, 4, kernel_size=6)
    assert got.dtype == want.dtype and got.shape == want.shape
    check(f"cpu/{case}", got, want, power_iter_truth(k, 6))


def test_bitwise_across_thread_counts():
    k = phantom((6, 4, 96, 80)).numpy()
    one = csm.estimate_csm_power_iter(k, 4, 6, threads=1)
    for t in (2, 5):
        assert np.array_equal(
            one.view(np.uint64), csm.estimate_csm_power_iter(k, 4, 6, threads=t).view(np.uint64)
        )


def test_nonfinite_positions_match_the_owner():
    k = phantom((4, 4, 32, 32))
    k[0, 1, 5, 7] = complex(float("nan"), 0.0)
    k[1, 2, 16, 16] = complex(float("inf"), 0.0)
    k[2, 0, 3, 3] = complex(0.0, float("-inf"))
    want = owner.estimate_csm_power_iter(k, 4, kernel_size=6)
    got = csm.estimate_csm_power_iter(k, 4, kernel_size=6)
    for part in ("real", "imag"):
        gw, ww = getattr(got, part).numpy(), getattr(want, part).numpy()
        assert np.array_equal(np.isnan(gw), np.isnan(ww)), part
        assert np.array_equal(np.isposinf(gw), np.isposinf(ww)), part
        assert np.array_equal(np.isneginf(gw), np.isneginf(ww)), part
    print(f"PARITY nonfinite nan_fraction={float(torch.isnan(got).float().mean()):.3f}")
    check("cpu/finite_slice", got[3:], want[3:], power_iter_truth(k[3:], 6))


@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
@pytest.mark.parametrize("acs", [False, True], ids=["full", "acs24"])
def test_real_scans_match_the_owner(path, acs):
    k = _real(path)
    if acs:
        k = owner.confine_to_acs(k, 24)
    want = owner.estimate_smaps(k, "power_iter", kernel_size=6)
    got = csm.estimate_csm_power_iter(k, k.shape[1], kernel_size=6)
    check(f"cpu/real/{path[1]}/{'acs24' if acs else 'full'}", got, want, power_iter_truth(k, 6))


def test_planted_violations_fail_the_checks():
    k = phantom((2, 4, 48, 40))
    want = owner.estimate_csm_power_iter(k, 4, kernel_size=6)
    truth = power_iter_truth(k, 6)
    check("planted/none", csm.estimate_csm_power_iter(k, 4, kernel_size=6), want, truth)
    planted = {
        "other_seed": csm.estimate_csm_power_iter(k, 4, kernel_size=6, seed=1),
        "conj": want.conj(),
        "nine_iterations": csm.estimate_csm_power_iter(k, 4, kernel_size=6, num_iter=9),
        "coils_reversed": want.flip(1),
        "kernel_5": csm.estimate_csm_power_iter(k, 4, kernel_size=5),
    }
    for name, bad in planted.items():
        with pytest.raises(AssertionError):
            check(f"planted/{name}", bad, want, truth)


def test_refusals():
    k = phantom((1, 4, 16, 16))
    for bad, exc in [
        (lambda: csm.estimate_csm_power_iter(k, 3), ValueError),
        (lambda: csm.estimate_csm_power_iter(k, 4, kernel_size=0), ValueError),
        (lambda: csm.estimate_csm_power_iter(k, 4, num_iter=-1), ValueError),
        (lambda: csm.estimate_csm_power_iter(k[0], 4), ValueError),
        (lambda: csm.estimate_csm_power_iter(k.real, 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(k.numpy().astype(np.complex64).real, 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(k.clone().requires_grad_(True), 4), ValueError),
        (lambda: csm.estimate_csm_power_iter(phantom((1, 1, 2, 3)), 1), ValueError),
        (lambda: csm.estimate_csm_power_iter(k.tolist(), 4), TypeError),
        (lambda: csm.estimate_csm_power_iter(torch.empty(1, 4, 8, 8, dtype=torch.complex64, device="meta"), 4),
         NotImplementedError),
    ]:  # fmt: skip
        with pytest.raises(exc):
            bad()


def test_the_start_is_cached_per_shape():
    k = phantom((1, 4, 20, 24))
    csm.estimate_csm_power_iter(k, 4, 6)
    hits = csm._host_start.cache_info().hits
    csm.estimate_csm_power_iter(k * 2, 4, 6)
    assert csm._host_start.cache_info().hits == hits + 1
    assert not csm._host_start(0, (1, 4, 20, 24), "complex64").flags.writeable


@needs_cuda
@pytest.mark.parametrize(("shape", "ks", "iters", "seed"), CASES, ids=IDS)
def test_cuda_matches_host_and_the_owner(shape, ks, iters, seed):
    k = phantom(shape)
    host = csm.estimate_csm_power_iter(k, shape[1], ks, iters, seed)
    got = csm.power_iter_maps(k.cuda(), shape[1], ks, iters, seed)
    assert got.backend == "cuda" and got.maps.is_cuda and got.maps.shape == k.shape
    tag = f"{'x'.join(map(str, shape))}_k{ks}_it{iters}"
    report(f"cuda_vs_host/{tag}", got.maps, host)
    want_cpu = owner.estimate_csm_power_iter(k, shape[1], kernel_size=ks, num_iter=iters, seed=seed)
    check(f"cuda/{tag}", got.maps, want_cpu, power_iter_truth(k, ks, iters, seed))
    if iters > 0:  # the owner on CUDA starts elsewhere; |s| survives the gauge, so judge by its own
        want_cuda = owner.estimate_csm_power_iter(
            k.cuda(), shape[1], kernel_size=ks, num_iter=iters, seed=seed
        )
        _, g = report(f"cuda_vs_owner_cuda/{tag}", got.maps, want_cuda)
        _, g_owner = report(f"owner_cuda_vs_owner_cpu/{tag}", want_cuda, want_cpu)
        assert g <= FACTOR * g_owner + FLOOR_GAUGE


@needs_cuda
def test_cuda_never_synchronises_the_host():
    k = phantom((4, 4, 64, 64)).cuda()
    csm.estimate_csm_power_iter(k, 4, 6)  # opens the libraries and caches the start
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = csm.estimate_csm_power_iter(k, 4, 6)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.is_cuda


@needs_cuda
def test_cuda_callers_inputs_and_nonfinite():
    k = owner.confine_to_acs(phantom((2, 4, 64, 64)), 24)
    report(
        "cuda_vs_host/acs",
        csm.estimate_csm_power_iter(k.cuda(), 4, 6),
        csm.estimate_csm_power_iter(k, 4, 6),
    )
    k5 = phantom((1, 4, 32, 24)).unsqueeze(-1).repeat(1, 1, 1, 1, 3)
    r, _ = report(
        "cuda_vs_host/5d",
        csm.estimate_csm_power_iter(k5.cuda(), 4, 6),
        csm.estimate_csm_power_iter(k5, 4, 6),
    )
    assert r < TOL_DEVICE
    kn = phantom((3, 4, 32, 32))
    kn[0, 1, 5, 7] = complex(float("nan"), 0.0)
    kn[1, 2, 16, 16] = complex(float("inf"), 0.0)
    got, host = (
        csm.estimate_csm_power_iter(kn.cuda(), 4, 6).cpu(),
        csm.estimate_csm_power_iter(kn, 4, 6),
    )
    assert torch.equal(torch.isnan(got), torch.isnan(host)) and torch.equal(
        torch.isinf(got), torch.isinf(host)
    )


@needs_cuda
def test_cuda_refusals_and_planted_violation():
    k = phantom((1, 4, 32, 32))
    with pytest.raises(NotImplementedError, match="complex64"):
        csm.estimate_csm_power_iter(k.to(torch.complex128).cuda(), 4)
    host = csm.estimate_csm_power_iter(k, 4, 6)
    assert relerr(csm.estimate_csm_power_iter(k.cuda(), 4, 6, seed=1), host) > 30 * TOL_DEVICE
    assert relerr(csm.estimate_csm_power_iter(k.cuda(), 4, 7), host) > TOL_DEVICE


@needs_cuda
def test_cuda_randn_depends_on_the_device():
    """Evidence for the pinned difference: the owner's CUDA start is not its CPU start."""
    g = torch.Generator(device="cuda").manual_seed(0)
    v = torch.randn(8, 1, 256, 256, 4, dtype=torch.complex64, device="cuda", generator=g)
    digest = hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()[:16]
    print(f"PARITY cuda_randn_digest {torch.cuda.get_device_name()} {digest}")
    cpu = torch.randn(
        8, 1, 256, 256, 4, dtype=torch.complex64, generator=torch.Generator().manual_seed(0)
    )
    assert not torch.equal(v.cpu(), cpu)


@needs_cuda
@needs_m4raw
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_cuda_real_scans(path):
    k = owner.confine_to_acs(_real(path), 24)
    got = csm.estimate_csm_power_iter(k.cuda(), k.shape[1], kernel_size=6)
    report(
        f"cuda_vs_host/real/{path[1]}",
        got,
        csm.estimate_csm_power_iter(k, k.shape[1], kernel_size=6),
    )
    want = owner.estimate_smaps(k, "power_iter", kernel_size=6)
    check(f"cuda/real/{path[1]}", got, want, power_iter_truth(k, 6))
