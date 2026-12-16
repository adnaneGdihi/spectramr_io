"""The self-calibrated noise-covariance fit against its Python owner, a known covariance and real scans.

Owner: ``scan_coil_calibration.fit_scan_covariance`` (``estimate_csm_espirit(return_subspace=True)``
and ``estimate_covariance_from_nullspace``), ``m4raw_dataset.fit_scan_noise_covariance``,
``m4raw_noise_units.noise_power`` and ``m4raw_noise_covariance_store``. Allclose, not bitwise: the
eigensolvers are this crate's and LAPACK's, and the owner runs in float32 where this runs in float64.
Every ``PARITY`` line printed here is a measured maximum, so the tolerances can be re-derived.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
owner_cal = pytest.importorskip("spectramr.infrastructure.physics.scan_coil_calibration")
owner_store = pytest.importorskip("spectramr.data.datasets.m4raw_noise_covariance_store")
owner_ds = pytest.importorskip("spectramr.data.datasets.m4raw_dataset")

from spectramr_io import gpu, noise_fit

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
M4RAW = Path(os.environ.get("M4RAW_DIR", "/project/johnsson/agdihi/gan_mri/databases/m4raw/data"))
REAL = [
    ("multicoil_val", "2022061203_T101.h5"),
    ("multicoil_val", "2022061203_T201.h5"),
    ("multicoil_val", "2022061203_FLAIR01.h5"),
]

#: Entry error against the owner, relative to the largest entry of ``Sigma``. Measured maxima are
#: printed as ``PARITY`` lines (largest over the cases here: see the report); the planted
#: violations below are all more than 30x this.
TOL_OWNER = 2e-3
#: The CUDA path against the host path: both float64 inside, different eigensolvers and FFTs.
TOL_DEVICE = 1e-3
#: Recovery of the known covariance from ~16k-130k noisy pixels (error ~ 1/sqrt(N) plus the
#: projector's leak), relative to the largest entry.
TOL_RECOVERY = 0.06


def make_sigma(c: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(c, c, dtype=torch.complex128, generator=g) * 0.6
    return (a @ a.conj().T + 0.4 * torch.eye(c, dtype=torch.complex128)).to(torch.complex128)


def make_kspace(s, c, h, w, sigma, *, cols, amp=8.0, seed=1, dtype=torch.complex64):
    """Smooth complex coil images of a smooth object plus complex noise of covariance ``sigma``."""
    g = torch.Generator().manual_seed(seed)
    fy = torch.linspace(-0.5, 0.5, h, dtype=torch.float64)[:, None]
    fx = torch.linspace(-0.5, 0.5, w, dtype=torch.float64)[None, :]
    obj = amp * (1.2 - 6.0 * (fy**2 + fx**2)).clamp(min=0) * (1 + 0.3 * torch.sin(9 * fx))
    imgs = []
    for si in range(s):
        coils = []
        for ch in range(c):
            a = 1.7 * ch + 0.01 * si
            sens = torch.exp(-4 * ((fy - 0.35 * np.cos(a)) ** 2 + (fx - 0.35 * np.sin(a)) ** 2))
            coils.append(sens * torch.exp(1j * (a + fx)) * obj)
        imgs.append(torch.stack(coils))
    img = torch.stack(imgs).to(torch.complex128)
    chol = torch.linalg.cholesky(sigma)
    z = torch.randn(s, h, w, c, 2, dtype=torch.float64, generator=g)
    z = torch.complex(z[..., 0], z[..., 1]) * 0.5**0.5
    noise = (z @ chol.T).permute(0, 3, 1, 2)
    x = torch.fft.ifftshift(img + noise, dim=(-2, -1))
    k = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
    mask = torch.zeros(w, dtype=torch.bool)
    mask[cols] = True
    return (k * mask).to(dtype), mask


def band(w, first, last):
    return list(range(first, last + 1))


def errors(a, b):
    a, b = torch.as_tensor(a).cpu().to(torch.complex128), torch.as_tensor(b).cpu().to(torch.complex128)
    top = float(b.abs().max())
    d = float((a - b).abs().max())
    return d, d / top


def report(name, a, b):
    d, r = errors(a, b)
    print(f"PARITY {name} max_abs={d:.3e} max_rel={r:.3e}")
    return r


CASES = {
    "band_c4": {"s": 2, "c": 4, "hw": (128, 128), "cols": band(128, 16, 111), "policy": "band"},
    "full_c4": {"s": 2, "c": 4, "hw": (96, 96), "cols": band(96, 0, 95), "policy": "band"},
    "band_c3_s1": {"s": 1, "c": 3, "hw": (96, 96), "cols": band(96, 10, 85), "policy": "band"},
    "band_c6_s3": {"s": 3, "c": 6, "hw": (64, 64), "cols": band(64, 8, 55), "policy": "band"},
    "acs_c4": {"s": 2, "c": 4, "hw": (128, 128), "cols": [*band(128, 52, 75), 2, 7, 100, 120], "policy": "acs"},
}


@pytest.mark.parametrize("name", CASES)
def test_cpu_matches_the_owner(name):
    cs = CASES[name]
    h, w = cs["hw"]
    sigma = make_sigma(cs["c"])
    k, sup = make_kspace(cs["s"], cs["c"], h, w, sigma, cols=cs["cols"])
    want = owner_cal.fit_scan_covariance(k, sup, support_policy=cs["policy"])
    fit = noise_fit.fit_covariance(k, sup, support_policy=cs["policy"])
    assert fit.backend == "cpu" and fit.covariance.dtype == torch.complex64
    rel = report(f"cpu_vs_owner/{name}", fit.covariance, want)
    assert rel < TOL_OWNER
    # the fit is Hermitian and divided by the fitted fraction, as the owner's
    assert torch.allclose(fit.covariance, fit.covariance.conj().T)
    assert fit.fit_fraction == pytest.approx(len(cs["cols"]) / w if cs["policy"] == "band" else 24 / w)


def test_complex128_matches_the_owner():
    sigma = make_sigma(4)
    k, sup = make_kspace(2, 4, 96, 96, sigma, cols=band(96, 12, 83), dtype=torch.complex128)
    want = owner_cal.fit_scan_covariance(k, sup)
    got = noise_fit.fit_scan_covariance(k, sup)
    assert got.dtype == torch.complex128
    assert report("cpu128_vs_owner", got, want) < TOL_OWNER


def test_recovers_the_known_covariance():
    sigma = make_sigma(4, seed=3)
    k, sup = make_kspace(2, 4, 128, 128, sigma, cols=band(128, 16, 111), seed=5)
    got = noise_fit.fit_scan_covariance(k, sup)
    d, rel = errors(got, sigma)
    print(f"PARITY recovery max_abs={d:.3e} max_rel={rel:.3e} pixels={2 * 128 * 128}")
    assert rel < TOL_RECOVERY


def test_planted_violations_fail_the_checks():
    """A wrong policy, a dropped normalisation and a transposed result each leave the tolerance."""
    sigma = make_sigma(4)
    k, sup = make_kspace(2, 4, 128, 128, sigma, cols=[*band(128, 52, 75), 2, 7, 100, 120])
    right = noise_fit.fit_scan_covariance(k, sup, support_policy="acs")
    owner = owner_cal.fit_scan_covariance(k, sup, support_policy="acs")
    assert errors(right, owner)[1] < TOL_OWNER
    # a dropped division by the fit fraction (24/128)
    assert errors(right * (24 / 128), owner)[1] > 30 * TOL_OWNER
    # the sampled fraction (28/128) in place of the ACS run's
    assert errors(right * (24 / 28), owner)[1] > 30 * TOL_OWNER
    # a transposed covariance (Sigma^T = conj(Sigma) for Hermitian)
    assert errors(right.T, owner)[1] > 30 * TOL_OWNER
    # the band policy refuses the same support instead of fitting it
    with pytest.raises(noise_fit.NonBandSupportError, match="gaps"):
        noise_fit.fit_scan_covariance(k, sup, support_policy="band")
    with pytest.raises(ValueError, match="valid"):
        noise_fit.fit_scan_covariance(k, sup, support_policy="bnad")


def test_refusals():
    sigma = make_sigma(4)
    k, sup = make_kspace(1, 4, 64, 64, sigma, cols=band(64, 8, 55))
    with pytest.raises(ValueError, match="phase-encode columns"):
        noise_fit.fit_scan_covariance(k, sup[:60])
    with pytest.raises(TypeError, match="complex"):
        noise_fit.fit_scan_covariance(k.real, sup)
    with pytest.raises(ValueError, match=r"\(C, H, W\)"):
        noise_fit.fit_scan_covariance(k[0, 0], sup)
    with pytest.raises(noise_fit.NonBandSupportError, match="no phase-encode column"):
        noise_fit.fit_scan_covariance(k, torch.zeros(64, dtype=torch.bool))
    # coils that see one image: the null spaces cannot fix Sigma
    same = k[:, :1].expand(-1, 4, -1, -1).contiguous()
    with pytest.raises(noise_fit.UnidentifiableCovarianceError):
        noise_fit.fit_scan_covariance(same, sup)
    bad = k.clone()
    bad[0, 0, 5, 5] = complex("nan")
    with pytest.raises(ValueError):
        noise_fit.fit_scan_covariance(bad, sup)


def test_group_fit_and_noise_power_match_the_owner():
    sigma = make_sigma(4)
    k, _ = make_kspace(10, 4, 64, 64, sigma, cols=band(64, 8, 55))
    want, n = owner_ds.fit_scan_noise_covariance(k)
    got, m = noise_fit.fit_scan_noise_covariance(k)
    assert n == m == 2
    assert report("group_fit", got, want) < TOL_OWNER
    from spectramr.data.m4raw_noise_units import noise_power as owner_power

    ours = noise_fit.noise_power(k, fit_slices=8)
    theirs = owner_power(k, fit_slices=8)
    print(f"PARITY noise_power ours={ours:.6g} owner={theirs:.6g} rel={abs(ours - theirs) / theirs:.3e}")
    assert ours == pytest.approx(theirs, rel=TOL_OWNER)


def _real(path):
    import h5py

    with h5py.File(M4RAW / path[0] / path[0] / path[1], "r") as f:
        d = f["kspace"].shape[0]
        lo = (d - 2) // 2
        return torch.from_numpy(np.ascontiguousarray(f["kspace"][lo : lo + 2]))


@pytest.mark.skipif(not M4RAW.is_dir(), reason="M4Raw is not mounted here")
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_real_scans_match_the_owner(path):
    k = _real(path)
    sup = noise_fit.pe_support(k)
    want = owner_cal.fit_scan_covariance(k, sup)
    got = noise_fit.fit_scan_covariance(k, sup)
    print(f"REAL {path[1]} sampled_fraction={float(sup.float().mean()):.3f} trace={float(got.diagonal().real.sum()):.5g}")
    assert report(f"cpu_vs_owner/real/{path[1]}", got, want) < TOL_OWNER


@needs_cuda
@pytest.mark.parametrize("name", ["band_c4", "full_c4", "acs_c4", "band_c3_s1", "band_c6_s3"])
def test_cuda_matches_cpu_and_the_owner(name):
    cs = CASES[name]
    h, w = cs["hw"]
    k, sup = make_kspace(cs["s"], cs["c"], h, w, make_sigma(cs["c"]), cols=cs["cols"])
    cpu = noise_fit.fit_covariance(k, sup, support_policy=cs["policy"])
    dev = noise_fit.fit_covariance(k.cuda(), sup.cuda(), support_policy=cs["policy"])
    assert dev.backend == "cuda" and dev.covariance.is_cuda and dev.covariance.dtype == torch.complex64
    assert dev.fit_fraction == cpu.fit_fraction and dev.restricted == cpu.restricted
    rel = report(f"cuda_vs_cpu/{name}", dev.covariance, cpu.covariance)
    assert rel < TOL_DEVICE
    want = owner_cal.fit_scan_covariance(k, sup, support_policy=cs["policy"])
    assert report(f"cuda_vs_owner/{name}", dev.covariance, want) < TOL_OWNER


@needs_cuda
def test_cuda_refusals_and_planted_violation():
    k, sup = make_kspace(2, 4, 64, 64, make_sigma(4), cols=band(64, 8, 55))
    with pytest.raises(NotImplementedError, match="complex64"):
        noise_fit.fit_scan_covariance(k.to(torch.complex128).cuda(), sup)
    gap = sup.clone()
    gap[30] = False
    with pytest.raises(noise_fit.NonBandSupportError):
        noise_fit.fit_scan_covariance(k.cuda(), gap)
    # a transposed device result leaves the tolerance, as on the host
    dev = noise_fit.fit_scan_covariance(k.cuda(), sup)
    want = owner_cal.fit_scan_covariance(k, sup)
    assert errors(dev.T, want)[1] > 30 * TOL_OWNER


@needs_cuda
@pytest.mark.skipif(not M4RAW.is_dir(), reason="M4Raw is not mounted here")
@pytest.mark.parametrize("path", REAL, ids=[r[1] for r in REAL])
def test_cuda_real_scans(path):
    k = _real(path)
    sup = noise_fit.pe_support(k)
    cpu = noise_fit.fit_scan_covariance(k, sup)
    dev = noise_fit.fit_scan_covariance(k.cuda(), sup.cuda())
    assert report(f"cuda_vs_cpu/real/{path[1]}", dev, cpu) < TOL_DEVICE


def test_store_bytes_and_round_trip_match_the_owner(tmp_path):
    sigma = make_sigma(4)
    groups = {}
    for i, key in enumerate(["2022061001_T1", "2022061001_T2"]):
        k, sup = make_kspace(2, 4, 64, 64, sigma, cols=band(64, 8, 55), seed=10 + i)
        groups[key] = (f"{key}01.h5", noise_fit.fit_scan_covariance(k, sup))
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    noise_fit.write_covariances(ours, groups, "band")
    owner_store.write_covariances(theirs, groups, "band")
    assert (ours / "noise_covariance.json").read_bytes() == (theirs / "noise_covariance.json").read_bytes()
    # the owner reads ours, we read the owner's, both bitwise
    back = owner_store.read_covariances(ours, "band")
    mine = noise_fit.read_covariances(theirs, "band")
    for key, (name, cov) in groups.items():
        assert back[key][0] == mine[key][0] == name
        assert torch.equal(back[key][1], cov.to(torch.complex64))
        assert np.array_equal(mine[key][1], cov.numpy())
    # a later write merges, a repeated group is replaced, the lock sidecar is the owner's
    noise_fit.write_covariances(ours, {"2022061001_T2": ("x.h5", groups["2022061001_T1"][1])}, "band")
    assert set(owner_store.read_covariances(ours, "band")) == set(groups)
    assert owner_store.read_covariances(ours, "band")["2022061001_T2"][0] == "x.h5"
    assert (ours / "noise_covariance.json.lock").exists()
    assert not [p for p in ours.iterdir() if p.name.startswith(".")]


def test_store_refuses_other_settings(tmp_path):
    cov = torch.eye(4, dtype=torch.complex64)
    noise_fit.write_covariances(tmp_path, {"a": ("a01.h5", cov)}, "band")
    for policy, slices in (("acs", 2), ("band", 8)):
        with pytest.raises(ValueError, match="other settings"):
            noise_fit.read_covariances(tmp_path, policy, slices)
        with pytest.raises(ValueError, match="other settings"):
            noise_fit.write_covariances(tmp_path, {"b": ("b01.h5", cov)}, policy, slices)
    with pytest.raises(ValueError, match="valid"):
        noise_fit.write_covariances(tmp_path, {"b": ("b01.h5", cov)}, "bnad")
    header = json.loads((tmp_path / "noise_covariance.json").read_text())
    assert header["calibration"] == {"acs_size": 24, "eigen_threshold": 0.95, "kernel_size": 6}
