"""The CUDA degrade stage's k-space multiplier, sampling, noise and motion ops against the host.

Each op's host `*_plan` is the one owner of its factors; the device applies the plan (cuFFT
against rustfft, CUDA ``sincosf`` against libm) and draws the host stream's counters bitwise.
Runs on a GPU node and skips elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
from _device_parity import assert_close
from test_degrade_cuda import _poison, assert_nonfinite_match, subnormal_floor

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
REG, CORE, SEED = "physics_registry", "core_library", 20261211
VOX = {"voxel_mm": [1.0, 1.2, 0.9]}
# (source, axis, options, theta, rtol on max |device - host| / max |host|, pool, inputs)
CASES = [
    (REG, "cartesian_undersamp", {}, 0.6, 2e-5, None, None),
    (REG, "cartesian_undersamp", {}, 0.0, 1e-6, None, None),
    (REG, "vd_undersamp", {}, 0.7, 2e-5, None, None),
    (REG, "vd_cartesian", {}, 0.5, 2e-5, None, None),
    (CORE, "kspace_undersample", {}, 0.4, 2e-5, None, None),
    (REG, "partial_fourier", {}, 0.8, 2e-5, None, None),
    (REG, "partial_fourier", {}, 0.0, 1e-6, None, None),
    (REG, "partial_fourier", {"axis": "kx"}, 0.8, 2e-5, None, None),
    (REG, "nyquist_ghost", {}, 0.5, 2e-5, None, None),
    (REG, "stimulated_echo", {}, 0.6, 2e-5, None, None),
    (REG, "random_motion", {}, 0.7, 2e-5, None, None),
    (REG, "translation_drift", {}, 0.5, 2e-5, None, None),
    (REG, "sudden_motion", {}, 0.5, 2e-5, None, None),
    (CORE, "motion", {}, 0.6, 2e-5, None, None),
    (REG, "mechanical_vibration", {}, 0.8, 2e-5, None, VOX),
    (REG, "mechanical_vibration", {"axis": "ro"}, 0.8, 2e-5, None, VOX),
    (REG, "receiver_gain_drift", {}, 0.7, 2e-5, None, None),
    (REG, "tse_t2_blur", {}, 0.6, 2e-5, None, None),
    (REG, "t1_shot_blur", {}, 0.6, 2e-5, None, None),
    (REG, "complex_gaussian", {}, 0.5, 1e-5, None, None),
    (CORE, "gaussian_noise", {}, 0.6, 1e-5, "call", None),
    (CORE, "gaussian_noise", {}, 0.6, 1e-5, "sample", None),
    (CORE, "rician_noise", {}, 0.6, 1e-5, "call", None),
    (CORE, "rician_noise", {}, 0.6, 1e-5, "sample", None),
    (REG, "adc_clipping", {}, 0.6, 2e-5, None, None),
    (REG, "adc_quantization", {"min_enob": 6.0}, 0.6, 2e-5, None, None),
    (REG, "spike", {}, 0.6, 2e-5, None, None),
    (REG, "spike", {}, 0.0, 1e-6, None, None),
    (REG, "emi", {}, 0.6, 2e-5, None, None),
    (REG, "iq_ghost", {}, 0.6, 2e-5, None, None),
    (REG, "coil_dropout", {}, 0.8, 2e-5, None, None),
    (REG, "coil_dropout", {"mode": "partial"}, 0.8, 2e-5, None, None),
    (REG, "antialias_rolloff", {}, 0.7, 2e-5, None, None),
    (REG, "antialias_rolloff", {"noise_sigma": 0.05}, 0.7, 2e-5, None, None),
    (REG, "resolution_snr", {}, 0.6, 2e-5, None, None),
    (REG, "pulsatile_motion", {}, 0.7, 2e-5, None, None),
    (REG, "respiratory_motion", {}, 0.7, 2e-5, None, VOX),
    (REG, "respiratory_motion", {"si_axis": "ro", "ap_axis": "pe"}, 0.7, 2e-5, None, VOX),
    (REG, "respiratory_motion", {"peak_ap_scale": 0.0}, 0.7, 2e-5, None, VOX),
    (REG, "local_intermittent_motion", {}, 0.8, 2e-5, None, VOX),
    (REG, "radial_undersamp", {}, 0.6, 2e-5, None, None),
    (REG, "emi_burst", {}, 0.6, 2e-5, None, None),
    (REG, "gradient_delay", {}, 0.6, 2e-5, None, VOX),
    (REG, "fov_foldover", {}, 0.6, 2e-5, None, None),
    (REG, "fov_foldover", {}, 0.0, 1e-7, None, None),
    (REG, "gfactor_noise", {}, 0.6, 2e-5, None, VOX),
    (REG, "gfactor_noise", {"sigma_max": 0.3}, 0.9, 2e-5, None, VOX),
    (REG, "pi_residual_aliasing", {}, 0.6, 2e-5, None, VOX),
    (REG, "pi_residual_aliasing", {"eps_max": 0.5}, 0.9, 2e-5, None, VOX),
]
SHAPES = [(2, 4, 64, 48), (3, 1, 33, 47)]
# The ops whose output never goes through a library FFT: NaN bytes and NaN against +-Inf held.
NO_FFT = {"gaussian_noise", "rician_noise"}


def _x(shape, dtype):
    rng = np.random.default_rng(sum(shape) + 1)
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    if dtype == "complex64":
        return x.astype(np.complex64)
    return x.real.astype(np.float32)  # signed: core ops keep the sign of a real input


def _host(source, axis, x, theta, opts, pool, inputs):
    out = np.empty_like(x)
    nat.degrade_into(
        source, axis, x, out, theta, SEED, options=opts or None, pool=pool, inputs=inputs
    )
    return out


def _dev(source, axis, x, theta, opts, pool, inputs):
    got = gpu.degrade(
        source, axis, torch.from_numpy(x).cuda(), theta, SEED, options=opts, pool=pool,
        inputs=inputs,
    )  # fmt: skip
    return got.cpu().numpy()


def _ids(v):
    return str(v)[:22]


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize(("source", "axis", "opts", "theta", "rtol", "pool", "inputs"), CASES, ids=_ids)
def test_device_matches_host(source, axis, opts, theta, rtol, pool, inputs, shape, dtype) -> None:
    x = _x(shape, dtype)
    try:
        ref = _host(source, axis, x, theta, opts, pool, inputs)
    except Exception as exc:
        with pytest.raises(type(exc)):
            _dev(source, axis, x, theta, opts, pool, inputs)
        return
    got = _dev(source, axis, x, theta, opts, pool, inputs)
    assert_close(got, ref, rtol, f"{axis} th={theta} {shape} {dtype}", axis not in NO_FFT)


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("source", "axis", "opts", "theta", "rtol", "pool", "inputs"), CASES, ids=_ids)
def test_non_finite_input_lands_where_the_host_puts_it(
    source, axis, opts, theta, rtol, pool, inputs, dtype
) -> None:
    x = _poison(_x((3, 2, 24, 20), dtype))
    ref = _host(source, axis, x, theta, opts, pool, inputs)
    got = _dev(source, axis, x, theta, opts, pool, inputs)
    print(f"{axis} {dtype}: host non-finite {int((~np.isfinite(ref)).sum())}")
    assert_nonfinite_match(got, ref, rtol, axis not in NO_FFT)


SUB = np.float32(2.0**-132)  # the whole input subnormal: an FTZ/DAZ kernel lands at zero


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("source", "axis", "opts", "theta", "rtol", "pool", "inputs"), CASES, ids=_ids)
def test_subnormal_input_is_not_flushed(source, axis, opts, theta, rtol, pool, inputs, dtype) -> None:
    x = _x((2, 2, 24, 20), dtype) * SUB
    ref = _host(source, axis, x, theta, opts, pool, inputs)
    got = _dev(source, axis, x, theta, opts, pool, inputs)
    fin = np.isfinite(ref)
    assert np.array_equal(fin, np.isfinite(got))
    scale = float(np.abs(ref[fin]).max(initial=0.0))
    err = float(np.abs(got[fin].astype(np.complex128) - ref[fin]).max(initial=0.0))
    print(f"{axis} {dtype}: scale {scale:.3e} err {err:.3e}")
    assert err <= max(rtol * scale, subnormal_floor(*x.shape[-2:]))


@GPU
@pytest.mark.parametrize(
    ("source", "axis", "pool"),
    [(REG, "vd_undersamp", None), (REG, "random_motion", None), (CORE, "gaussian_noise", "sample")],
)
def test_device_stage_is_deterministic_and_never_syncs(source, axis, pool) -> None:
    x = torch.from_numpy(_x((2, 4, 32, 32), "complex64")).cuda()
    gpu.degrade(source, axis, x, 0.5, SEED, pool=pool)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = gpu.degrade(source, axis, x, 0.5, SEED, pool=pool)
        b = gpu.degrade(source, axis, x, 0.5, SEED, pool=pool)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(a, b)


@GPU
def test_a_pooled_core_op_without_pool_is_refused_as_on_the_host() -> None:
    x = torch.zeros(1, 2, 8, 8, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="pools a statistic"):
        gpu.degrade(CORE, "gaussian_noise", x, 0.5, SEED)


@GPU
def test_core_ops_are_listed() -> None:
    names = set(gpu.ops())
    for pair in [(CORE, "kspace_undersample"), (CORE, "gaussian_noise"), (REG, "vd_undersamp")]:
        assert pair in names


TWIN = "twin_native"
CHAINS = [
    ["motion"], ["gibbs"], ["spike_noise"], ["rf_zipper"], ["noise"], ["undersampling"],
    ["rf_crosstalk"], ["spike_noise", "rf_zipper", "noise"],
    ["motion", "gibbs", "noise", "undersampling", "rf_crosstalk"],
]  # fmt: skip


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("theta", [0.0, 0.7])
@pytest.mark.parametrize("stages", CHAINS, ids=lambda s: "+".join(s))
def test_twin_chain_matches_host(stages, theta, dtype) -> None:
    x = _x((2, 3, 40, 36), dtype)
    ref = np.empty_like(x)
    nat.degrade_into(TWIN, stages[0], x, ref, theta, SEED, chain=stages[1:] or None)
    got = gpu.degrade(TWIN, stages[0], torch.from_numpy(x).cuda(), theta, SEED, chain=stages[1:])
    got = got.cpu().numpy()
    assert_close(got, ref, 5e-5, f"twin {stages} th={theta} {dtype}", fft_specials=True)

