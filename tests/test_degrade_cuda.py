"""The CUDA degrade stage (`--features cuda` wheel): refusals, device draws and per-op parity.

The refusal tests need no GPU. The parity, determinism and sync tests run on a GPU node (P100,
V100, Ada) and skip elsewhere. Each parity case states its tolerance: the device stage matches
`degrade_into` to the FFT's rounding (cuFFT against rustfft) plus libm against CUDA's `sincosf`;
the device draws are bitwise the host stream's.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from _device_parity import assert_bitwise, assert_close, seed_specials
from spectramr_io import gpu

torch = pytest.importorskip("torch")
CUDA_BUILD = pytest.mark.skipif(not gpu.available(), reason="built without --features cuda")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
REG, SEED = "physics_registry", 20261210
# (axis, options, theta, relative tolerance on max |device - host| / max |host|)
CASES = [
    ("rigid_motion", {}, 0.6, 2e-5),
    ("rigid_motion", {"max_rotation": 0.0}, 0.6, 2e-5),
    ("correlated_coil_noise", {}, 0.7, 2e-5),
    ("gibbs", {}, 0.6, 2e-5),
    ("recon_apodization", {"window": "fermi"}, 0.8, 2e-5),
    ("zero_fill_interp", {}, 0.5, 2e-5),
    ("t2star_blur", {"echo": "gradient"}, 0.5, 2e-5),
    ("slice_pve", {}, 0.9, 2e-5),
    ("offres_blur_noncartesian", {}, 0.6, 2e-5),
    ("cs_recon_artifacts", {}, 0.6, 1e-4),
    ("cs_recon_artifacts", {"wavelet_levels": 3, "iterations": 5}, 0.9, 1e-4),
]
SHAPES = [(2, 4, 64, 48), (1, 3, 33, 47)]


def _x(shape, dtype):
    rng = np.random.default_rng(sum(shape))
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = x.astype(np.complex64) if dtype == "complex64" else np.abs(x).astype(np.float32)
    return seed_specials(x)


def _host(axis, x, theta, opts):
    out = np.empty_like(x)
    nat.degrade_into(REG, axis, x, out, theta, SEED, options=opts or None)
    return out


def test_without_the_build_feature_the_stage_raises() -> None:
    if gpu.available():
        pytest.skip("this wheel has the device stage")
    with pytest.raises(RuntimeError, match="--features cuda"):
        gpu.degrade(REG, "gibbs", None, 0.5, SEED)


@CUDA_BUILD
def test_without_a_device_the_stage_raises() -> None:
    code = (
        "import spectramr_io.gpu as g\n"
        "try:\n    g.init()\nexcept RuntimeError as e:\n    print('RAISED', e)\n"
    )
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "RAISED" in r.stdout and "CUDA device" in r.stdout


@CUDA_BUILD
def test_a_host_tensor_is_refused() -> None:
    if not torch.cuda.is_available():
        pytest.skip("init needs a device before the tensor check")
    x = torch.zeros(1, 2, 8, 8, dtype=torch.complex64)
    with pytest.raises(ValueError, match="CUDA tensor"):
        gpu.degrade(REG, "gibbs", x, 0.5, SEED)


@GPU
def test_options_are_checked_as_degrade_into_checks_them() -> None:
    x = torch.zeros(1, 2, 8, 8, dtype=torch.complex64, device="cuda")
    with pytest.raises(TypeError, match="unexpected keyword"):
        gpu.degrade(REG, "gibbs", x, 0.5, SEED, options={"nope": 1.0})


@GPU
@pytest.mark.parametrize("normal", [True, False])
def test_device_draws_are_the_host_stream_bitwise(normal: bool) -> None:
    gpu.init()
    n, start = 4099, 7
    host = np.empty(n, np.float32)
    fill = nat.stream_fill_normal if normal else nat.stream_fill_uniform
    fill(SEED, "degradation_axis", ["correlated_coil_noise"], host, start)
    dev = torch.empty(n, dtype=torch.float32, device="cuda")
    seed = nat.gpu_stream_seed(REG, "correlated_coil_noise", SEED)
    stream = torch.cuda.current_stream().cuda_stream
    nat.gpu_draws(0, stream, seed, start, n, normal, dev.data_ptr())
    np.testing.assert_array_equal(dev.cpu().numpy(), host)


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize(("axis", "opts", "theta", "rtol"), CASES, ids=lambda v: str(v)[:24])
def test_device_matches_host(axis, opts, theta, rtol, shape, dtype) -> None:
    x = _x(shape, dtype)
    ref = _host(axis, x, theta, opts)
    got = gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), theta, SEED, options=opts)
    got = got.cpu().numpy()
    assert_close(got, ref, rtol, f"{axis} {shape} {dtype}", fft_specials=True)


@GPU
@pytest.mark.parametrize("axis", ["rigid_motion", "correlated_coil_noise", "gibbs"])
def test_theta_zero_and_identity_paths_match_host(axis) -> None:
    x = _x((2, 3, 16, 12), "complex64")
    for theta in (0.0, -1.0):
        ref = _host(axis, x, theta, {})
        got = gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), theta, SEED).cpu().numpy()
        assert_close(got, ref, 1e-6, axis)


@GPU
@pytest.mark.parametrize("axis", ["rigid_motion", "correlated_coil_noise", "slice_pve"])
def test_device_stage_is_deterministic_and_never_syncs(axis) -> None:
    x = torch.from_numpy(_x((2, 4, 32, 32), "complex64")).cuda()
    gpu.degrade(REG, axis, x, 0.5, SEED)  # compile and plan outside the sync check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = gpu.degrade(REG, axis, x, 0.5, SEED)
        b = gpu.degrade(REG, axis, x, 0.5, SEED)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(a, b, axis)


@GPU
def test_device_stage_chains_on_a_batch_dict() -> None:
    x = _x((2, 4, 32, 32), "complex64")
    stage = gpu.DeviceStage([(REG, "gibbs", None), (REG, "slice_pve", {"max_kernel_px": 8.0})])
    batch = stage({"input": torch.from_numpy(x).cuda()}, 0.5, SEED)
    ref = _host("slice_pve", _host("gibbs", x, 0.5, {}), 0.5, {"max_kernel_px": 8.0})
    got = batch["input"].cpu().numpy()
    assert_close(got, ref, 2e-5, "chain", fft_specials=True)


def subnormal_floor(h: int, w: int) -> float:
    """The absolute gap a k-space op may leave on an all-subnormal ``(h, w)`` plane (REPIN.md).

    The device folds the FFT pair's ``1 / (h w)`` into its one k-space pass where the host
    scales by ``1 / sqrt(h w)`` after each transform, so the device's k-space values sit
    ``sqrt(h w)`` lower on the fixed ``2^-149`` grid and each rounding there costs that much
    more; 8 steps of it covers the measured gap (20-70 steps at 24 x 20). Normal-range values
    are unaffected, and a flush still misses this floor by the whole signal scale.
    """
    return 8.0 * float(np.sqrt(h * w)) * 2.0**-149


def _poison(x: np.ndarray) -> np.ndarray:
    """``x`` with a NaN in sample 0 and +Inf / -Inf in the last sample (NaN, +Inf for real input)."""
    y = x.copy()
    y[0, 0, 1, 2] = np.nan
    y[-1, -1, -2, -1] = np.inf
    y[-1, 0, 0, 0] = -np.inf if np.iscomplexobj(y) else np.inf
    return y


def assert_nonfinite_match(got: np.ndarray, ref: np.ndarray, rtol: float, fft: bool = True) -> None:
    """Non-finite lanes where the host has them, finite ones within ``rtol`` of the finite peak;
    NaN bytes and NaN against +-Inf held too unless the output went through a library FFT."""
    assert_close(got, ref, rtol, "degrade", fft_specials=fft)


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("axis", "opts", "theta", "rtol"), CASES, ids=lambda v: str(v)[:24])
def test_non_finite_input_lands_where_the_host_puts_it(axis, opts, theta, rtol, dtype) -> None:
    x = _poison(_x((3, 2, 24, 20), dtype))
    ref = _host(axis, x, theta, opts)
    got = gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), theta, SEED, options=opts)
    got = got.cpu().numpy()
    print(f"{axis} {dtype}: host non-finite {int((~np.isfinite(ref)).sum())}")
    assert_nonfinite_match(got, ref, rtol)


@GPU
@pytest.mark.parametrize("theta", [0.3, 1.0])
@pytest.mark.parametrize(
    "shape", [(2, 3, 40, 32), (1, 2, 31, 37)], ids=lambda s: "x".join(map(str, s))
)
def test_offres_change_matches_host(shape, theta) -> None:
    """The change ``out - x`` (what the op adds) against the host's, not the output's peak."""
    axis, opts = "offres_blur_noncartesian", {"n_spokes": 40}
    x = _x(shape, "complex64")
    ref = _host(axis, x, theta, opts) - x
    got = gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), theta, SEED, options=opts)
    got = got.cpu().numpy() - x
    assert_close(got, ref, 2e-4, f"offres change {shape} theta={theta}", fft_specials=True)


@GPU
@pytest.mark.parametrize("theta", [0.3, 1.0])
@pytest.mark.parametrize("name", ["shared", "coil", "traj", "traj_coil"])
def test_offres_tensor_inputs_match_host(name, theta) -> None:
    """``b0_map_hz`` / ``trajectory`` given (host arrays on both paths), against the host."""
    axis, shape = "offres_blur_noncartesian", (2, 3, 40, 32)
    x = _x(shape, "complex64")
    b, c, h, w = shape
    rng = np.random.default_rng(7)
    r = np.linspace(-np.pi, np.pi, 48)
    a = np.pi * np.arange(31) / 31
    traj = np.stack([(r * np.cos(a)[:, None]).ravel(), (r * np.sin(a)[:, None]).ravel()])
    given = {
        "trajectory": traj.astype(np.float32),
        "readout_times_s": np.tile(np.linspace(0, 3e-3, 48), 31).astype(np.float32),
    }
    one = rng.standard_normal((1, 1, h, w)).astype(np.float32)
    per_coil = rng.standard_normal((b, c, h, w)).astype(np.float32)
    inputs = {
        "shared": {"b0_map_hz": one},
        "coil": {"b0_map_hz": per_coil},
        "traj": given,
        "traj_coil": {**given, "b0_map_hz": per_coil},
    }[name]
    opts = {"samples_per_spoke": 48} if "trajectory" in inputs else None
    ref = np.empty_like(x)
    nat.degrade_into(REG, axis, x, ref, theta, SEED, options=opts, inputs=inputs)
    got = gpu.degrade(
        REG, axis, torch.from_numpy(x).cuda(), theta, SEED, options=opts, inputs=inputs
    )
    assert_close(got.cpu().numpy() - x, ref - x, 2e-4, f"offres {name} {theta}", fft_specials=True)


@GPU
@pytest.mark.parametrize("levels", [4, 5, 6])
@pytest.mark.parametrize(
    "shape", [(2, 3, 64, 48), (1, 2, 70, 33)], ids=lambda s: "x".join(map(str, s))
)
def test_cs_levels_on_both_sides_of_the_tile_limit_match_the_host(shape, levels) -> None:
    opts = {"wavelet_levels": levels, "iterations": 4}
    x = _x(shape, "complex64")
    ref = _host("cs_recon_artifacts", x, 0.9, opts)
    got = gpu.degrade(
        REG, "cs_recon_artifacts", torch.from_numpy(x).cuda(), 0.9, SEED, options=opts
    )
    assert_close(got.cpu().numpy(), ref, 1e-4, f"cs {shape} L={levels}", fft_specials=True)


@GPU
@pytest.mark.parametrize("coils", [63, 64, 65, 128, 130])
def test_correlated_noise_of_any_coil_count_matches_the_host(coils) -> None:
    """The kernel sums L w in blocks of 64 coils; the counts sit on both sides of a block edge."""
    x = _x((2, coils, 12, 10), "complex64")
    ref = _host("correlated_coil_noise", x, 0.7, {})
    got = gpu.degrade(REG, "correlated_coil_noise", torch.from_numpy(x).cuda(), 0.7, SEED)
    assert_close(got.cpu().numpy(), ref, 2e-5, f"coils={coils}", fft_specials=True)


CACHED = """
import sys, torch
from spectramr_io import gpu
gpu.set_kernel_cache(sys.argv[1] or None)
x = torch.ones(1, 2, 16, 16, dtype=torch.complex64, device="cuda")
y = gpu.degrade("physics_registry", "gibbs", x, 0.5, 7)
print(gpu.provenance()["kernel_cache"], "|", y.cpu().numpy().tobytes().hex())
"""


@GPU
def test_a_second_process_reads_the_kernels_the_first_compiled(tmp_path) -> None:
    def run(directory):
        r = subprocess.run(
            [sys.executable, "-c", CACHED, str(directory)], capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
        return r.stdout.strip().split(" | ")

    d = tmp_path / "kernels"
    (off, plain), (first, a), (second, b) = run(""), run(d), run(d)
    n = len(list(d.glob("*.cubin")))
    assert n >= 1 and off == "off"
    assert first == f"{d} (0 read, {n} compiled)"
    assert second == f"{d} ({n} read, 0 compiled)"
    assert plain == a == b


@CUDA_BUILD
def test_a_relative_kernel_cache_is_refused() -> None:
    with pytest.raises(ValueError, match="must be absolute"):
        gpu.set_kernel_cache("kernels")


@GPU
@pytest.mark.parametrize("axis", ["rigid_motion", "cs_recon_artifacts", "offres_blur_noncartesian"])
def test_back_to_back_calls_never_wait_for_the_gpu(axis) -> None:
    """Host tables are staged through pinned memory: with the stream held busy, enqueueing N
    calls returns long before the GPU reaches them (a pageable upload would wait for it)."""
    import time

    x = torch.from_numpy(_x((2, 4, 64, 48), "complex64")).cuda()
    out = torch.empty_like(x)
    for _ in range(3):
        gpu.degrade(REG, axis, x, 0.6, SEED, out=out)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(int(5e8))
    t0 = time.perf_counter()
    for _ in range(8):
        gpu.degrade(REG, axis, x, 0.6, SEED, out=out)
    host_ms = (time.perf_counter() - t0) * 1e3
    end.record()
    torch.cuda.synchronize()
    gpu_ms = start.elapsed_time(end)
    print(f"{axis}: host enqueue {host_ms:.2f} ms, GPU {gpu_ms:.2f} ms")
    assert host_ms < 0.25 * gpu_ms


@GPU
def test_cs_runs_without_importing_spectramr_first() -> None:
    """The device quantile defaults to the installed torch's rank rule."""
    code = (
        "import sys, torch\n"
        "import spectramr_io.gpu as g\n"
        "x = torch.ones(1, 1, 32, 32, dtype=torch.complex64, device='cuda')\n"
        "g.degrade('physics_registry', 'cs_recon_artifacts', x, 0.5, 1)\n"
        "torch.cuda.synchronize()\n"
        "assert 'spectramr' not in sys.modules\n"
        "print('OK')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout
