"""The CUDA stage transforms (`--features cuda` wheel): per-op parity with the host stage.

The host reference is the stage itself, run through the plane (`spectramr.data.plane`) on each
item; the device takes the item's deterministic-twin options and, for a drawing stage, its stream
key (`plane_draw_seed`). Tolerances: the FFT ops match to the FFT's rounding (cuFFT against
rustfft); the bias field matches to CUDA's double `exp` against libm, which moves a float32 output
only when a double lands on a rounding boundary; Rician noise is bitwise, its float64 normals
being the host stream's (both evaluate rng/normal64.rs's fdlibm polynomials unfused).
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import (  # noqa: F401
    assert_bitwise,
    assert_close,
    assert_nan_bytes,
    seed_specials,
)
from _device_parity import bits as bits_of

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
ROOT = 13
COEF = [0.37 * float(np.sin(1.3 * i)) for i in range(20)]
SHAPES = [(2, 1, 40, 36, 12), (2, 2, 33, 17, 9), (1, 1, 64, 48, 1)]


def _vol(shape):
    g = torch.Generator().manual_seed(sum(shape))
    return seed_specials(torch.rand(shape, generator=g, dtype=torch.float32) + 0.05)


def _host(stage, v, sample):
    s = T.Subject(input=T.ScalarImage(tensor=v.clone()), file_id=sample, slice_index=0)
    with T.draw_scope(sample, pass_index=0, seed=ROOT):
        return stage(s)["input"].data.numpy()


def _plane(name, item):
    from spectramr.data.plane.project.intensity_augmentation import RandomRicianNoise
    from spectramr_io.subjects.artifacts import Ghosting, Spike
    from spectramr_io.subjects.intensity import BiasField

    if name == "Ghosting":
        return Ghosting(item["num_ghosts"], item["axis"], item["intensity"], item["restore"])
    if name == "Spike":
        return Spike(item["spikes_positions"], item["intensity"])
    if name == "BiasField":
        return BiasField(item["coefficients"], item["order"])
    return RandomRicianNoise(item["noise_level"])


# Outputs through a library FFT: NaN against +-Inf follows the factorisation (assert_close).
FFT_OPS = ("Ghosting", "Spike")
CASES = [
    ("Ghosting", [{"num_ghosts": 6, "axis": 0, "intensity": 0.7, "restore": None},
                  {"num_ghosts": 3, "axis": 2, "intensity": 0.4, "restore": 0.2}], 2e-5),
    ("Ghosting", [{"num_ghosts": 0, "axis": 1, "intensity": 0.7, "restore": None},
                  {"num_ghosts": 4, "axis": 1, "intensity": 0.9, "restore": None}], 2e-5),
    ("Spike", [{"spikes_positions": [[0.1, 0.2, 0.3]], "intensity": 2.0, "invert": False},
               {"spikes_positions": [[0.7, 0.4, 0.5], [0.2, 0.9, 0.0]], "intensity": 1.3,
                "invert": False}], 2e-5),
    ("BiasField", [{"coefficients": COEF, "order": 3, "invert": False},
                   {"coefficients": COEF[:10], "order": 2, "invert": False}], 1e-6),
    ("RandomRicianNoise", [{"noise_level": 0.05}, {"noise_level": 0.2}], 0.0),
]  # fmt: skip


def _run(name, items, shape):
    b = shape[0]
    items = (items * b)[:b]
    v = _vol(shape)
    host = np.stack([_host(_plane(name, items[k]), v[k], f"p{k}") for k in range(b)])
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", name, "0") for k in range(b)]
    x = v.cuda()
    y = gpu.transform(name, x, items, seeds=seeds if name == "RandomRicianNoise" else None)
    return host, y.cpu().numpy(), x


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name,items,tol", CASES)
def test_device_matches_the_host_stage(name, items, tol, shape) -> None:
    host, dev, _ = _run(name, items, shape)
    differ = int((bits_of(dev) != bits_of(host)).sum())
    print(f"{name} {shape}: {differ}/{host.size} voxels not bitwise")
    if tol == 0.0:
        assert_bitwise(dev, host, name)
    else:
        assert_close(dev, host, tol, name, fft_specials=name in FFT_OPS)


def _assert_nonfinite_match(got, ref, tol, fft=False):
    assert_bitwise(got, ref) if tol == 0.0 else assert_close(got, ref, tol, fft_specials=fft)


@GPU
@pytest.mark.parametrize("name,items,tol", CASES)
def test_non_finite_input_lands_where_the_host_puts_it(name, items, tol) -> None:
    shape = (3, 1, 20, 18, 7)
    items = (items * 3)[:3]
    v = _vol(shape)
    v[0, 0, 3, 4, 5] = float("nan")
    v[1, 0, 0, 0, 0] = float("inf")
    v[2, 0, 19, 17, 6] = float("-inf")
    host = np.stack([_host(_plane(name, items[k]), v[k], f"p{k}") for k in range(3)])
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", name, "0") for k in range(3)]
    kw = {"seeds": seeds} if name == "RandomRicianNoise" else {}
    dev = gpu.transform(name, v.cuda(), items, **kw).cpu().numpy()
    print(f"{name}: host non-finite {int((~np.isfinite(host)).sum())}")
    _assert_nonfinite_match(dev, host, tol, name in FFT_OPS)


@GPU
def test_an_untouched_item_is_copied_bitwise() -> None:
    items = [{"num_ghosts": 0, "axis": 0, "intensity": 0.5, "restore": None}] * 2
    _, dev, x = _run("Ghosting", items, SHAPES[0])
    np.testing.assert_array_equal(dev, x.cpu().numpy())


@GPU
@pytest.mark.parametrize("name,items,tol", CASES)
def test_calls_never_sync_the_host_and_repeat_bitwise(name, items, tol) -> None:
    shape = SHAPES[1]
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", name, "0") for k in range(shape[0])]
    x = _vol(shape).cuda()
    kw = {"seeds": seeds} if name == "RandomRicianNoise" else {}
    out = torch.empty_like(x)
    gpu.transform(name, x, items, out=out, **kw)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = gpu.transform(name, x, items, out=torch.empty_like(x), **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(out, again, "repeat")


@GPU
def test_refusals_name_the_problem() -> None:
    x = _vol(SHAPES[0]).cuda()
    with pytest.raises(Exception, match="has no CUDA stage yet"):
        gpu.transform("DoubleAngleB1", x, {})
    with pytest.raises(Exception, match="stream key"):
        gpu.transform("RandomRicianNoise", x, {"noise_level": 0.1})
    bias = {"coefficients": COEF, "order": 3, "invert": False}
    with pytest.raises(Exception, match="include/exclude deselect"):
        gpu.transform("BiasField", x, {**bias, "exclude": ["input"]})
    with pytest.raises(ValueError, match="CUDA tensor"):
        gpu.transform("BiasField", x.cpu(), {"coefficients": COEF, "order": 3, "invert": False})
    with pytest.raises(Exception, match="share"):
        gpu.transform("Spike", x, [
            {"spikes_positions": [[0.1, 0.2, 0.3]], "intensity": 1.0, "invert": False},
            {"spikes_positions": [[0.1, 0.2, 0.3]], "intensity": 1.0, "invert": True},
        ])  # fmt: skip


@GPU
@pytest.mark.parametrize("start", [0, 1, 12345])
def test_device_f64_normals_are_bitwise_the_host_stream(start) -> None:
    n = 1 << 20
    key = nat.plane_draw_seed(ROOT, 0, "p0", "RandomRicianNoise", "0")
    host = np.empty(n)
    nat.stream_fill_normal(ROOT, "data_sample", ["plane|0|p0|RandomRicianNoise|0"], host, start)
    dev = torch.empty(n, dtype=torch.float64, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    nat.gpu_normal64(dev.device.index, stream, key, start, n, dev.data_ptr())
    got = dev.cpu().numpy()
    assert int((got.view(np.uint64) != host.view(np.uint64)).sum()) == 0


def _blur_case(shape, intensity=0.8, k=5):
    from spectramr.data.plane.project.intensity_augmentation import RandomMotionBlur

    stage = RandomMotionBlur(intensity, k)
    key = stage.instance_key
    seed = nat.derive_seed(ROOT, "data_sample", [f"plane|run|RandomMotionBlur|direction|{key}"])
    item = {"motion_intensity": intensity, "blur_kernel_size": k, "instance_key": key}
    return stage, item, seed


@GPU
@pytest.mark.parametrize("shape", [(2, 1, 24, 20, 11), (1, 2, 17, 9, 13)])
@pytest.mark.parametrize("k", [3, 5])
def test_motion_blur_is_bitwise_the_host_stage(shape, k) -> None:
    stage, item, seed = _blur_case(shape, k=k)
    v = _vol(shape)
    v[0, 0, 2, 3, 4] = float("nan")
    host = np.stack([_host(stage, v[b], f"p{b}") for b in range(shape[0])])
    dev = gpu.transform("RandomMotionBlur", v.cuda(), item, seeds=[seed] * shape[0])
    dev = dev.cpu().numpy()
    print(f"blur {shape} k={k}: {int((dev != host).sum() - np.isnan(host).sum())} voxels differ")
    _assert_nonfinite_match(dev, host, 0.0)


@GPU
def test_motion_blur_at_zero_intensity_copies_and_refuses_like_the_host() -> None:
    _, item, seed = _blur_case((1, 1, 8, 8, 8), intensity=0.0)
    x = _vol((1, 1, 8, 8, 8)).cuda()
    np.testing.assert_array_equal(gpu.transform("RandomMotionBlur", x, item, seeds=[seed]).cpu(), x.cpu())
    small = _vol((1, 1, 8, 8, 4)).cuda()
    with pytest.raises(Exception, match="at least blur_kernel_size"):
        gpu.transform("RandomMotionBlur", small, dict(item, motion_intensity=0.5), seeds=[seed])
