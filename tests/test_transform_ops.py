"""``transform:*`` of ``coverage.TENSOR_OPS``: the host entries against their owners (torch, numpy,
scipy, the shift theorem), the device entries against the host to each entry's stated bound, and
every device entry free of host syncs."""

from __future__ import annotations

import math

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
ndi = pytest.importorskip("scipy.ndimage")
import torch.nn.functional as F
from spectramr_io import coverage, dispatch, gpu

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
GEN = torch.Generator().manual_seed(7)


def _rand(*shape, dtype=torch.float32):
    x = torch.randn(*shape, generator=GEN, dtype=torch.float64)
    if dtype.is_complex:
        return torch.complex(x, torch.randn(*shape, generator=GEN, dtype=torch.float64)).to(dtype)
    if dtype == torch.bool:
        return x > 0
    if not dtype.is_floating_point:
        return (x.abs() if dtype == torch.uint8 else x).mul(40).round().to(dtype)
    return x.to(dtype)


def _bits(t):
    return t.contiguous().view(torch.uint8) if t.dtype != torch.bool else t


def _owner_pad(x, widths, mode):
    """``data/volumes/patching.py::pad_image``'s fill rule over every axis."""
    stats = {
        "maximum": lambda: x.max().item(),
        "minimum": lambda: x.min().item(),
        "mean": lambda: x.float().mean().item(),
        "median": lambda: torch.quantile(x.float(), 0.5).item(),
    }
    c = float(mode) if isinstance(mode, (int, float)) else stats[mode]() if mode in stats else None
    if c is not None and x.is_floating_point():
        flat = [w for pair in reversed(widths) for w in pair]
        return F.pad(x, flat, value=c)
    a = x.numpy()
    if c is not None:
        return torch.as_tensor(np.pad(a, widths, mode="constant", constant_values=c))
    return torch.as_tensor(np.pad(a, widths, mode=mode))


DTYPES = [torch.float32, torch.float64, torch.int16, torch.uint8, torch.bool, torch.complex64]


def test_the_table_names_a_cpu_and_a_cuda_entry_per_transform():
    names = [n for n in coverage.TENSOR_OPS if n.startswith("transform:")]
    assert len(names) == 8 and coverage.violations() == []


@pytest.mark.parametrize("dtype", [*DTYPES, torch.bfloat16])
@pytest.mark.parametrize("axes", [(0,), (1, 3), (-1,), (0, 2, 3)])
def test_flip_is_torch_flip_bitwise(dtype, axes):
    x = _rand(3, 4, 5, 6, dtype=dtype)
    got = dispatch.op("transform:flip", x, axes=axes)
    assert torch.equal(_bits(got), _bits(torch.flip(x, axes)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_crop_is_the_slice_bitwise(dtype):
    x = _rand(4, 9, 7, dtype=dtype)
    got = dispatch.op("transform:crop", x, start=(1, 2, 0), size=(2, 5, 7))
    assert torch.equal(_bits(got), _bits(x[1:3, 2:7, 0:7]))
    with pytest.raises(ValueError, match="leaves the shape"):
        dispatch.op("transform:crop", x, start=(3, 0, 0), size=(2, 1, 1))


WIDTHS = [(0, 0), (2, 3), (4, 1), (0, 5)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["edge", "reflect", "symmetric", "wrap", "constant", 2.0])
def test_pad_index_and_constant_modes_are_the_owners_bitwise(dtype, mode):
    x = _rand(2, 6, 5, 4, dtype=dtype)
    got = dispatch.op("transform:pad", x, widths=WIDTHS, mode=mode)
    assert torch.equal(_bits(got), _bits(_owner_pad(x, WIDTHS, mode)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.uint8])
@pytest.mark.parametrize("mode", ["maximum", "minimum", "median"])
def test_pad_statistics_are_the_owners_bitwise(dtype, mode):
    x = _rand(2, 6, 5, 4, dtype=dtype)
    got = dispatch.op("transform:pad", x, widths=WIDTHS, mode=mode)
    assert torch.equal(_bits(got), _bits(_owner_pad(x, WIDTHS, mode)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.int16])
def test_pad_mean_is_within_one_float32_ulp_of_torchs(dtype):
    """The host sums in float64 where torch's float32 ``mean`` cascades in float32."""
    x = _rand(2, 33, 31, 17, dtype=dtype) + (3 if dtype.is_floating_point else 0)
    got = dispatch.op("transform:pad", x, widths=WIDTHS, mode="mean")
    want = _owner_pad(x, WIDTHS, "mean")
    fill_got, fill_want = got[0, 0, 0, 0].double(), want[0, 0, 0, 0].double()
    ulp = np.spacing(np.float32(abs(fill_want.item())))
    assert abs(fill_got - fill_want) <= ulp
    inner = (slice(None), slice(2, -3), slice(4, -1), slice(0, -5))
    assert torch.equal(got[inner], x)


def test_pad_bool_takes_numpys_cast_and_statistics():
    x = _rand(3, 4, 5, dtype=torch.bool)
    w = [(1, 2), (0, 3), (2, 0)]
    for mode in ("constant", 3.0, "edge", "wrap", "maximum", "mean", "median"):
        got = dispatch.op("transform:pad", x, widths=w, mode=mode)
        assert got.dtype == torch.bool
        assert torch.equal(got, _owner_pad(x, w, mode)), mode


def test_pad_refuses_what_the_host_does_not_implement():
    x = _rand(2, 3)
    with pytest.raises(NotImplementedError, match="linear_ramp"):
        dispatch.op("transform:pad", x, widths=[(1, 1), (1, 1)], mode="linear_ramp")
    with pytest.raises(TypeError, match="bfloat16"):
        dispatch.op("transform:pad", x.bfloat16(), widths=[(1, 1), (1, 1)], mode="edge")
    with pytest.raises(TypeError, match="complex"):
        dispatch.op("transform:pad", x.to(torch.complex64), widths=[(1, 1), (1, 1)], mode="mean")


@pytest.mark.parametrize("mode", ["reflect", "mirror", "nearest", "wrap", "constant"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_correlate1d_is_scipys_bitwise(mode, dtype):
    x, w = _rand(5, 8, 3, dtype=dtype), [0.25, -0.5, 1.0, 0.125]
    got = dispatch.op("transform:correlate1d", x, weights=w, axis=1, mode=mode, cval=0.5)
    want = ndi.correlate1d(x.numpy(), np.asarray(w), axis=1, mode=mode, cval=0.5)
    assert np.array_equal(got.numpy(), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("mode", ["reflect", "mirror", "nearest", "wrap", "constant"])
@pytest.mark.parametrize("length", [1, 2, 5, 31])
def test_correlate1d_pads_as_the_host_does_on_cuda(mode, length):
    """A pad that fits the line takes a torch kernel, a longer one the index map."""
    x, w = _rand(3, length), [0.1 * i for i in range(1, 8)]
    kw = {"weights": w, "axis": 1, "mode": mode, "cval": 0.5}
    got = dispatch.op("transform:correlate1d", x.cuda(), **kw).cpu()
    want = dispatch.op("transform:correlate1d", x, **kw)
    ulp = torch.nextafter(want.abs(), torch.full_like(want, float("inf"))) - want.abs()
    assert bool(((got - want).abs() <= ulp).all())  # the entry's bound: the float64 sum order


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gaussian_filter_is_scipys(dtype):
    """Weights from libm ``exp`` where NumPy's SIMD ``exp`` differs by an ulp on some taps."""
    x = _rand(6, 9, 4, dtype=dtype)
    got = dispatch.op("transform:gaussian_filter", x, sigmas=(1.2, 0.0, 2.5))
    want = ndi.gaussian_filter(x.numpy(), (1.2, 0.0, 2.5), mode="reflect", truncate=4.0)
    np.testing.assert_allclose(got.numpy(), want, rtol=4e-6 if dtype == torch.float32 else 1e-12, atol=1e-7)  # fmt: skip


BITWISE = [("abs", {}), ("sign", {}), ("scale_offset", {"a": 1.7, "b": -0.3}),
           ("clamp", {"a": -0.5, "b": 0.75}), ("nan_to_num", {"a": 2.0})]  # fmt: skip


@pytest.mark.parametrize(("op", "kw"), BITWISE)
def test_unary_is_torchs_bitwise(op, kw):
    x = _rand(4, 33)
    x[0, :3] = torch.tensor([float("nan"), float("inf"), -0.0])
    torch_op = {
        "abs": lambda: x.abs(), "sign": lambda: torch.sign(x).nan_to_num(0.0) + 0.0,
        "scale_offset": lambda: x * 1.7 - 0.3, "clamp": lambda: x.clamp(-0.5, 0.75),
        "nan_to_num": lambda: x.nan_to_num(2.0),
    }  # fmt: skip
    got = dispatch.op("transform:unary", x, op=op, **kw)
    assert torch.equal(got.nan_to_num(9.0), torch_op[op]().nan_to_num(9.0))


def _shift_ramp(h, w, dy, dx, dtype):
    fy = (torch.arange(h, dtype=torch.float64) - h // 2) / h
    fx = (torch.arange(w, dtype=torch.float64) - w // 2) / w
    return torch.exp(-2j * math.pi * (fy[:, None] * dy + fx[None, :] * dx)).to(dtype)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_shift_kspace_is_the_owners_ramp(dtype):
    k = _rand(2, 3, 12, 9, dtype=dtype)
    got = dispatch.op("transform:shift_kspace", k, dy=1.25, dx=-0.5)
    torch.testing.assert_close(got, k * _shift_ramp(12, 9, 1.25, -0.5, dtype), rtol=4e-7, atol=1e-6)


def _centred(x, inverse=False):
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    d = (-2, -1)
    return torch.fft.fftshift(f(torch.fft.ifftshift(x, dim=d), norm="ortho"), dim=d)


def test_fourier_shift_is_the_shift_theorem_by_plane():
    x = _rand(3, 16, 10, dtype=torch.complex64)
    shifts = [(0.5, -1.0), (2.0, 0.25), (0.0, 0.0)]
    got = dispatch.op("transform:fourier_shift", x, shifts=shifts)
    for p, (dy, dx) in enumerate(shifts):
        want = _centred(_centred(x[p]) * _shift_ramp(16, 10, dy, dx, torch.complex64), True)
        torch.testing.assert_close(got[p], want, rtol=1e-5, atol=1e-5)


# ---- CUDA: the device entry against the host, to the entry's bound, without a host sync -------

CASES = {
    "transform:flip": ((3, 4, 5, 6), {"axes": (0, 2, 3)}, 0),
    "transform:crop": ((4, 9, 7), {"start": (1, 2, 0), "size": (2, 5, 7)}, 0),
    "transform:pad": ((2, 6, 5, 4), {"widths": WIDTHS, "mode": "symmetric"}, 0),
    "transform:correlate1d": ((5, 8, 3), {"weights": [0.25, 0.5, 0.25], "axis": 1}, 1),
    "transform:gaussian_filter": ((6, 9, 4), {"sigmas": (1.2, 0.0, 2.5)}, 1),
    "transform:unary": ((4, 33), {"op": "scale_offset", "a": 1.7, "b": -0.3}, 0),
}


def _ulps(a, b):
    """The largest difference in float32 ulps of the host value, element by element."""
    a, b = a.cpu().double().numpy(), b.double().numpy()
    return float((np.abs(a - b) / np.spacing(np.abs(b).astype(np.float32))).max())


@needs_cuda
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_device_entry_matches_the_host_without_a_sync(name):
    shape, kw, ulps = CASES[name]
    x = _rand(*shape)
    host, xd = dispatch.op(name, x, **kw), x.cuda()
    dispatch.op(name, xd, **kw)  # warm-up: gpu.init, plans, the pinned pool
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev = dispatch.op(name, xd, **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    if ulps == 0:
        assert torch.equal(dev.cpu(), host)
    else:
        assert _ulps(dev, host) <= ulps


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axes", [(0,), (1, 3), (0, 2, 3), (0, 1, 2, 3, 4)])
def test_device_flip_is_bitwise_for_every_run_pattern(dtype, axes):
    x = _rand(3, 1, 5, 6, 2, dtype=dtype)
    dev = dispatch.op("transform:flip", x.cuda(), axes=axes)
    assert torch.equal(_bits(dev.cpu()), _bits(torch.flip(x, axes)))


@needs_cuda
@pytest.mark.parametrize("axes", [(0, 2, 4), (1, 3), (0, 1, 3, 4)])
def test_device_flip_past_three_runs_takes_two_gathers(axes):
    x = _rand(3, 4, 5, 6, 2, dtype=torch.float64)
    dev = dispatch.op("transform:flip", x.cuda(), axes=axes)
    assert torch.equal(dev.cpu(), torch.flip(x, axes))


@needs_cuda
@pytest.mark.parametrize("mode", ["edge", "reflect", "wrap", "constant", 1.5, "maximum", "median", "mean"])  # fmt: skip
@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.bool])
def test_device_pad_matches_the_host(mode, dtype):
    x = _rand(2, 6, 5, 4, dtype=dtype)
    dev = dispatch.op("transform:pad", x.cuda(), widths=WIDTHS, mode=mode).cpu()
    host = dispatch.op("transform:pad", x, widths=WIDTHS, mode=mode)
    if mode == "mean" and dtype == torch.float32:
        assert (dev - host).abs().max() <= np.spacing(np.float32(host.abs().max().item()))
    else:
        assert torch.equal(dev, host)


@needs_cuda
@pytest.mark.parametrize("op", ["exp", "log1p", "expm1", "sqrt", "abs", "sign", "nan_to_num"])
# sqrt is IEEE on both (torch builds CUDA without fast math), so it is held bitwise.
def test_device_unary_is_within_three_ulp(op):
    x = _rand(1000).abs() if op in ("sqrt", "log1p") else _rand(1000)
    dev, host = (dispatch.op("transform:unary", t, op=op) for t in (x.cuda(), x))
    assert _ulps(dev, host) <= (3 if op in ("exp", "log1p", "expm1") else 0)


@needs_cuda
def test_device_shifts_match_the_host():
    k = _rand(2, 3, 12, 9, dtype=torch.complex64)
    a, b = (dispatch.op("transform:shift_kspace", t, dy=1.25, dx=-0.5) for t in (k.cuda(), k))
    torch.testing.assert_close(a.cpu(), b, rtol=4 * 2**-23, atol=4 * 2**-23 * b.abs().max().item())
    shifts = [(0.5, -1.0), (2.0, 0.25), (0.0, 3.0)] * 2
    a, b = (dispatch.op("transform:fourier_shift", t, shifts=shifts) for t in (k.cuda(), k))
    torch.testing.assert_close(a.cpu(), b, rtol=1e-5, atol=1e-5 * b.abs().max().item())
