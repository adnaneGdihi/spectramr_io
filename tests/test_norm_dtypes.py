"""``norm:percentile``, ``norm:kspace_normalize`` and ``norm:kspace_denormalize`` in float32,
float64, complex64 and complex128 against the owners' torch bodies (gan_mri
``data/normalization``: ``normalize_percentile``, ``normalize_kspace_robust``,
``denormalize_kspace_robust``), and the device entries against the host.

Bounds: the scale is float32 for every dtype (the owners take ``torch.quantile`` of
``magnitude.float()``) and bitwise; the divide, the range steps, the NaN repair and the multiply
are bitwise in the dtype, complex data by torch's complex arithmetic on ``v + 0i`` (non-finite
parts and signed zeros included); the log compression and decompression are within 4 ulp. On
complex data ``clamp`` raises, as ``torch.clamp`` does, and a shifted ``out_range`` scales both
parts and shifts the real part only.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import dispatch, gpu

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
EPS32 = float(np.finfo(np.float32).eps)
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64}


def _planted(kind, shape, dtype, seed=3):
    """The owner tests' planted inputs; a complex input pairs ``re`` with ``flip(re)``."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(*shape, generator=g, dtype=torch.float64) * 4 - 1
    if kind == "nan":
        x.view(-1)[::97] = float("nan")
    elif kind == "inf":
        x.view(-1)[::101] = float("inf")
    elif kind == "negzero":
        x[x < 0.6] = -0.0
    x = x.to(REAL.get(dtype, dtype))
    return torch.complex(x, torch.flip(x, dims=(-1,))) if dtype.is_complex else x


def _bits(t):
    t = torch.view_as_real(t) if t.is_complex() else t
    return t.contiguous().cpu().reshape(-1).view(torch.uint8)


def _same_bits(a, b):
    """Equal bits, every NaN read as one NaN (its sign and payload are unspecified)."""
    a, b = (torch.view_as_real(t) if t.is_complex() else t for t in (a, b))
    a, b = a.cpu(), b.cpu()
    nan = a.isnan()
    return (
        a.dtype == b.dtype
        and torch.equal(nan, b.isnan())
        and torch.equal(_bits(torch.where(nan, 0.0, a)), _bits(torch.where(nan, 0.0, b)))
    )


def _owner_magnitude(x, pairs, eps):
    """``compute_magnitude`` with the layout named (the entries take it as ``pairs``)."""
    if x.is_complex() or pairs is None:
        return torch.abs(x)
    pre, post = pairs
    p = x.reshape(pre, 2, post)
    return torch.sqrt(p[:, 0:1] ** 2 + p[:, 1:2] ** 2 + eps)


def _owner_percentile(x, percentile=0.99, eps=1e-8, out_range=(0.0, 1.0), clamp=True,
                      min_scale=0.0, pairs=None):  # fmt: skip
    """``normalize_percentile``'s body (``torch.quantile`` for ``robust_quantile``, bit-identical
    below its element cap)."""
    scale = torch.quantile(_owner_magnitude(x, pairs, eps).flatten().float(), percentile)
    scale = torch.clamp(scale, min=max(eps, min_scale))
    y = x / scale
    lo, hi = out_range
    if lo != 0.0 or hi != 1.0:
        if clamp:
            y = torch.clamp(y, 0.0, 1.0)
        y = y * (hi - lo) + lo
    elif clamp:
        y = torch.clamp(y, lo, hi)
    if torch.isnan(y).any():
        y = torch.nan_to_num(y, nan=out_range[0])
    return y, scale


def _owner_log(x, inverse=False, eps=1e-8, ceiling=30.0, pairs=None):
    """``compress_kspace_log`` / ``decompress_kspace_log`` (complex, or stacked ``pairs``)."""

    def f(m):
        return m.clamp(max=ceiling).expm1() if inverse else torch.log1p(m)

    if x.is_complex():
        m = x.abs()
        return x * (f(m) / m.clamp_min(eps))
    pre, post = pairs
    p = x.reshape(pre, 2, post)
    m = torch.sqrt(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1] + eps)
    return (p * (f(m) / m.clamp_min(eps)).unsqueeze(1)).reshape(x.shape)


def _max_ulp(got, want, n):
    g = (torch.view_as_real(got) if got.is_complex() else got).numpy()
    w = (torch.view_as_real(want) if want.is_complex() else want).numpy()
    np.testing.assert_array_max_ulp(g, w, maxulp=n)


SHAPE = (4, 24, 20)
REAL_KW = [{}, {"out_range": (-1.0, 1.0)}, {"clamp": False, "min_scale": 2.5},
           {"pairs": (2, 480)}, {"clamp": False, "out_range": (0.5, 3.0), "pairs": (2, 480)}]  # fmt: skip
COMPLEX_KW = [{"clamp": False}, {"clamp": False, "out_range": (-1.0, 1.0)},
              {"clamp": False, "out_range": (0.0, 2.0), "percentile": 0.5}]  # fmt: skip
KINDS = ["plain", "nan", "inf", "negzero"]


def _cases():
    for dtype in DTYPES:
        for i, kw in enumerate(COMPLEX_KW if dtype.is_complex else REAL_KW):
            for kind in KINDS:
                yield pytest.param(dtype, kw, kind, id=f"{str(dtype)[6:]}-{i}-{kind}")


@pytest.mark.parametrize(("dtype", "kw", "kind"), list(_cases()))
def test_percentile_is_the_owners_bitwise(dtype, kw, kind):
    x = _planted(kind, SHAPE, dtype)
    out, st = dispatch.op("norm:percentile", x, **kw)
    want, scale = _owner_percentile(x, **kw)
    assert isinstance(st["scale"], float) and _same_bits(torch.tensor(st["scale"]), scale)
    assert out.dtype == dtype and _same_bits(out, want)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_percentile_refuses_clamp_on_complex_data_as_torch_does(dtype):
    x = _planted("plain", SHAPE, dtype)
    with pytest.raises(RuntimeError):
        _owner_percentile(x, clamp=True)
    for kw in ({}, {"out_range": (-1.0, 1.0)}):
        with pytest.raises(NotImplementedError, match="clamp"):
            dispatch.op("norm:percentile", x, **kw)


def _kspace_pairs(dtype):
    return None if dtype.is_complex else (2, 480)


@pytest.mark.parametrize("kind", ["plain", "negzero", "nan"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_kspace_normalize_and_denormalize_are_the_owners_without_log(dtype, kind):
    x = _planted(kind, SHAPE, dtype)
    pairs = _kspace_pairs(dtype)
    out, st = dispatch.op("norm:kspace_normalize", x, pairs=pairs)
    scale = torch.quantile(_owner_magnitude(x, pairs, 1e-8).flatten().float(), 0.99).clamp(min=1e-8)
    assert _same_bits(torch.tensor(st["scale"]), scale)
    assert out.dtype == dtype and _same_bits(out, x / scale)
    # A Python scale is read as float32, as normalize_kspace_robust's torch.as_tensor does.
    out, st = dispatch.op("norm:kspace_normalize", x, scale=0.3)
    assert _same_bits(out, x / torch.tensor(0.3, dtype=torch.float32))
    s32 = torch.tensor(3.7, dtype=torch.float32)
    back, _ = dispatch.op("norm:kspace_denormalize", x, scale=float(s32))
    assert back.dtype == dtype and _same_bits(back, x * s32)
    back, _ = dispatch.op("norm:kspace_denormalize", x, scale=0.3)
    assert _same_bits(back, x * 0.3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_log_compression_round_trip_is_the_owners_within_4_ulp(dtype):
    x = _planted("plain", SHAPE, dtype)
    pairs = _kspace_pairs(dtype)
    out, st = dispatch.op("norm:kspace_normalize", x, log_scaling=True, pairs=pairs)
    scale = torch.tensor(st["scale"], dtype=torch.float32)
    _max_ulp(out, _owner_log(x / scale, pairs=pairs), 4)
    back, _ = dispatch.op("norm:kspace_denormalize", out, scale=st["scale"], log_scaling=True,
                          pairs=pairs)  # fmt: skip
    _max_ulp(back, _owner_log(out, inverse=True, pairs=pairs) * scale, 4)


def test_an_unsupported_dtype_is_refused():
    for name in ("norm:percentile", "norm:kspace_normalize"):
        with pytest.raises(TypeError):
            dispatch.op(name, torch.ones(8, dtype=torch.float16))


# ---- CUDA -------------------------------------------------------------------------------------

DEVICE = [("norm:percentile", {"clamp": False, "out_range": (-1.0, 1.0)}),
          ("norm:percentile", {}), ("norm:kspace_normalize", {}),
          ("norm:kspace_normalize", {"log_scaling": True}),
          ("norm:kspace_denormalize", {"scale": 3.5}),
          ("norm:kspace_denormalize", {"scale": 3.5, "log_scaling": True})]  # fmt: skip


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("name", "kw"), DEVICE, ids=[f"{n}-{i}" for i, (n, _) in enumerate(DEVICE)]
)
def test_the_device_entry_matches_the_host_per_dtype_without_a_sync(name, kw, dtype):
    if dtype.is_complex and name == "norm:percentile" and kw.get("clamp", True):
        pytest.skip("clamp on complex data raises on both backends")
    kw = dict(kw, pairs=_kspace_pairs(dtype)) if name != "norm:percentile" else dict(kw)
    if name == "norm:percentile" and not dtype.is_complex:
        kw["pairs"] = (2, 480)
    x = _planted("negzero", SHAPE, dtype)
    host, hst = dispatch.op(name, x, **kw)
    xd = x.cuda()
    dispatch.op(name, xd, **kw)  # warm-up: gpu.init, the sort workspace, the pinned pool
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev, dst = dispatch.op(name, xd, **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    s = dst["scale"]
    assert float(s) == pytest.approx(hst["scale"], rel=EPS32)
    assert dev.dtype == dtype and dev.is_cuda
    tol = 4 * EPS32
    torch.testing.assert_close(dev.cpu(), host, rtol=tol, atol=tol * host.abs().max().item())
    if not kw.get("log_scaling") and float(s) == hst["scale"]:
        assert _same_bits(dev, host)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_the_device_complex_steps_are_the_hosts_on_planted_pairs(dtype):
    x = _planted("inf", SHAPE, dtype)
    kw = {"clamp": False, "out_range": (-1.0, 1.0)}
    host, hst = dispatch.op("norm:percentile", x, **kw)
    dev, dst = dispatch.op("norm:percentile", x.cuda(), **kw)
    if float(dst["scale"]) == hst["scale"]:
        assert _same_bits(dev, host)
    with pytest.raises(NotImplementedError, match="clamp"):
        dispatch.op("norm:percentile", x.cuda())
