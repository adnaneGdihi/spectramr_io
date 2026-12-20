"""``norm:*`` of ``coverage.TENSOR_OPS``: the host entries against the owner formulas
(``data/transforms/normalization.py``, in torch), the device entries against the host to each
entry's stated bound, with the statistics left on the device and no host sync."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import coverage, dispatch, gpu

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
GEN = torch.Generator().manual_seed(11)
EPS32 = float(np.finfo(np.float32).eps)


def _rand(*shape, dtype=torch.float32):
    x = torch.randn(*shape, generator=GEN, dtype=torch.float64) * 3 + 1
    if dtype.is_complex:
        return torch.complex(x, torch.randn(*shape, generator=GEN, dtype=torch.float64)).to(dtype)
    return x.to(dtype)


def test_the_table_names_a_cpu_and_a_cuda_entry_per_norm():
    names = {n for n in coverage.TENSOR_OPS if n.startswith("norm:")}
    assert names == {f"norm:{n}" for n in ("zscore", "minmax", "percentile", "kspace_normalize",
                                            "kspace_denormalize")}  # fmt: skip
    assert coverage.violations() == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zscore_is_the_owners(dtype):
    x = _rand(4, 17, 9, dtype=dtype)
    out, st = dispatch.op("norm:zscore", x, eps=1e-8)
    want = (x - x.mean()) / (x.std() + 1e-8)
    torch.testing.assert_close(out, want, rtol=0, atol=8 * EPS32 * want.abs().max().item())
    assert st["mean"] == pytest.approx(x.mean().item(), rel=2 * EPS32)


def test_zscore_mask_selects_and_std_zero_leaves_x():
    x = _rand(64)
    m = torch.arange(64) % 3 == 0
    x[1] = float("nan")  # masked out, so it must not reach the statistics
    out, st = dispatch.op("norm:zscore", x, mask=m)
    sel = x[m]
    assert st["mean"] == pytest.approx(sel.mean().item(), rel=2 * EPS32)
    assert st["std"] == pytest.approx(sel.std().item(), rel=2 * EPS32)
    c = torch.full((8,), 2.5)
    out, st = dispatch.op("norm:zscore", c)
    assert torch.equal(out, c) and st == {"mean": None, "std": None}


def test_minmax_is_the_owners_bitwise():
    x = _rand(5, 31)
    out, st = dispatch.op("norm:minmax", x, out_range=(-1.0, 2.0))
    lo, hi = x.min(), x.max()
    assert torch.equal(out, ((x - lo) / (hi - lo)) * 3.0 + -1.0) and st["applied"]
    flat = torch.full((6,), 4.0)
    out, st = dispatch.op("norm:minmax", flat)
    assert torch.equal(out, flat) and not st["applied"]


def _owner_percentile(x, q=0.99, eps=1e-8):
    m = x.abs()
    s = torch.quantile(m.reshape(-1), q).clamp(min=eps)
    return x / s, s


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_percentile_and_robust_kspace_scale_are_the_owners(dtype):
    x = _rand(3, 40, 33, dtype=dtype)
    want, s = _owner_percentile(x)
    out, st = dispatch.op("norm:kspace_normalize", x)
    assert st["scale"] == s.item()
    torch.testing.assert_close(out, want, rtol=EPS32, atol=0)
    back, _ = dispatch.op("norm:kspace_denormalize", out, scale=st["scale"])
    torch.testing.assert_close(back, x, rtol=4 * EPS32, atol=4 * EPS32)
    if dtype == torch.float32:
        out, st = dispatch.op("norm:percentile", x)
        assert st["scale"] == s.item()
        torch.testing.assert_close(out, want.clamp(0.0, 1.0), rtol=EPS32, atol=0)


def test_log_scaling_round_trips():
    x = _rand(2, 24, 20, dtype=torch.complex64)
    out, st = dispatch.op("norm:kspace_normalize", x, log_scaling=True)
    m = (x / st["scale"]).abs()
    torch.testing.assert_close(out.abs(), torch.log1p(m), rtol=4 * EPS32, atol=1e-7)
    back, _ = dispatch.op("norm:kspace_denormalize", out, scale=st["scale"], log_scaling=True)
    torch.testing.assert_close(back, x, rtol=1e-5, atol=1e-5)


# ---- CUDA -------------------------------------------------------------------------------------

CASES = {
    "norm:zscore": (torch.float32, {"eps": 1e-8}),
    "norm:minmax": (torch.float32, {"out_range": (-1.0, 2.0)}),
    "norm:percentile": (torch.float32, {"pairs": (60, 33)}),
    "norm:kspace_normalize": (torch.complex64, {"log_scaling": True}),
    "norm:kspace_denormalize": (torch.complex64, {"scale": 3.5, "log_scaling": True}),
}


def _host_value(v):
    return v.item() if isinstance(v, torch.Tensor) else v


@needs_cuda
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_device_entry_matches_the_host_without_a_sync(name):
    dtype, kw = CASES[name]
    x = _rand(4, 30, 33, dtype=dtype)
    host, hst = dispatch.op(name, x, **kw)
    xd = x.cuda()
    dispatch.op(name, xd, **kw)  # warm-up: gpu.init, the sort and FFT workspaces, the pinned pool
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev, dst = dispatch.op(name, xd, **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for k, v in dst.items():
        assert not isinstance(v, torch.Tensor) or v.is_cuda, k
        if isinstance(hst[k], bool):
            assert bool(_host_value(v)) == hst[k], k
        elif hst[k] is not None:
            assert _host_value(v) == pytest.approx(hst[k], rel=EPS32), k
    tol = {"norm:minmax": 0.0, "norm:zscore": 8 * EPS32}.get(name, 4 * EPS32)
    torch.testing.assert_close(dev.cpu(), host, rtol=tol, atol=tol * host.abs().max().item())


@needs_cuda
def test_device_zscore_at_std_zero_returns_x_and_a_zero_std():
    c = torch.full((8,), 2.5, device="cuda")
    out, st = dispatch.op("norm:zscore", c)
    assert torch.equal(out, c) and st["std"].item() == 0.0
