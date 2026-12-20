"""A non-contiguous input gives the contiguous input's result, bit for bit, through every entry
that hands a native kernel an output buffer; an output buffer that is not C-contiguous is refused,
never written through a hidden copy.

On 9dbd9d1e the host entries allocated with ``torch.empty_like``, which keeps a permuted
(Fortran-order) input's strides; ``_np`` then made a contiguous copy of the output, the kernel
wrote the copy, and the entry returned the untouched buffer. The fill planted before each call
makes that buffer recognisable rather than leaving the result to whatever ``malloc`` returns.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import _native, dispatch, gpu, selection, transform_entries, window

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")


def _rand(shape, dtype, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g, dtype=torch.float64) * 3 + 1
    if dtype.is_complex:
        y = torch.randn(*shape, generator=g, dtype=torch.float64)
        return torch.complex(x, y).to(dtype)
    return x.to(dtype)


def _fortran(x):
    """``x``'s values with reversed (column-major) strides: dense, not C-contiguous."""
    rev = list(range(x.dim()))[::-1]
    return x.permute(rev).contiguous().permute(rev)


def _sliced(x):
    """``x``'s values as every other element of a wider buffer: neither dense nor contiguous."""
    wide = torch.zeros(*x.shape[:-1], 2 * x.shape[-1], dtype=x.dtype, device=x.device)
    wide[..., ::2] = x
    return wide[..., ::2]


LAYOUTS = {"fortran": _fortran, "sliced": _sliced}


def _poison(like):
    """Free a same-sized buffer of 1234.5 so the next allocation of that size likely reuses it."""
    torch.full(tuple(like.shape), 1234.5, dtype=like.dtype, device=like.device).add_(0)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype
        ra = torch.view_as_real(a) if a.is_complex() else a
        rb = torch.view_as_real(b) if b.is_complex() else b
        assert torch.equal(ra.contiguous().cpu(), rb.contiguous().cpu())
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for u, v in zip(a, b, strict=True):
            _same(u, v)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    else:
        assert a == b or (a != a and b != b)


F32, C64 = torch.float32, torch.complex64
#: name: (shape, dtype, kwargs). One row per host entry that hands a kernel an output buffer.
HOST = {
    "transform:flip": ((6, 5, 4), F32, {"axes": [0, 2]}),
    "transform:crop": ((6, 5, 4), F32, {"start": [1, 0, 1], "size": [4, 5, 2]}),
    "transform:pad": ((6, 5, 4), F32, {"widths": [(1, 2), (0, 1), (2, 0)], "mode": "reflect"}),
    "transform:gaussian_filter": ((6, 9, 4), F32, {"sigmas": (1.2, 0.0, 2.5)}),
    "transform:correlate1d": ((5, 8, 3), F32, {"weights": [0.25, 0.5, 0.25], "axis": 1}),
    "transform:unary": ((7, 33), F32, {"op": "scale_offset", "a": 1.7, "b": -0.3}),
    "transform:shift_kspace": ((3, 8, 6), C64, {"dy": 1.25, "dx": -0.5}),
    "transform:fourier_shift": ((3, 8, 6), C64, {"shifts": [(0.5, -1.0)] * 3}),
    "norm:zscore": ((4, 17, 9), F32, {"eps": 1e-8}),
    "norm:minmax": ((5, 31), F32, {"out_range": (-1.0, 2.0)}),
    "norm:percentile": ((4, 30, 33), F32, {}),
    "norm:kspace_normalize": ((3, 40, 33), C64, {}),
    "norm:kspace_denormalize": ((3, 40, 33), C64, {"scale": 3.5}),
    "resample:area": ((2, 3, 8, 6), F32, {"size": [4, 3]}),
    "coils:unit_rss": ((6, 5, 7), C64, {"coil_axis": 0, "eps": 1e-6}),
    "linalg:eigh": ((3, 4, 4), C64, {}),
    "reorient": ((2, 4, 5, 3), F32, {"lead": (2,), "shape": [4, 5, 3], "perm": [2, 0, 1],
                                     "flips": [True, False, True]}),
}  # fmt: skip


def _input(name, shape, dtype):
    x = _rand(shape, dtype)
    if name == "linalg:eigh":
        x = x @ x.mH  # Hermitian, so every layout is a valid input
    return x


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("name", sorted(HOST))
def test_a_non_contiguous_host_input_gives_the_contiguous_result(name, layout):
    shape, dtype, kw = HOST[name]
    x = _input(name, shape, dtype)
    xv = LAYOUTS[layout](x)
    assert not xv.is_contiguous() and torch.equal(xv, x)
    _poison(x)
    got = dispatch.op(name, xv, **kw)
    _same(got, dispatch.op(name, x, **kw))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_public_topk_of_a_non_contiguous_input(layout):
    x = _rand((9, 40), F32)
    _same(selection.topk(LAYOUTS[layout](x), 5), selection.topk(x, 5))


def test_an_entry_output_is_c_contiguous_for_a_permuted_input():
    x = _fortran(_rand((6, 5, 4), F32))
    for name, kw in (("transform:flip", {"axes": [1]}), ("transform:unary", {"op": "abs"})):
        assert dispatch.op(name, x, **kw).is_contiguous(), name
    assert dispatch.op("norm:minmax", x)[0].is_contiguous()


# ---- the refusals: a non-contiguous output is never written through a copy -------------------


def test_the_host_binding_refuses_a_fortran_order_output():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    out = np.asfortranarray(np.zeros_like(x))
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.flip_into(x, out, [0])
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.unary_into(x, out, "abs")
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.minmax_into(x, out)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_output_view_refuses_a_non_contiguous_buffer(layout):
    out = LAYOUTS[layout](torch.zeros(3, 4, 5))
    with pytest.raises(ValueError, match="must be C-contiguous"):
        transform_entries._np_out(out)
    with pytest.raises(ValueError, match="must be C-contiguous"):
        dispatch.require_dense_out(out, "op")
    assert dispatch.empty_out(out).is_contiguous()
    assert dispatch.empty_out(out).shape == out.shape


# ---- CUDA -------------------------------------------------------------------------------------

CUDA_OPS = [n for n in HOST if n.startswith(("transform:", "norm:"))] + ["reorient"]


@needs_cuda
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("name", sorted(CUDA_OPS))
def test_a_non_contiguous_device_input_gives_the_contiguous_result(name, layout):
    shape, dtype, kw = HOST[name]
    x = _input(name, shape, dtype).cuda()
    xv = LAYOUTS[layout](x)
    assert not xv.is_contiguous()
    _poison(x)
    _same(dispatch.op(name, xv, **kw), dispatch.op(name, x, **kw))


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_window_extract_reads_a_non_contiguous_input(layout, dev):
    x = _rand((2, 3, 11, 9), F32).to(dev)
    n = window.plan([11, 9], (4, 4), 0.25)["windows"]
    kw = {"b": 2, "c": 3, "size": [11, 9], "roi": [4, 4], "overlap": 0.25, "first": 0, "count": n}
    _same(dispatch.op("window:extract", LAYOUTS[layout](x), **kw),
          dispatch.op("window:extract", x, **kw))  # fmt: skip


@needs_cuda
def test_device_window_accumulate_refuses_a_non_contiguous_accumulator():
    acc = _fortran(torch.zeros(1, 2, 8, 8, device="cuda"))
    w = torch.zeros(4, 4, device="cuda")
    pred = torch.zeros(4, 2, 4, 4, device="cuda")
    with pytest.raises(ValueError, match="must be C-contiguous"):
        dispatch.op("window:accumulate", acc, pred, w, geo=(1, 2, [8, 8], [4, 4], 0.0, 0, 4))
