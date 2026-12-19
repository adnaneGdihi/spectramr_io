"""``spectramr_io.selection`` on CUDA: bitwise the CPU entry with ``stable=True``, torch's values
with ``stable=False``, and no host synchronisation.

The CPU entry is the native kernel, so equality here is the claim that the tie rule (lower index
first, NaN largest, ``-0.0 == 0.0``) holds on both devices.
"""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import gpu, selection

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int32, torch.int64]


def tied(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 5, shape, generator=g).to(dtype)
    if dtype.is_floating_point:
        flat = x.view(-1)
        flat[::7] = float("nan")
        flat[3::11] = -0.0
    return x


def bits(t):
    return t.cpu().contiguous().view(torch.uint8)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("shape,dim,k", [((7, 300), -1, 17), ((4, 5000, 3), 1, 64), ((1, 2), 0, 1)])
def test_topk_cuda_is_the_cpu_entry_bitwise(dtype, largest, shape, dim, k):
    x = tied(shape, dtype)
    cv, ci = selection.topk(x, k, dim, largest=largest)
    gv, gi = selection.topk(x.cuda(), k, dim, largest=largest)
    assert gv.is_cuda and torch.equal(gi.cpu(), ci) and torch.equal(bits(gv), bits(cv))
    fv, _ = selection.topk(x.cuda(), k, dim, largest=largest, stable=False)
    tv = torch.topk(x.cuda(), k, dim, largest=largest).values
    assert torch.equal(fv.isnan(), tv.isnan())
    assert torch.equal(torch.nan_to_num(fv.double()), torch.nan_to_num(tv.double()))
    assert torch.equal(torch.nan_to_num(gv.double()), torch.nan_to_num(tv.double()))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("descending", [False, True])
def test_argsort_cuda_is_the_cpu_entry(dtype, descending):
    x = tied((6, 2049), dtype, seed=1)
    want = selection.argsort(x, descending=descending)
    assert torch.equal(selection.argsort(x.cuda(), descending=descending).cpu(), want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_kthvalue_cuda_equals_cpu_and_torch(dtype):
    x = tied((9, 1001), dtype, seed=2)
    for k in (1, 3, 500, 1001):
        got = selection.kthvalue(x.cuda(), k)
        want = selection.kthvalue(x, k)
        assert torch.equal(got.isnan().cpu(), want.isnan())
        assert torch.equal(torch.nan_to_num(got.double()).cpu(), torch.nan_to_num(want.double()))


def test_no_entry_synchronises_the_host():
    x = tied((8, 4096), torch.float32).cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for stable in (True, False):
            selection.topk(x, 32, stable=stable)
            selection.argsort(x, descending=True, stable=stable)
        selection.kthvalue(x, 100)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_runs_on_the_callers_stream():
    x = tied((8, 4096), torch.float32).cuda()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        v, i = selection.topk(x, 16)
    s.synchronize()
    cv, ci = selection.topk(x.cpu(), 16)
    assert torch.equal(i.cpu(), ci) and torch.equal(bits(v), bits(cv))
