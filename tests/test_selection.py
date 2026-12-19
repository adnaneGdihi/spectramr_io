"""``spectramr_io.selection`` on CPU: the documented tie rule, torch's values, the refusals.

The rule is written with torch's stable sort (zeros folded): lower index first among equal
values, NaN largest, ``-0.0 == 0.0``. ``torch.topk`` / ``kthvalue`` values must match exactly; their
indices are compared only where the input has no ties, since torch leaves tie order unspecified.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import _native, coverage, selection

DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int16, torch.uint8,
          torch.int64]  # fmt: skip


def rule(x, dim, descending):
    keys = x + 0 if x.is_floating_point() else x
    return torch.sort(keys, dim=dim, descending=descending, stable=True).indices


def bits(t):
    return t.contiguous().view(torch.uint8)


def raw_gather(x, dim, idx):
    """``x.gather`` on the raw words: torch's CPU bfloat16 gather rewrites NaN payloads."""
    word = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    return x.view(word).gather(dim, idx).view(x.dtype)


def tied(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 5, shape, generator=g).to(dtype)
    if dtype.is_floating_point:
        flat = x.view(-1)
        flat[::7] = float("nan")
        flat[3::11] = -0.0
    return x


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_is_the_rule_and_torchs_values(dtype, dim, largest):
    x = tied((6, 37, 5), dtype)
    k = min(4, x.shape[dim])
    v, i = selection.topk(x, k, dim, largest=largest)
    want = rule(x, dim, largest).narrow(dim, 0, k)
    assert torch.equal(i, want)
    assert torch.equal(bits(v), bits(raw_gather(x, dim, want)))  # bitwise: -0.0, NaN payloads
    tv = torch.topk(x, k, dim, largest=largest).values
    assert torch.equal(v.isnan(), tv.isnan())
    assert torch.equal(torch.nan_to_num(v.double()), torch.nan_to_num(tv.double()))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("descending", [False, True])
def test_argsort_is_stable_both_ways(dtype, descending):
    x = tied((3, 4, 41), dtype, seed=1)
    for dim in (-1, 1):
        got = selection.argsort(x, dim, descending=descending)
        assert torch.equal(got, rule(x, dim, descending))
        assert torch.equal(got, selection.argsort(x, dim, descending=descending, stable=False))


@pytest.mark.parametrize("dtype", DTYPES)
def test_kthvalue_equals_torch(dtype):
    x = tied((5, 29), dtype, seed=2)
    for k in (1, 2, 15, 29):
        for dim, keep in ((-1, False), (0, True)):
            kk = min(k, x.shape[dim])
            got = selection.kthvalue(x, kk, dim, keepdim=keep)
            want = torch.kthvalue(x, kk, dim, keepdim=keep).values
            assert got.shape == want.shape and got.dtype == want.dtype
            np.testing.assert_array_equal(got.double().numpy(), want.double().numpy())


def test_tie_rule_examples():
    x = torch.tensor([1.0, 3, 3, 3, 0, 3])
    assert selection.topk(x, 3)[1].tolist() == [1, 2, 3]
    assert selection.topk(x, 2, largest=False)[1].tolist() == [4, 0]
    n = torch.tensor([1.0, float("nan"), 2, float("nan")])
    assert selection.topk(n, 2)[1].tolist() == [1, 3]
    assert selection.argsort(n, descending=True).tolist() == [1, 3, 2, 0]
    z = torch.tensor([0.0, -0.0, 0, -0.0, -1])
    assert selection.argsort(z).tolist() == [4, 0, 1, 2, 3]
    assert selection.argsort(z, descending=True).tolist() == [0, 1, 2, 3, 4]


def test_provenance_and_table():
    prov: dict = {}
    selection.argsort(torch.arange(4.0), provenance=prov)
    assert prov == {"backends": {selection.ARGSORT: "cpu"}}
    for name in (selection.TOPK, selection.KTH, selection.ARGSORT):
        assert {"cpu", "cuda"} <= set(coverage.TENSOR_OPS[name])
    assert coverage.violations() == []


def test_empty_and_refusals():
    e = torch.empty(0, 5)
    assert selection.topk(e, 2)[0].shape == (0, 2)
    assert selection.kthvalue(e, 1).shape == (0,)
    assert selection.argsort(e).shape == (0, 5)
    x = torch.arange(6.0)
    with pytest.raises(ValueError, match="out of range"):
        selection.topk(x, 7)
    with pytest.raises(ValueError, match="out of range"):
        selection.kthvalue(x, 0)
    with pytest.raises(ValueError, match="0-d"):
        selection.argsort(torch.tensor(1.0))
    with pytest.raises(ValueError, match="requires grad"):
        selection.topk(x.clone().requires_grad_(), 2)
    with pytest.raises(TypeError, match="dtype"):
        selection.argsort(torch.tensor([True, False]))


def test_native_rows_and_descending():
    x = np.array([[2, 1, 2, 0], [5, 5, 1, 5]], np.int32)
    out = np.empty(8, np.int64)
    _native.argsort_into(x, out, rows=2, descending=True)
    assert out.tolist() == [0, 2, 1, 3, 0, 1, 3, 2]
    kth = np.empty(2, np.int32)
    _native.kth_value_into(x, kth, 2)
    assert kth.tolist() == [1, 5]
    v, i = np.empty(4, np.int32), np.empty(4, np.int64)
    _native.topk_into(x, v, i, largest=False, rows=2)
    assert v.tolist() == [0, 1, 1, 5] and i.tolist() == [3, 1, 2, 0]
    with pytest.raises(ValueError, match="rows"):
        _native.argsort_into(x, out, rows=3)
