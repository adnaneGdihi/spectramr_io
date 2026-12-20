"""``spectramr_io.percentile`` on CPU: bitwise ``np.percentile`` (method ``linear``), the CUDA
entry's arithmetic (``sorted_lerp``) bitwise the native entry on CPU tensors, the plan against
numpy's index rule, the refusals, and that the production wheel carries it.

Inputs avoid tied zeros of both signs, where either sign may come back (numpy leaves it unspecified).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
import spectramr_io
from spectramr_io import _native, coverage, quantiles

PS = (0.0, 0.5, 1.0, 2.5, 25.0, 33.3, 50.0, 75.0, 97.5, 99.0, 99.9, 100.0)


def cases(dtype):
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 7, 100, 4097, 100003):
        x = (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)).astype(dtype)
        yield f"normal{n}", x
        yield f"ties{n}", np.round(x * 3).astype(dtype) + dtype(0.5)
        if n > 2:
            y = x.copy()
            y[n // 2] = np.inf
            yield f"inf{n}", y
            y = x.copy()
            y[-1] = np.nan
            yield f"nan{n}", y


def same(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.array_equal(got, want, equal_nan=True)


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_is_numpy_bitwise_and_the_device_arithmetic_is_the_native_entry(dtype):
    for name, x in cases(dtype):
        want = np.percentile(x, PS)
        got = spectramr_io.percentile(torch.from_numpy(x), PS)
        assert got.dtype == torch.float64 and got.shape == (len(PS),)
        assert same(got.numpy(), want), name
        assert same(quantiles.sorted_lerp(torch.from_numpy(x), PS).numpy(), want), name
        assert same(_native.percentile_numpy(x, list(PS)), want), name


def test_percentile_reads_the_whole_tensor_in_any_layout():
    x = torch.randn(4, 5, 6, dtype=torch.float64).transpose(0, 2)
    want = np.percentile(x.numpy(), (1, 99))
    assert same(spectramr_io.percentile(x, (1, 99)).numpy(), want)


def test_the_plan_is_numpys_index_rule():
    n = 11
    plan = _native.percentile_plan(n, [0.0, 37.5, 90.0, 100.0])
    assert plan[0] == (0, 1, 0.0)
    assert plan[1][:2] == (3, 4) and plan[1][2] == 10 * 0.375 - 3
    assert plan[2] == (9, 10, 0.0)
    assert plan[3] == (10, 10, 11.0)  # at the last rank numpy lerps the maximum with itself


def test_refusals():
    with pytest.raises(ValueError, match="empty"):
        spectramr_io.percentile(torch.zeros(0), (50,))
    with pytest.raises(ValueError, match=r"range \[0, 100\]"):
        spectramr_io.percentile(torch.zeros(3), (101,))
    with pytest.raises(TypeError, match="float32 or float64"):
        spectramr_io.percentile(torch.zeros(3, dtype=torch.int32), (50,))
    with pytest.raises(ValueError, match="requires grad"):
        spectramr_io.percentile(torch.zeros(3, requires_grad=True), (50,))


def test_percentile_is_a_tensor_op_with_both_backends():
    assert coverage.TENSOR_OPS[quantiles.PERCENTILE] == {
        "cpu": quantiles.percentile_cpu,
        "cuda": quantiles.percentile_cuda,
    }
    prov: dict = {}
    spectramr_io.percentile(torch.ones(3), (50,), provenance=prov)
    assert prov["backends"] == {quantiles.PERCENTILE: "cpu"}
