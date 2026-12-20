"""``coil_ops.unit_coil_rss`` and ``coil_ops.coil_mix`` on CPU: the dispatched op is the host binding,
the shapes and dtypes the bindings refuse are refused before any work, and gradients are refused."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
from spectramr_io import _native, coil_ops, coverage


def rand(shape, dtype, seed=0):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64])
@pytest.mark.parametrize(("shape", "axis"), [((20, 9, 7), 0), ((2, 17, 5, 3), 1), ((3, 4, 33), 2)])
def test_unit_rss_is_the_host_binding(dtype, shape, axis):
    maps = rand(shape, dtype)
    want = torch.empty_like(maps)
    _native.unit_coil_rss_into(maps.numpy(), want.numpy(), axis, 1e-6)
    prov: dict = {}
    got = coil_ops.unit_coil_rss(maps, axis, 1e-6, provenance=prov)
    assert torch.equal(got, want) and prov == {"backends": {coil_ops.UNIT_RSS: "cpu"}}


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64])
@pytest.mark.parametrize("per_slice", [False, True])
def test_mix_is_the_host_binding(dtype, per_slice):
    c, k, pre = 5, 3, 2
    x = rand((pre, c if dtype.is_complex else 2 * c, 6, 7), dtype)
    mdt = torch.complex128 if dtype in (torch.float64, torch.complex128) else torch.complex64
    m = rand((pre, k, c) if per_slice else (k, c), mdt, seed=1)
    want = torch.empty((pre, k if dtype.is_complex else 2 * k, 6, 7), dtype=dtype)
    _native.coil_mix_into(m.numpy(), x.numpy(), want.numpy())
    assert torch.equal(coil_ops.coil_mix(m, x), want)


def test_a_non_contiguous_input_is_made_contiguous_not_misread():
    maps = rand((4, 6, 5), torch.complex64).transpose(1, 2)
    assert torch.equal(
        coil_ops.unit_coil_rss(maps, 0), coil_ops.unit_coil_rss(maps.contiguous(), 0)
    )


def test_refusals():
    x = rand((2, 3, 4), torch.complex64)
    with pytest.raises(TypeError, match="m must be torch.complex64"):
        coil_ops.coil_mix(rand((2, 3), torch.complex128), x)
    with pytest.raises(ValueError, match=r"m must be \(K, 3\)"):
        coil_ops.coil_mix(rand((2, 4), torch.complex64), x)
    with pytest.raises(ValueError, match="even channel count"):
        coil_ops.coil_mix(rand((2, 3), torch.complex64), rand((2, 3, 4), torch.float32))
    with pytest.raises(TypeError, match="maps must be"):
        coil_ops.unit_coil_rss(torch.zeros(2, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="more than 3 dims"):
        coil_ops.unit_coil_rss(x, 3)
    with pytest.raises(ValueError, match="requires grad"):
        coil_ops.unit_coil_rss(rand((2, 3), torch.float32).requires_grad_())


def test_both_ops_have_a_cpu_and_a_cuda_row():
    for name in (coil_ops.UNIT_RSS, coil_ops.MIX):
        assert {"cpu", "cuda"} <= set(coverage.TENSOR_OPS[name])
    assert coverage.violations() == []
