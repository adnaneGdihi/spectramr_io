"""The device masked modes (contract (a)): the statistics over the batch entry `<image>.mask`,
bitwise the host stage with the same mask from `masking_method`; a missing or malformed mask
raises naming the key, never running unmasked."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
SHAPES = [(2, 1, 9, 8, 5), (3, 2, 33, 17, 9), (2, 1, 96, 80, 40)]


def _data(shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    x = torch.randn(shape, generator=g) * 3 + 1
    m = (torch.rand(shape, generator=g) > 0.4).to(torch.int16)
    return x, m


def _host(name, x, m, masked, **kw):
    st = getattr(T, name)(masking_method="brain" if masked else None, **kw)
    out = []
    for k in range(x.shape[0]):
        s = T.Subject(input=T.ScalarImage(tensor=x[k].clone()),
                      brain=T.LabelMap(tensor=m[k].clone()), file_id=f"f{k}")  # fmt: skip
        out.append(st(s)["input"].data.numpy())
    return np.stack(out), st._plane_options()


def _dev(name, x, m, opts, mask_dtype=torch.bool):
    batch = {"input": x.cuda(), "input.mask": m.to(mask_dtype).cuda()}
    return gpu_stage.stage(name, batch, opts, image="input")


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8])
def test_masked_znorm_is_bitwise_the_host(shape, mask_dtype) -> None:
    x, m = _data(shape)
    m[0].view(-1)[: m[0].numel() // 2] = 0  # a sparser first item
    host, opts = _host("ZNormalization", x, m, True)
    res = _dev("ZNormalization", x, m, opts, mask_dtype).check()
    dev = res["input"].cpu().numpy()
    print(f"masked znorm {shape}: {int((_bits(dev) != _bits(host)).sum())} differ")
    np.testing.assert_array_equal(_bits(dev), _bits(host))
    assert res.provenance["mask_source"] == "input.mask"


@GPU
def test_items_masked_and_not_in_one_call_follow_their_own_flag() -> None:
    x, m = _data((2, 1, 20, 18, 7))
    h0, o0 = _host("ZNormalization", x[:1], m[:1], True)
    h1, o1 = _host("ZNormalization", x[1:], m[1:], False)
    dev = _dev("ZNormalization", x, m, [o0, o1]).check()["input"].cpu().numpy()
    np.testing.assert_array_equal(_bits(dev), _bits(np.concatenate([h0, h1])))


@GPU
def test_an_empty_mask_gives_the_hosts_nan() -> None:
    x, m = _data((2, 1, 9, 8, 5))
    m[1] = 0
    host, opts = _host("ZNormalization", x, m, True)
    dev = _dev("ZNormalization", x, m, opts).check()["input"].cpu().numpy()
    assert np.isnan(host[1]).all()
    np.testing.assert_array_equal(_bits(dev), _bits(host))


@GPU
def test_a_missing_or_malformed_mask_raises_naming_the_key() -> None:
    x, m = _data((2, 1, 9, 8, 5))
    opts = {"masked": True}
    with pytest.raises(KeyError, match="input.mask"):
        gpu_stage.stage("ZNormalization", {"input": x.cuda()}, opts, image="input")
    with pytest.raises(TypeError, match="input.mask"):
        _dev("ZNormalization", x, m, opts, torch.float32)
    bad = {"input": x.cuda(), "input.mask": m[:, :, :-1].bool().cuda()}
    with pytest.raises(ValueError, match="input.mask"):
        gpu_stage.stage("ZNormalization", bad, opts, image="input")


@GPU
def test_masked_znorm_never_syncs_the_host() -> None:
    x, m = _data((3, 2, 33, 17, 9))
    _, opts = _host("ZNormalization", x[:1], m[:1], True)
    first = _dev("ZNormalization", x, m, opts)["input"]
    torch.cuda.synchronize()
    batch = {"input": x.cuda(), "input.mask": m.bool().cuda()}
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = gpu_stage.stage("ZNormalization", batch, opts, image="input")["input"]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(first.view(torch.int32), again.view(torch.int32))


RESCALES = [dict(percentiles=(0.5, 99.5)), dict(percentiles=(0, 100)),
            dict(percentiles=(2, 98), out_min_max=(-1, 1)),
            dict(percentiles=(1, 99), in_min_max=(-2.0, 3.0))]  # fmt: skip


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kw", RESCALES)
def test_masked_rescale_is_bitwise_the_host(shape, kw) -> None:
    x, m = _data(shape)
    m[0].view(-1)[: m[0].numel() // 2] = 0
    host, opts = _host("RescaleIntensity", x, m, True, **kw)
    res = _dev("RescaleIntensity", x, m, opts)
    dev = res["input"].cpu().numpy()
    print(f"masked rescale {shape} {kw}: {int((_bits(dev) != _bits(host)).sum())} differ")
    np.testing.assert_array_equal(_bits(dev), _bits(host))
    assert res.provenance["mask_source"] == "input.mask"


@GPU
def test_masked_rescale_of_an_empty_mask_or_a_nan_is_the_hosts() -> None:
    x, m = _data((3, 1, 9, 8, 5))
    m[1] = 0  # the host warns and keeps the item
    x[2].view(-1)[m[2].view(-1).nonzero()[0]] = float("nan")  # a selected NaN: NaN cut-offs
    with pytest.warns(RuntimeWarning):
        host, opts = _host("RescaleIntensity", x, m, True)
    dev = _dev("RescaleIntensity", x, m, opts)["input"].cpu().numpy()
    np.testing.assert_array_equal(_bits(dev), _bits(host))
