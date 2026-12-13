"""The status fold's two severities. A negative code is a warning the host emits while it carries
on: the device leaves the item as the host does and the check warns the host's exact
``RuntimeWarning`` text once per call, without raising. A positive code is an error and still
raises. A clean batch emits nothing, and nothing here waits for the device inside a call."""

from __future__ import annotations

import warnings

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

CONSTANT = 'Rescaling image "input" not possible because all the intensity values are the same'
EMPTY = 'Rescaling image "input" not possible because the mask to compute the statistics is empty'
RESCALE = {"percentiles": (0.5, 99.5), "out_min_max": (0, 1), "in_min_max": None}


def _batch(seed=0):
    """Three items: item 0 constant, items 1 and 2 varied, and a mask that is empty on item 2."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((3, 1, 9, 8, 5), generator=g) * 3 + 1
    x[0] = 0.25
    m = torch.rand((3, 1, 9, 8, 5), generator=g) > 0.4
    m[2] = False
    return x, m


def _host(x, m, masked):
    """The host stage per item: its outputs, its warnings' (category, text), its options."""
    st = T.RescaleIntensity(masking_method="brain" if masked else None, **RESCALE)
    out = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for k in range(x.shape[0]):
            s = T.Subject(input=T.ScalarImage(tensor=x[k].clone()),
                          brain=T.LabelMap(tensor=m[k].to(torch.int16)), file_id=f"f{k}")  # fmt: skip
            out.append(st(s)["input"].data.numpy())
    return np.stack(out), [(w.category, str(w.message)) for w in seen], st._plane_options()


def _caught(fn):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn()
    return out, [(w.category, str(w.message)) for w in seen]


def _drain():
    """Leave no record behind for the next test."""
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            gpu.check()
        except ValueError:
            pass


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


@GPU
@pytest.mark.parametrize("masked", [False, True])
def test_a_warning_code_warns_the_hosts_text_and_keeps_the_batch(masked) -> None:
    _drain()
    x, m = _batch()
    host, host_warned, opts = _host(x, m, masked)
    batch = {"input": x.cuda()} | ({"input.mask": m.cuda()} if masked else {})
    res = gpu_stage.stage("RescaleIntensity", batch, opts, image="input")
    want = [-2, 0, -1] if masked else [-2, 0, 0]
    assert res.status.cpu().tolist() == want
    _, dev_warned = _caught(res.check)  # does not raise
    assert dev_warned == list(dict.fromkeys(host_warned)), (dev_warned, host_warned)
    assert {t for _, t in dev_warned} == ({CONSTANT, EMPTY} if masked else {CONSTANT})
    np.testing.assert_array_equal(_bits(res["input"].cpu().numpy()), _bits(host))
    _, again = _caught(gpu.check)  # DeviceBatch.check consumed this call's record
    assert again == []


@GPU
def test_the_deferred_check_warns_once_and_then_nothing() -> None:
    _drain()
    x, m = _batch()
    _, _, opts = _host(x, m, False)
    res = gpu_stage.stage("RescaleIntensity", {"input": x.cuda()}, opts, image="input")
    torch.cuda.synchronize()
    _, first = _caught(lambda: gpu.check(block=False))
    assert first == [(RuntimeWarning, CONSTANT)]
    _, second = _caught(gpu.check)
    assert second == []
    assert torch.equal(res["input"][0], x[0].cuda())
    xt = x.cuda()  # gpu.transform folds the same code, its items named "item k"
    gpu.transform("RescaleIntensity", xt, opts | {"masked": False})
    _, third = _caught(gpu.check)
    assert third == [(RuntimeWarning, CONSTANT)]


@GPU
def test_an_error_code_still_raises_and_a_warning_does_not_mask_it() -> None:
    _drain()
    x = torch.full((2, 1, 8, 8, 4), 0.25, device="cuda")
    x[1] = torch.arange(256, device="cuda", dtype=torch.float32).view(1, 8, 8, 4)
    zopts = {"masked": False, "include": None, "exclude": None}
    gpu.transform("RescaleIntensity", x, RESCALE | {"masked": False})  # warns on item 0
    gpu.transform("ZNormalization", x, zopts)  # raises on item 0
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Standard deviation is 0"):
            gpu.check()
    assert [(w.category, str(w.message)) for w in seen] == [(RuntimeWarning, CONSTANT)]
    r = gpu_stage.stage("ZNormalization", {"input": x}, zopts, image="input")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Standard deviation is 0"):
            r.check()


@GPU
@pytest.mark.parametrize("masked", [False, True])
def test_a_clean_batch_emits_nothing(masked) -> None:
    _drain()
    x, m = _batch(seed=3)
    x[0] = x[1]
    m[2] = m[1]
    _, host_warned, opts = _host(x, m, masked)
    assert host_warned == []
    batch = {"input": x.cuda()} | ({"input.mask": m.cuda()} if masked else {})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = gpu_stage.stage("RescaleIntensity", batch, opts, image="input")
        assert res.status.cpu().tolist() == [0, 0, 0]
        res.check()
        gpu.check()


@GPU
def test_a_warning_call_never_syncs_the_host() -> None:
    _drain()
    x, m = _batch()
    _, _, opts = _host(x, m, True)
    batch = {"input": x.cuda(), "input.mask": m.cuda()}
    gpu_stage.stage("RescaleIntensity", batch, opts, image="input")  # warm
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        gpu_stage.stage("RescaleIntensity", batch, opts, image="input")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    _drain()
