"""The coil-map and window ops through ``dispatch.op``: the host entries are the public functions'
own code (bitwise), the table has the rows S4-C owns, and the CUDA entries agree with the host."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import coverage, csm, csm_calibrated, dispatch, gpu, window

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")


def kspace(shape=(2, 4, 48, 40), seed=0):
    g = torch.Generator().manual_seed(seed)
    re, im = (torch.randn(shape, generator=g) for _ in range(2))
    base = torch.complex(re, im)
    fall = 1 + torch.arange(shape[-1], dtype=torch.float32)  # a smooth, non-degenerate spectrum
    return (base / fall).to(torch.complex64)


def test_the_rows_of_s4c_are_in_the_table():
    ops = coverage.TENSOR_OPS
    for name in ("coils:power_iter", "coils:calibrated_maps", "coils:espirit", "window:extract",
                 "window:weight", "window:accumulate", "window:finish"):  # fmt: skip
        assert "cpu" in ops[name], name
    assert "coils:noise_fit" not in ops and "noise_fit" in ops  # one owner of the noise fit
    assert "cuda" in ops["coils:espirit"] and "coils:espirit" not in coverage.MISSING_CUDA
    assert coverage.CEILING <= 3  # a ratchet: later S4 rows only lower it
    assert coverage.violations() == []


@pytest.mark.parametrize("shape", [(2, 4, 32, 24), (1, 3, 16, 16, 3)])
def test_power_iter_op_is_the_public_function(shape):
    k = kspace(shape)
    prov: dict = {}
    got = dispatch.op(
        "coils:power_iter", k, kernel_size=5, num_iter=4, seed=3, provenance=prov
    )  # fmt: skip
    want = csm.estimate_csm_power_iter(k, shape[1], 5, 4, 3)
    assert torch.equal(got, want) and prov == {"backends": {"coils:power_iter": "cpu"}}
    ref = csm.estimate_csm_power_iter(k.numpy(), shape[1], 5, 4, 3)
    assert np.array_equal(got.numpy(), ref)
    assert csm.power_iter_maps(k, shape[1], 5, 4, 3).backend == "cpu"


@pytest.mark.parametrize("method", ["power_iter", "rss", "espirit"])
@pytest.mark.parametrize("log_scaled", [False, True])
def test_calibrated_op_is_the_public_function(method, log_scaled):
    k = kspace()
    made = csm_calibrated.calibrated_maps(k, log_scaled=log_scaled, method=method, acs_size=24)
    ref = csm_calibrated.estimate_smaps_calibrated(
        k.numpy(), log_scaled=log_scaled, method=method, acs_size=24
    )
    assert made.backend == "cpu" and isinstance(made.maps, torch.Tensor)
    assert np.array_equal(made.maps.numpy(), ref)
    req = csm_calibrated._request(method, log_scaled, None, 1e-8, None, {"acs_size": 24})
    name = "coils:espirit" if method == "espirit" else "coils:calibrated_maps"
    assert torch.equal(dispatch.op(name, k, req=req), made.maps)


def test_the_file_and_pinn_methods_do_not_dispatch(tmp_path):
    k = kspace()
    path = str(tmp_path / "m.npy")
    np.save(path, kspace().numpy())
    assert csm_calibrated.calibrated_maps(k, log_scaled=False, method="file", maps_path=path)
    with pytest.raises(NotImplementedError, match="autograd"):
        csm_calibrated.calibrated_maps(k, log_scaled=False, method="pinn")


def test_unsupported_devices_raise_naming_the_op():
    meta = torch.empty(1, 4, 8, 8, dtype=torch.complex64, device="meta")
    with pytest.raises(NotImplementedError, match="coils:power_iter: no meta backend"):
        csm.estimate_csm_power_iter(meta, 4)
    with pytest.raises(NotImplementedError, match="coils:calibrated_maps: no meta backend"):
        csm_calibrated.estimate_smaps_calibrated(meta, log_scaled=False)
    with pytest.raises(NotImplementedError, match="coils:espirit: no meta backend"):
        csm_calibrated.estimate_smaps_calibrated(meta, log_scaled=False, method="espirit")
    with pytest.raises(NotImplementedError, match="window:extract: no meta backend"):
        window.extract(torch.empty(1, 1, 8, 8, device="meta"), (4, 4), 0.25)


ROI = [(2, 3, 11, 9), (4, 4), 0.25], [(1, 2, 7, 8, 9), (4, 4, 4), 0.5]


@pytest.mark.parametrize("shape,roi,overlap", ROI)
def test_window_ops_are_the_public_functions(shape, roi, overlap):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(shape, generator=g)
    prov: dict = {}
    b, c, size = shape[0], shape[1], list(shape[2:])
    n = window.plan(size, roi, overlap)["windows"]
    kw = {"b": b, "c": c, "size": size, "roi": list(roi), "overlap": overlap, "first": 0, "count": n}
    got = dispatch.op("window:extract", x, provenance=prov, **kw)
    assert torch.equal(got, window.extract(x, roi, overlap))
    assert prov == {"backends": {"window:extract": "cpu"}}
    w = dispatch.op("window:weight", device="cpu", where="cpu", roi=list(roi), mode="gaussian")
    assert torch.equal(w, window.weight(roi))
    acc = torch.zeros(shape)
    window.accumulate(acc, got, w, roi, overlap, 0)
    acc2 = torch.zeros(shape)
    geo = (b, c, size, list(roi), overlap, 0, n)
    dispatch.op("window:accumulate", acc2, got, w, geo=geo)
    assert torch.equal(acc, acc2)
    done = window.finish(acc, w, roi, overlap)
    assert done is acc and done.shape == x.shape
    rec: dict = {}
    out = window.sliding_window_inference(
        x, roi, lambda p: p * 1.0, 2, overlap, record=rec
    ) if len(roi) == 3 else window.sliding_window_inference_2d(
        x, roi, lambda p: p * 1.0, overlap, record=rec
    )  # fmt: skip
    assert rec["backend"] == "cpu" and torch.allclose(out, x, atol=1e-5)


def test_the_window_and_csm_ops_refuse_a_tensor_that_requires_grad():
    acc = torch.zeros(1, 1, 4, 4, requires_grad=True)
    with pytest.raises(ValueError, match="requires grad"):
        window.finish(acc, torch.ones(4, 4), (4, 4), 0.25)


@needs_cuda
def test_cuda_entries_match_the_host_and_espirit_runs_on_the_device():
    k = kspace((1, 4, 32, 32))
    prov: dict = {}
    got = dispatch.op(
        "coils:power_iter", k.cuda(), kernel_size=6, num_iter=10, seed=0, provenance=prov
    )  # fmt: skip
    assert prov["backends"]["coils:power_iter"] == "cuda" and got.is_cuda
    host = csm.estimate_csm_power_iter(k, 4, 6, 10, 0)
    assert (got.cpu() - host).abs().max() / host.abs().max() < 1e-3
    made = csm_calibrated.calibrated_maps(k.cuda(), log_scaled=False, acs_size=24)
    assert made.backend == "cuda" and made.maps.is_cuda
    esp = csm_calibrated.calibrated_maps(k.cuda(), log_scaled=False, method="espirit", acs_size=16)
    assert esp.backend == "cuda" and esp.maps.is_cuda


@needs_cuda
def test_cuda_window_ops_match_the_host_bitwise():
    x = torch.randn(2, 3, 11, 9, generator=torch.Generator().manual_seed(2))
    assert torch.equal(window.extract(x.cuda(), (4, 4), 0.25).cpu(), window.extract(x, (4, 4), 0.25))
    rec: dict = {}
    got = window.sliding_window_inference_2d(x.cuda(), (4, 4), lambda p: p * 1.0, record=rec)
    assert rec["backend"] == "cuda" and got.is_cuda
    assert torch.allclose(got.cpu(), x, atol=1e-5)


@needs_cuda
def test_the_device_start_is_one_copy_per_stream():
    k = kspace((1, 4, 16, 16)).cuda()
    csm._DEVICE_STARTS.clear()
    csm.estimate_csm_power_iter(k, 4, 3, 2, 0)
    other = torch.cuda.Stream()
    with torch.cuda.stream(other):
        csm.estimate_csm_power_iter(k, 4, 3, 2, 0)
    assert len(csm._DEVICE_STARTS) == 2


def test_the_cuda_entries_hold_the_workspace_until_the_launch(monkeypatch):
    """A workspace freed before the launch is handed to the start upload, which the kernels then
    overwrite (rel ~2 against the host on V100/P100); CPU stand-ins for the device calls."""
    import weakref

    from spectramr_io import _native, coil_entries

    made, alive, empty = [], [], torch.empty

    def tracked(*a, **kw):
        t = empty(*a, **kw)
        if kw.get("dtype") is torch.uint8:
            made.append(weakref.ref(t))
        return t

    def launch(*args):
        alive.append(made.pop()() is not None)  # this call's workspace

    monkeypatch.setattr(torch, "empty", tracked)
    monkeypatch.setattr(gpu, "init", lambda: None)
    monkeypatch.setattr(coil_entries, "_complex64", lambda k, what: None)
    for name, fake in [("gpu_csm_power_workspace", lambda *a: 4096),
                       ("gpu_csm_calibrated_workspace", lambda *a: 4096),
                       ("gpu_csm_power_iter", launch), ("gpu_csm_calibrated", launch)]:  # fmt: skip
        monkeypatch.setattr(_native, name, fake, raising=False)
    k = kspace((1, 4, 8, 8))
    csm._cuda(k, 3, 2, 0, (0, 0))
    req = csm_calibrated._Request("power_iter", False, 4, 3, 0.02, None, None, 1e-8, None)
    coil_entries.calibrated_cuda(k, req=req, frame=(0, 0))
    assert alive == [True, True]
