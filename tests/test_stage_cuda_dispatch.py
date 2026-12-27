"""The CUDA stage dispatcher and its status record: backend choice, refusals, no device waits."""

from __future__ import annotations

import contextlib
import re

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import dispatch, gpu

torch = pytest.importorskip("torch")
from _stage_cuda_kspace import _kspace

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage


@GPU
def test_a_single_output_transform_is_the_degenerate_stage_and_takes_2d_images():
    x = torch.rand((2, 1, 24, 20), device="cuda") + 0.05
    items = {"coefficients": [0.1] * 10, "order": 2, "invert": False}
    dev = gpu_stage.stage("BiasField", {"input": x}, items)
    ref = gpu.transform("BiasField", x.unsqueeze(-1).contiguous(), items).squeeze(-1)
    assert dev.status is None and torch.equal(dev["input"], ref)


@GPU
def test_dispatch_picks_the_backend_and_refuses_a_cuda_batch_without_a_cuda_path(monkeypatch):
    prov: dict = {}
    x = _kspace((1, 2, 8, 8, 1), torch.complex64, 1)
    out = dispatch.apply(
        "AcquiredMeasurement",
        {"kspace": x.cuda(), "file_id": ["a"]},
        {"phase_encode_axis": -1},
        provenance=prov,
    )
    assert out["mask"].is_cuda and prov["backends"]["AcquiredMeasurement"] == "cuda"
    # Every host stage is ported, so drop one op's CUDA entry to exercise the refusal.
    ops = gpu_stage.stage_ops()
    gone = next(n for n in ops if n != "AcquiredMeasurement")
    monkeypatch.setattr(gpu_stage, "stage_ops", lambda: [n for n in ops if n != gone])
    with pytest.raises(NotImplementedError, match=f"{re.escape(gone)} has no CUDA path"):
        dispatch.apply(gone, {"input": x.cuda()}, {})
    monkeypatch.undo()
    seen = []
    dispatch.apply(
        "AcquiredMeasurement",
        {"kspace": x},
        {},
        host=lambda b: seen.append(b) or b,
        provenance=prov,
    )
    assert seen and prov["backends"]["AcquiredMeasurement"] == "cpu"


@GPU
def test_the_stages_never_wait_for_the_device():
    x = _kspace((2, 2, 8, 16, 2), torch.complex64, 4, holes=False)
    opts = {
        "acceleration": 4.0,
        "center_fraction": 0.08,
        "mode": "independent",
        "seed": 1,
        "pattern": "cartesian_1d",
    }
    batch = {"input": x.cuda(), "kspace": x.cuda(), "file_id": ["a", "b"]}
    for name, o in [
        ("AcquiredMeasurement", {"phase_encode_axis": -1}),
        ("ComplementaryRepMasking", opts),
    ]:
        gpu_stage.stage(name, batch, o)  # compile and warm outside the guard
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            gpu_stage.stage(name, batch, o)
        finally:
            torch.cuda.set_sync_debug_mode("default")


@GPU
def test_the_device_status_record_raises_op_item_and_reason_from_gpu_check():
    from spectramr_io import gpu_status

    for _ in range(4):  # start clean
        with contextlib.suppress(ValueError):
            gpu.check()
    x = _kspace((3, 2, 8, 8, 1), torch.complex64, 6)
    x[2] = 0
    batch = {"kspace": x.cuda(), "file_id": ["a", "b", "c"]}
    with pytest.raises(ValueError) as blocking:  # the text both checks must give
        gpu_stage.stage("AcquiredMeasurement", batch, {"phase_encode_axis": -1}).check()
    assert "c" in str(blocking.value)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    early = None
    try:
        gpu_stage.stage("AcquiredMeasurement", batch, {"phase_encode_axis": -1})
        gpu.check(block=False)  # never waits: raises only once the copy has landed
    except ValueError as exc:
        early = exc
    finally:
        torch.cuda.set_sync_debug_mode("default")
    want = "^" + re.escape(str(blocking.value)) + "$"
    if early is None:
        with pytest.raises(ValueError, match=want):
            gpu.check()
    else:
        assert re.search(want, str(early))
    gpu.check()  # a raised record is cleared
    ranges = [r[:2] for r in gpu_status.reasons("ComplementaryRepMasking")]
    assert ranges == [(c, c) for c in range(1, 11)]  # rep.rs ACS_FILLS .. LineFault::Block (10)
    with pytest.raises(ValueError, match="status code 11 is in none"):
        gpu_status.reason("ComplementaryRepMasking", 11)


@GPU
def test_a_host_affine_is_uploaded_only_when_read_and_without_waiting(monkeypatch):
    import numpy as np

    affine = np.stack([np.diag([0.7, 1.3, 2.0, 1.0]), np.eye(4)])
    x = torch.rand((2, 1, 16, 12, 1), device="cuda") + 0.05
    batch = {"input": {"data": x, "affine": affine}, "file_id": ["a", "b"]}
    uploads = []
    to = torch.Tensor.to

    def spy(t, *args, **kw):
        if t.device.type == "cpu" and t.shape == (2, 4, 4):
            uploads.append(bool(kw.get("non_blocking")) and t.is_pinned())
        return to(t, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "to", spy)
    out = gpu_stage.stage(
        "BiasField", batch, {"coefficients": [0.1] * 10, "order": 2, "invert": False}
    )
    assert not uploads and out["input"]["affine"] is affine
    out = gpu_stage.stage("KSpaceTruncation", batch, {"size": [8, 6], "kspace_dataset": False})
    assert uploads == [True]
    want = affine.copy()
    want[:, :, :2] *= 2.0  # 16 / 8 and 12 / 6
    got = out["input"]["affine"].cpu().numpy()
    assert np.array_equal(got[:, :3], want[:, :3])
