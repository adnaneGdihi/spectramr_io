"""The CUDA `KeptMeasurementCheck`: host-held checks raise the host's messages up front; the
calibration-window check comes back as a status that `.check()` raises with the host's text."""

from __future__ import annotations

import re

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise, seed_specials  # noqa: E402
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B, C, H, W, D = 3, 4, 16, 12, 2


def _shell():
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "KeptMeasurementCheck"

        def _plane_options(self):
            return {}

    return Shell()


def _batch(mask_dtype=torch.float32, holes=(None, None, None)):
    g = torch.Generator().manual_seed(0)
    y = torch.randn((B, C, H, W, D), generator=g, dtype=torch.float32).to(torch.complex64)
    maps = torch.randn((B, C, H, W, D), generator=g, dtype=torch.float32).to(torch.complex64)
    mask = torch.ones((B, C, H, W, D), dtype=torch.float32)
    for k, hole in enumerate(holes):
        if hole is not None:
            mask[k].view(-1)[hole] = 0.0
    return {"measured_kspace": y, "mask": mask.to(mask_dtype), "sensitivity_complex": maps}


def _host(batch, meta):
    stage, out = _shell(), []
    for k in range(B):
        entries = {n: T.ScalarImage(tensor=v[k].clone()) for n, v in batch.items()}
        try:
            stage(T.Subject(**entries, **meta[k]))
            out.append(None)
        except Exception as e:  # noqa: BLE001
            out.append((type(e), str(e)))
    return out


def _meta(acs=(8, 8, 8), **extra):
    return [{"measurement_grid": [H, W], "coil_maps_calibration": f"acs_size={a};kernel=6",
             "file_id": f"f{k}", **extra} for k, a in enumerate(acs)]  # fmt: skip


def _device(batch, meta):
    dev = gpu_stage.stage("KeptMeasurementCheck", {k: v.cuda() for k, v in batch.items()}, {},
                          image="measured_kspace", meta=meta)  # fmt: skip
    dev.check()


def _same(batch, meta):
    host = _host(batch, meta)
    first = next((h for h in host if h is not None), None)
    if first is None:
        _device(batch, meta)
        return
    with pytest.raises(first[0]) as got:
        _device(batch, meta)
    assert str(got.value).endswith(first[1].strip("'\""))


# A hole inside the centred 8x8 window of item 1 (row 8, col 6), and one outside it (row 0).
INSIDE = ((0 * H + 8) * W + 6) * D
OUTSIDE = 0


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.uint8, torch.int16,
                                   torch.int64, torch.complex64, torch.complex128])  # fmt: skip
@pytest.mark.parametrize("holes", [(None, None, None), (OUTSIDE, None, None),
                                   (None, INSIDE, None), (None, None, slice(0, None))])  # fmt: skip
def test_window_check_is_the_hosts(dtype, holes) -> None:
    _same(_batch(dtype, holes), _meta())


@GPU
@pytest.mark.parametrize("acs", [(0, 0, 0), (-3, 4, 99), (1, 1, 1), (17, 16, 12)])
def test_window_sizes_and_empty_windows(acs) -> None:
    _same(_batch(holes=(None, INSIDE, INSIDE)), _meta(acs))


@GPU
def test_host_held_checks_raise_the_hosts_messages() -> None:
    _same(_batch(), _meta(kspace_log_scaled=True))
    meta = _meta()
    meta[2]["measurement_grid"] = [H, W + 1]
    _same(_batch(), meta)
    meta = _meta()
    meta[0]["coil_maps_calibration"] = "kernel=6"
    with pytest.raises(KeyError, match=re.escape("acs_size")):
        _device(_batch(), meta)
    _same(_batch(torch.bool), _meta((0, 0, 0)))
    with pytest.raises(TypeError, match="a bool mask"):
        _device(_batch(torch.bool), _meta())


@GPU
def test_the_deferred_check_gives_the_blocking_text() -> None:
    """The status record carries the item's aux, so `gpu.check()` formats the stage's own message
    (window size and kept percent), not a generic reason."""
    import contextlib

    for _ in range(4):
        with contextlib.suppress(ValueError):
            gpu.check()
    batch, meta = _batch(holes=(None, INSIDE, None)), _meta()
    with pytest.raises(ValueError) as blocking:
        _device(batch, meta)
    gpu_stage.stage("KeptMeasurementCheck", {k: v.cuda() for k, v in batch.items()}, {},
                    image="measured_kspace", meta=meta)  # fmt: skip
    with pytest.raises(ValueError) as deferred:
        gpu.check()
    assert str(deferred.value) == str(blocking.value)
    assert "f1" in str(blocking.value)


@GPU
def test_a_passing_batch_comes_back_bitwise_the_hosts() -> None:
    """The stage writes nothing: every entry, special values included, is the host's."""
    batch, meta = _batch(holes=(OUTSIDE, None, None)), _meta()
    batch["measured_kspace"] = seed_specials(batch["measured_kspace"])
    stage, host = _shell(), []
    for k in range(B):
        entries = {n: T.ScalarImage(tensor=v[k].clone()) for n, v in batch.items()}
        s = stage(T.Subject(**entries, **meta[k]))
        host.append({n: s[n].data for n in batch})
    dev = gpu_stage.stage("KeptMeasurementCheck", {k: v.cuda() for k, v in batch.items()}, {},
                          image="measured_kspace", meta=meta).check()  # fmt: skip
    for n in batch:
        got = dev[n]["data"] if isinstance(dev[n], dict) else dev[n]
        assert_bitwise(got.cpu(), torch.stack([h[n] for h in host]), n)
