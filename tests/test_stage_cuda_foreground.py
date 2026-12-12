"""The CUDA `ForegroundMaskExtractor`: bitwise the host stage on each item, for every source dtype
the host lifts (exact radix selection of torch's 0.99 quantile over the positive magnitudes)."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128, torch.uint8,
          torch.uint16, torch.int16, torch.int32, torch.float16]  # fmt: skip


def _shell(options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "ForegroundMaskExtractor"

        def _plane_options(self):
            return dict(options)

    return Shell()


def _x(dtype, shape=(B, 2, 11, 9, 5)):
    g = torch.Generator().manual_seed(7)
    if not (dtype.is_floating_point or dtype.is_complex):
        lo = 0 if dtype in (torch.uint8, torch.uint16) else -40
        return torch.randint(lo, 60, shape, generator=g, dtype=torch.int32).to(dtype)
    x = torch.randn(shape, generator=g, dtype=torch.float64) * 3
    x.view(-1)[:6] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0, 1e-30])
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    x = x.to(dtype)
    x[1] = 0  # an item with no positive value: an all-zero mask
    if x.shape[0] > 2:
        x[2, 0].view(-1)[:30] = x[2, 0].view(-1)[30]  # ties at the quantile
    return x


def _host(stage, x, key):
    out = []
    for k in range(x.shape[0]):
        s = stage(T.Subject(input=T.ScalarImage(tensor=x[k].clone()), file_id=f"f{k}"))
        out.append(s[key].data)
    return torch.stack(out)


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threshold", [0.0, 0.1, 0.5])
def test_foreground_mask_is_bitwise_the_host(dtype, threshold) -> None:
    opts = {"source_image": "input", "mask_name": "fg", "threshold": threshold}
    x = _x(dtype)
    host = _host(_shell(opts), x, "fg")
    dev = gpu_stage.stage("ForegroundMaskExtractor", {"input": x.cuda()}, opts, image="input")
    got = dev["fg"]
    got = (got["data"] if isinstance(got, dict) else got).cpu()
    assert (got.shape, got.dtype) == (host.shape, host.dtype)
    assert_bitwise(got, host, "fg")
    assert torch.equal(dev["input"].cpu().view(torch.uint8), x.view(torch.uint8))


@GPU
def test_foreground_mask_of_a_large_item_is_bitwise_the_host() -> None:
    opts = {"source_image": "input", "mask_name": "fg", "threshold": 0.2}
    x = _x(torch.float32, (2, 1, 96, 80, 40))
    host = _host(_shell(opts), x, "fg")
    dev = gpu_stage.stage("ForegroundMaskExtractor", {"input": x.cuda()}, opts, image="input")
    assert_bitwise(dev["fg"].cpu(), host, "fg")


@GPU
def test_foreground_mask_keeps_an_existing_mask_and_raises_the_hosts_error() -> None:
    x = torch.rand((B, 1, 4, 4, 4), device="cuda")
    m = torch.ones_like(x)
    opts = {"source_image": "input", "mask_name": "fg", "threshold": 0.1}
    dev = gpu_stage.stage("ForegroundMaskExtractor", {"input": x, "fg": m}, opts, image="input")
    assert torch.equal(dev["fg"], m)
    opts["source_image"] = "absent"
    with pytest.raises(KeyError, match="source image 'absent' is missing"):
        gpu_stage.stage("ForegroundMaskExtractor", {"input": x}, opts, image="input")


@GPU
def test_foreground_mask_never_syncs_the_host() -> None:
    opts = {"source_image": "input", "mask_name": "fg", "threshold": 0.1}
    x = _x(torch.float32).cuda()
    first = gpu_stage.stage("ForegroundMaskExtractor", {"input": x}, opts, image="input")["fg"]
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = gpu_stage.stage("ForegroundMaskExtractor", {"input": x}, opts, image="input")["fg"]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(first, again, "fg")
