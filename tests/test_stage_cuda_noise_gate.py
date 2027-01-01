"""The CUDA `NoiseGateTransform`: bitwise the host stage on each item (exact radix select)."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import (  # noqa: F401
    assert_bitwise,
    assert_close,
    assert_nan_bytes,
    seed_specials,
)

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _shell(options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "NoiseGateTransform"

        def _plane_options(self):
            return dict(options)

    return Shell()


def _x(dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if not dtype.is_floating_point:
        lo = 0 if dtype == torch.uint8 else -50
        return torch.randint(lo, 60, (B, 1, 9, 7, 5), generator=g, dtype=dtype)
    x = torch.randn((B, 1, 9, 7, 5), generator=g, dtype=torch.float64).to(dtype)
    x.view(-1)[:8] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0,
                                   1e-45, -1e-40, 2.0], dtype=dtype)  # fmt: skip
    seed_specials(x)
    x[1].view(-1)[:20] = 0.25  # ties at the floor
    return x


def _bits(t):
    return t.contiguous().view({4: torch.int32, 8: torch.int64}[t.element_size()])


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.uint8, torch.int16,
                                   torch.int64])  # fmt: skip
@pytest.mark.parametrize("pct", [0.0, 37.5, 99.9, 100.0])
@pytest.mark.parametrize("value", [0.0, -1.5])
def test_noise_gate_is_bitwise_the_host(dtype, pct, value) -> None:
    opts = {"keys": ["input", "target"], "threshold_percentile": pct, "mask_value": value}
    x = _x(dtype, 1)
    stage = _shell(opts)
    host = torch.stack([stage(T.Subject(input=T.ScalarImage(tensor=x[k].clone())))["input"].data
                        for k in range(B)])  # fmt: skip
    dev = gpu_stage.stage("NoiseGateTransform", {"input": x.cuda()}, opts, image="input")
    got = dev["input"].cpu()
    assert (got.shape, got.dtype) == (host.shape, host.dtype)
    assert_bitwise(got, host, "input")


@GPU
def test_noise_gate_raises_the_hosts_errors() -> None:
    x = torch.rand((B, 1, 4, 4, 4), device="cuda")
    opts = {"keys": ["input", "absent"], "threshold_percentile": 50.0, "mask_value": 0.0}
    with pytest.raises(KeyError, match="gates 'absent', which the subject lacks"):
        gpu_stage.stage("NoiseGateTransform", {"input": x}, opts, image="input")
    opts["keys"] = ["input"]
    with pytest.raises(TypeError, match="defined on real data"):
        gpu_stage.stage("NoiseGateTransform", {"input": x.to(torch.complex64)}, opts,
                        image="input")
