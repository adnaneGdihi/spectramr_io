"""The CUDA coil stages (lane L9e): bitwise the host stage on each item, non-finite and
subnormal inputs included.

`AcquiredNoisePower` reads k-space-domain images only, which a Python subject cannot carry, so
its reference is the host stage's own math (`noise_power_ref`, the `parity` build).
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
IDS = [f"s{k}" for k in range(B)]


def _c(shape, seed, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    x = torch.complex(torch.randn(shape, generator=g, dtype=torch.float64),
                      torch.randn(shape, generator=g, dtype=torch.float64))  # fmt: skip
    return x.to(dtype)


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view({1: torch.uint8, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _kspace(c, dtype, seed, gap):
    x = _c((B, c, 9, 8, 1), seed, dtype)
    x[:, :, :, ::gap] = 0
    x[0, 0, 0, 1] = complex(float("nan"), 0.0)  # NaN sums are not > 0
    x[1, 1, 2, 1] = complex(float("inf"), 1.0)
    x[1, 0, 3, 3] = complex(float("-inf"), 0.0)
    x[2, :, 4, 1] = 0
    x[2, 0, 4, 1] = complex(1e-45 if dtype == torch.complex64 else 5e-324, 0.0)  # subnormal
    x[2, :, 5, 1] = 0
    x[2, 1, 5, 1] = complex(-0.0, -0.0)
    return x


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_acquired_noise_power_is_bitwise_the_host(dtype) -> None:
    e = {"_a": _kspace(2, dtype, 1, 3), "_b": _kspace(5, dtype, 2, 2)}
    opts = {"keys": ["_a", "_b"], "into": "noise_power"}
    batch = {k: v.cuda() for k, v in e.items()} | {"file_id": list(IDS)}
    dev = gpu_stage.stage("AcquiredNoisePower", batch, opts).check()
    want = torch.tensor(
        [[nat.noise_power_ref(e[k][i].numpy()) for k in opts["keys"]] for i in range(B)],
        dtype=torch.float32,
    )
    got = dev["noise_power"].cpu()
    assert got.shape == (B, 2) and got.dtype == torch.float32
    assert torch.equal(_bits(got), _bits(want)), (got, want)
    for k in e:
        assert dev[k] is batch[k]


@GPU
def test_acquired_noise_power_refuses_as_the_host() -> None:
    x = _c((B, 2, 4, 4, 1), 0, torch.complex64).cuda()
    with pytest.raises(ValueError, match="already holds"):
        gpu_stage.stage("AcquiredNoisePower", {"_a": x, "noise_power": x},
                        {"keys": ["_a"], "into": "noise_power"})  # fmt: skip
    with pytest.raises(ValueError, match="must be complex k-space"):
        gpu_stage.stage("AcquiredNoisePower", {"_a": x.real.contiguous()},
                        {"keys": ["_a"], "into": "noise_power"})  # fmt: skip
