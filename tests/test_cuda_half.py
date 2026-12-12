"""runtime/half.cuh's d2h_torch (float64 -> float16 through float32, as torch casts) bitwise
against the host's F16::from_f64 (`cast_into` float64 -> float16), over ties, the subnormal and
overflow boundaries, infinities and NaN payloads, plus one value that rounds differently twice
than once, which pins the torch (two roundings) rule and not numpy's single one."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import _native, gpu  # noqa: E402

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()) or not hasattr(_native, "gpu_half_d2h"),
    reason="needs a CUDA device and a parity build",
)

# 1 + 2^-11 + 2^-40: one rounding goes up to 1 + 2^-10; via float32 it is 1 + 2^-11, a tie that
# rounds to even, 1.0.
DOUBLE = 1.0 + 2.0**-11 + 2.0**-40


def _values():
    g = np.random.default_rng(5)
    v = [0.0, -0.0, 1.0, -1.0, DOUBLE, -DOUBLE, 65504.0, 65519.99, 65520.0, 2.0**-14, 2.0**-24,
         2.0**-25, 2.0**-25 * 1.5, 3 * 2.0**-26, 2.0**-14 - 2.0**-25, 1e-30, 1e30, float("inf"),
         -float("inf"), float("nan")]  # fmt: skip
    nan = np.array([0x7FF8000000000001, 0xFFF0000000000001, 0x7FF4000000000000],
                   dtype=np.uint64).view(np.float64)  # fmt: skip
    ties = (np.arange(1, 2049, dtype=np.float64) + 0.5) * 2.0**-10
    rand = g.standard_normal(4096) * np.exp(g.uniform(-30, 12, 4096))
    return np.concatenate([np.array(v), nan, ties, rand])


@GPU
def test_d2h_torch_is_the_hosts_from_f64() -> None:
    x = _values()
    want = np.zeros(x.shape, np.float16)
    nat.cast_into(x, want)
    xd = torch.from_numpy(x).cuda()
    out = torch.empty(x.shape, dtype=torch.int16, device="cuda")
    gpu.init()
    stream = torch.cuda.current_stream().cuda_stream
    _native.gpu_half_d2h(xd.device.index, stream, xd.data_ptr(), out.data_ptr(), x.size)
    got = out.cpu().numpy().view(np.uint16)
    assert np.array_equal(got, want.view(np.uint16))
    i = 4  # DOUBLE: torch's two roundings give 1.0, numpy's one gives 1 + 2^-10
    assert got[i] == np.float16(1.0).view(np.uint16)
    assert np.float16(DOUBLE).view(np.uint16) != got[i]
