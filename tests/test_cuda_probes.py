"""Shared device helpers bitwise against their host twins through the parity probes.

runtime/half.cuh's d2h_torch (float64 -> float16 through float32, as torch casts) bitwise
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
    not (gpu.available() and torch.cuda.is_available()) or not hasattr(_native, "gpu_probe"),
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
    _native.gpu_probe("hf_d2h", xd.device.index, stream, xd, out, x.size)
    got = out.cpu().numpy().view(np.uint16)
    assert np.array_equal(got, want.view(np.uint16))
    i = 4  # DOUBLE: torch's two roundings give 1.0, numpy's one gives 1 + 2^-10
    assert got[i] == np.float16(1.0).view(np.uint16)
    assert np.float16(DOUBLE).view(np.uint16) != got[i]


def _hypot_pairs(dt, bits):
    nan = np.array(bits, dtype=np.uint32 if dt == np.float32 else np.uint64).view(dt)
    special = [dt(0.0), dt(-3.5), dt(np.inf), dt(-np.inf), dt(1e-30), *nan]
    return np.array([(a, b) for a in special for b in special], dtype=dt)


# Payload NaNs of both signs, quiet and signalling: x86 arithmetic would keep the operand, the
# host's hypot returns the default; infinity wins over NaN (kernels/math/tests_exact.rs pins it).
@GPU
@pytest.mark.parametrize(
    ("kernel", "dt", "bits", "nan", "inf"),
    [("hy_f32", np.float32, [0x7FC00001, 0xFF800001, 0x7FA00000], 0x7FC00000, 0x7F800000),
     ("hy_f64", np.float64, [0x7FF8000000000001, 0xFFF0000000000001], 0x7FF8000000000000,
      0x7FF0000000000000)],
)  # fmt: skip
def test_hypot_gives_the_hosts_nan_and_inf_bytes(kernel, dt, bits, nan, inf) -> None:
    pairs = _hypot_pairs(dt, bits)
    x = torch.from_numpy(pairs.reshape(-1)).cuda()
    out = torch.empty(len(pairs), dtype=x.dtype, device="cuda")
    gpu.init()
    stream = torch.cuda.current_stream().cuda_stream
    _native.gpu_probe(kernel, x.device.index, stream, x, out, len(pairs))
    got = out.cpu().numpy().view(np.uint32 if dt == np.float32 else np.uint64)
    for (a, b), g in zip(pairs, got, strict=True):
        if np.isinf(a) or np.isinf(b):
            assert g == inf, (a, b, hex(g))
        elif np.isnan(a) or np.isnan(b):
            assert g == nan, (a, b, hex(g))
        else:  # finite pairs are tests_exact's; here only that no NaN appears
            assert not np.isnan(np.array([g], got.dtype).view(dt)[0]), (a, b)
