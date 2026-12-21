"""The CUDA ``coils:unit_rss`` and ``coils:mix`` against the host ops on random data.

Bound: bitwise. On finite data every output element equals the host's (``unit_coil_rss_into``,
``coil_mix_into`` of the native build) bit for bit; with NaN and inf planted, the unit RSS is still
bitwise (both sides write the canonical NaN) and the mixing has NaN at the same elements. The
device path enqueues on torch's current stream and never synchronises the host.
"""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
from spectramr_io import coil_ops, gpu

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
DTYPES = [torch.complex64, torch.complex128, torch.float32, torch.float64]
RSS_CASES = [((20, 9, 7), 0), ((2, 17, 5, 3), 1), ((3, 4, 33), 2), ((1, 1, 1), 0), ((2, 40, 3), 1)]
MIX_CASES = [
    (1, 1, 1, (4,)),
    (2, 5, 3, (6, 7)),
    (3, 17, 20, (5,)),
    (2, 8, 8, (33, 2)),
    (4, 3, 0, (2,)),
    (2, 7, 7, (11,)),  # the last k on the per-element kernel (TILED_FROM_K = 8)
    (2, 32, 33, (9, 5)),  # three float and five double row tiles, the last one partial
]


def rand(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def bits(t):
    t = torch.view_as_real(t) if t.is_complex() else t
    return t.contiguous().view(torch.int64 if t.dtype == torch.float64 else torch.int32)


def mdtype(dtype):
    return torch.complex128 if dtype in (torch.float64, torch.complex128) else torch.complex64


def mix_inputs(dtype, pre, c, k, post, per_slice, seed=0):
    x = rand((pre, c if dtype.is_complex else 2 * c, *post), dtype, seed)
    m = rand((pre, k, c) if per_slice else (k, c), mdtype(dtype), seed + 1)
    return m, x


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("shape", "axis"), RSS_CASES)
def test_unit_rss_is_the_host_op_bit_for_bit(dtype, shape, axis):
    maps = rand(shape, dtype)
    want = coil_ops.unit_coil_rss(maps, axis, 1e-6)
    prov: dict = {}
    got = coil_ops.unit_coil_rss(maps.cuda(), axis, 1e-6, provenance=prov)
    assert got.is_cuda and got.dtype == dtype and prov["backends"][coil_ops.UNIT_RSS] == "cuda"
    assert torch.equal(bits(got.cpu()), bits(want))


@pytest.mark.parametrize("dtype", DTYPES)
def test_unit_rss_with_nan_inf_and_zeros_is_bitwise(dtype):
    maps = rand((3, 18, 6, 5), dtype)
    flat = maps.view(-1)
    flat[::7] = float("nan")
    flat[3::11] = float("inf")
    flat[5::13] = 0
    maps[:, :, 0, 0] = 0  # an all-zero coil column: m / sqrt(eps)
    want = coil_ops.unit_coil_rss(maps, 1, 0.0 if dtype.is_complex else 1e-8)
    got = coil_ops.unit_coil_rss(maps.cuda(), 1, 0.0 if dtype.is_complex else 1e-8)
    assert torch.equal(bits(got.cpu()), bits(want))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize(("pre", "c", "k", "post"), MIX_CASES)
def test_mix_is_the_host_op_bit_for_bit(dtype, per_slice, pre, c, k, post):
    m, x = mix_inputs(dtype, pre, c, k, post, per_slice)
    want = coil_ops.coil_mix(m, x)
    got = coil_ops.coil_mix(m.cuda(), x.cuda())
    assert got.shape == want.shape and got.dtype == dtype
    assert torch.equal(bits(got.cpu()), bits(want))


def test_mix_puts_nan_where_the_host_does():
    m, x = mix_inputs(torch.complex64, 2, 6, 4, (5, 3), True)
    x.view(-1)[::9] = complex(float("nan"), 0.0)
    m[1, 2, 3] = complex(float("inf"), 1.0)
    want, got = coil_ops.coil_mix(m, x), coil_ops.coil_mix(m.cuda(), x.cuda()).cpu()
    wr, gr = torch.view_as_real(want), torch.view_as_real(got)
    assert torch.equal(wr.isnan(), gr.isnan())
    fin = ~wr.isnan()
    assert torch.equal(bits(wr[fin]), bits(gr[fin]))


def test_the_device_path_never_synchronises():
    maps = rand((2, 20, 64, 48), torch.complex64).cuda()
    m, x = (t.cuda() for t in mix_inputs(torch.complex64, 2, 20, 8, (64, 48), False))
    coil_ops.unit_coil_rss(maps, 1), coil_ops.coil_mix(m, x)  # warm: init, NVRTC, allocator
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        coil_ops.unit_coil_rss(maps, 1)
        coil_ops.coil_mix(m, x)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_the_kernels_run_on_the_current_stream():
    maps = rand((2, 12, 40, 32), torch.complex64)
    m, x = mix_inputs(torch.complex64, 2, 12, 5, (40, 32), False)
    want_r, want_m = coil_ops.unit_coil_rss(maps, 1), coil_ops.coil_mix(m, x)
    dm, dx, dmaps = m.cuda(), x.cuda(), maps.cuda()
    coil_ops.unit_coil_rss(dmaps, 1)
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(int(2e8))
        late_maps, late_x = dmaps * 1, dx * 1  # written on `side` after the spin
        got_r, got_m = coil_ops.unit_coil_rss(late_maps, 1), coil_ops.coil_mix(dm, late_x)
    side.synchronize()
    assert torch.equal(got_r.cpu(), want_r) and torch.equal(got_m.cpu(), want_m)


def test_the_host_returns_before_the_gpu_finishes():
    maps = rand((4, 16, 128, 96), torch.complex64).cuda()
    out = coil_ops.unit_coil_rss(maps, 1)
    torch.cuda.synchronize()
    torch.cuda._sleep(int(5e8))
    t0 = time.perf_counter()
    for _ in range(4):
        out = coil_ops.unit_coil_rss(maps, 1)
    host_ms = (time.perf_counter() - t0) * 1e3
    done = torch.cuda.Event()
    done.record()
    assert not done.query(), "the enqueue waited for the queued spin"
    torch.cuda.synchronize()
    print(f"coils:unit_rss host enqueue {host_ms:.3f} ms for 4 calls")
    assert out.is_cuda


def test_device_refusals():
    x = rand((2, 3, 4), torch.complex64).cuda()
    with pytest.raises(TypeError, match="m must be torch.complex64"):
        coil_ops.coil_mix(rand((2, 3), torch.complex128).cuda(), x)
    with pytest.raises(ValueError, match="mixes devices"):
        coil_ops.coil_mix(rand((2, 3), torch.complex64), x)
    with pytest.raises(ValueError, match="threads is a host knob"):
        coil_ops.unit_coil_rss(x, threads=2)
    with pytest.raises(TypeError, match="maps must be"):
        coil_ops.unit_coil_rss(torch.zeros(2, 3, dtype=torch.float16, device="cuda"))
