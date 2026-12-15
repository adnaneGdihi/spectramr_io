"""``resample:area`` (``F.interpolate(mode="area")``, adaptive average pooling) on CPU and CUDA.

The host kernel is bitwise torch's CPU result, except where every output extent is 1 (torch calls
``mean`` there, whose reduction order differs: allclose). The device kernel is bitwise the host's.
CUDA tests skip without a GPU.
"""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
F = torch.nn.functional
from _device_parity import assert_bitwise  # noqa: E402
from spectramr_io import coverage, dispatch, resample_area, resample_interpolate  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

#: (batch, channels, input spatial, output spatial): fractional and integer ratios, 1-D to 3-D.
CASES = [
    ((2, 3), (9, 11), (4, 5)),
    ((1, 2), (10, 10), (3, 7)),
    ((2, 1), (17, 23), (16, 11)),
    ((1, 1), (6, 7, 9), (4, 3, 5)),
    ((2, 2), (12, 8, 10), (6, 4, 5)),
    ((1, 3), (7, 9, 5), (2, 2, 2)),
    ((2, 2), (13,), (5,)),
    ((1, 1), (8, 6), (8, 6)),
    ((1, 1), (5, 4), (9, 7)),
    ((1, 2), (8, 8), (1, 4)),
]
IDS = [f"{'x'.join(map(str, a))}-{'x'.join(map(str, b))}" for _, a, b in CASES]
DTYPES = [torch.float32, torch.float64]


def _x(lead, sp, dtype, device="cpu"):
    g = torch.Generator().manual_seed(7)
    return torch.randn(*lead, *sp, generator=g, dtype=torch.float64).to(dtype).to(device)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lead,sp,size", CASES, ids=IDS)
def test_host_area_is_torchs_bits(lead, sp, size, dtype):
    x = _x(lead, sp, dtype)
    want = F.interpolate(x, size=size, mode="area")
    got = dispatch.op("resample:area", x, size=size)
    assert got.dtype == dtype and got.shape == want.shape
    assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_global_pool_matches_torchs_mean_to_rounding(dtype):
    x = _x((2, 3), (6, 7, 9), dtype)
    got = resample_area(x, size=(1, 1, 1))
    want = F.interpolate(x, size=(1, 1, 1), mode="area")
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_threads_do_not_move_a_bit_and_the_input_is_untouched():
    x = _x((3, 4), (21, 19), torch.float32)
    keep = x.clone()
    one = resample_area(x, size=(7, 5), threads=1)
    assert torch.equal(one, resample_area(x, size=(7, 5), threads=5))
    assert torch.equal(x, keep)


def test_a_non_contiguous_input_is_read_in_logical_order():
    x = _x((1, 2), (10, 12), torch.float32).transpose(2, 3)
    assert torch.equal(resample_area(x, size=(5, 3)), F.interpolate(x, size=(5, 3), mode="area"))


def test_resample_interpolate_area_is_the_same_op():
    x = _x((2, 2), (9, 11), torch.float32)
    want = F.interpolate(x, size=(4, 5), mode="area")
    assert torch.equal(resample_interpolate(x, size=(4, 5), mode="area"), want)
    assert torch.equal(
        dispatch.op("resample:interpolate", x, size=(4, 5), mode="area"),
        resample_area(x, size=(4, 5)),
    )


def test_the_area_op_has_both_paths_and_adds_no_missing_cuda_row():
    assert {"cpu", "cuda"} <= set(coverage.TENSOR_OPS["resample:area"])
    assert "resample:area" not in coverage.MISSING_CUDA
    assert coverage.violations() == []


def test_refusals_name_the_op():
    x = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="resample:area.*positive"):
        resample_area(x, size=(0, 2))
    with pytest.raises(ValueError, match="resample:area: size must hold 2"):
        resample_area(x, size=(2,))
    with pytest.raises(ValueError, match="resample:area wants"):
        resample_area(torch.zeros(4, 4), size=(2, 2))
    with pytest.raises(TypeError, match="resample:area takes float32 or float64"):
        resample_area(torch.zeros(1, 1, 4, 4, dtype=torch.int16), size=(2, 2))
    with pytest.raises(ValueError, match="resample:area.*requires grad"):
        resample_area(torch.zeros(1, 1, 4, 4, requires_grad=True), size=(2, 2))


def test_an_unsupported_device_raises_naming_the_op():
    with pytest.raises(NotImplementedError, match="resample:area: no meta backend"):
        resample_area(torch.zeros(1, 1, 4, 4, device="meta"), size=(2, 2))


def test_a_cuda_tensor_on_a_build_without_the_backend_raises_by_name(monkeypatch):
    from spectramr_io import gpu

    monkeypatch.setattr(dispatch, "device_of", lambda *t, **k: torch.device("cuda", 0))
    monkeypatch.setattr(gpu, "available", lambda: False)
    with pytest.raises(NotImplementedError, match="resample:area: the tensors are on CUDA"):
        resample_area(torch.zeros(1, 1, 4, 4), size=(2, 2))


# ---- CUDA (a GPU node) ---------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lead,sp,size", CASES, ids=IDS)
def test_cuda_area_is_the_hosts_bits(lead, sp, size, dtype):
    x = _x(lead, sp, dtype)
    prov: dict = {}
    got = dispatch.op("resample:area", x.cuda(), size=size, provenance=prov)
    assert prov["backends"]["resample:area"] == "cuda" and got.is_cuda and got.dtype == dtype
    assert torch.equal(got.cpu(), resample_area(x, size=size))


@needs_cuda
def test_cuda_area_agrees_with_torchs_cuda_kernel_to_rounding():
    x = _x((2, 3), (13, 17, 11), torch.float32, "cuda")
    got = resample_area(x, size=(5, 6, 4))
    want = F.interpolate(x, size=(5, 6, 4), mode="area")
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@needs_cuda
def test_cuda_area_follows_the_current_stream_and_a_strided_input():
    x = _x((2, 2), (16, 18), torch.float32, "cuda").transpose(2, 3)
    want = resample_area(x.cpu(), size=(7, 5))
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        got = resample_area(x, size=(7, 5))
    s.synchronize()
    assert torch.equal(got.cpu(), want)


@needs_cuda
def test_cuda_nan_is_the_canonical_nan_and_stays_in_its_window():
    x = torch.ones(1, 1, 4, 4)
    x[0, 0, 0, 0] = float("nan")
    got = resample_area(x.cuda(), size=(2, 2)).cpu()
    assert_bitwise(got, resample_area(x, size=(2, 2)), "area")  # NaN != NaN under torch.equal
    assert got.isnan().tolist() == [[[[True, False], [False, False]]]]


@needs_cuda
def test_cuda_refusals_name_the_op():
    with pytest.raises(TypeError, match="resample:area takes float32 or float64"):
        resample_area(torch.zeros(1, 1, 4, 4, dtype=torch.float16, device="cuda"), size=(2, 2))
