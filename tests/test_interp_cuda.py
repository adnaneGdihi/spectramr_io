"""``resample:interpolate`` and ``resample:grid_sample`` on CUDA: the ``interp.cu`` kernels, bitwise
the host owners (``interpolate_*_into``, ``grid_sample_into``), which are bitwise torch's AVX2/AVX-512
CPU kernels. The GPU-free tests cover the table and the refusals that run before any launch; the GPU
tests run every mode, dtype and padding against the host, special lanes and NaN grids, the goldens,
the batch, a side stream, the host-sync check and planted violations that must differ."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise, seed_specials
from spectramr_io import coverage, dispatch, gpu, resample_ops
from test_resample_ops import GOLD, SIZES, _gs_case, _rand

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
INTERP, GS = "resample:interpolate", "resample:grid_sample"


_KERNEL = {
    INTERP: resample_ops.resample_interpolate_cuda,
    GS: resample_ops.resample_grid_sample_cuda,
}


def _both(name, *ts, **kw):
    """The host op and the ``interp.cu`` kernel entry (dispatch now runs torch's kernels)."""
    host = dispatch.op(name, *ts, **kw)
    frame = dispatch.frame(torch.device("cuda"))
    dev = _KERNEL[name](*(t.cuda() for t in ts), frame=frame, **kw)
    assert dev.is_cuda
    return dev, host


# ---- GPU-free -------------------------------------------------------------------------------


def test_both_ops_name_their_cuda_entries_and_the_ratchet_is_empty():
    assert coverage.TENSOR_OPS[INTERP]["cuda"] is resample_ops.resample_interpolate_torch
    assert coverage.TENSOR_OPS[GS]["cuda"] is resample_ops.resample_grid_sample_torch
    assert coverage.violations() == []


def test_refusals_before_any_launch():
    f = (0, 0)
    x = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="unknown mode 'lanczos'"):
        resample_ops.resample_interpolate_cuda(x, size=(8, 8), mode="lanczos", frame=f)
    with pytest.raises(ValueError, match="requires grad"):
        resample_ops.resample_interpolate_cuda(x.requires_grad_(), size=(8, 8), frame=f)
    with pytest.raises(ValueError, match="align_corners"):
        resample_ops.resample_interpolate_cuda(x, size=(8, 8), mode="area", align_corners=True,
                                               frame=f)  # fmt: skip
    g = torch.zeros(1, 2, 2, 2, requires_grad=True)
    with pytest.raises(ValueError, match="requires grad"):
        resample_ops.resample_grid_sample_cuda(torch.zeros(1, 1, 4, 4), g, frame=f)


@pytest.mark.skipif(not hasattr(nat, "gpu_interpolate"), reason="no cuda build")
def test_the_bindings_refuse_unknown_names_before_reading_a_tensor():
    with pytest.raises(ValueError, match="unknown mode"):
        nat.gpu_interpolate(0, 0, None, None, [1, 1, 2, 2], [4, 4], "area", "float32")
    with pytest.raises(ValueError, match="padding_mode"):
        nat.gpu_grid_sample(0, 0, None, None, None, [1, 1, 2, 2], [4, 4], "reflection")
    with pytest.raises(ValueError, match="same rank"):
        nat.gpu_grid_sample(0, 0, None, None, None, [1, 1, 2], [4], "zeros")


# ---- interpolate ----------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("h, w, ho, wo", SIZES)
def test_bilinear_is_bitwise_the_host(h, w, ho, wo, dtype, ac):
    x = _rand(2, 3, h, w, dtype=dtype, seed=h + ho)
    dev, host = _both(INTERP, x, size=(ho, wo), mode="bilinear", align_corners=ac)
    assert_bitwise(dev, host, f"bilinear {dtype} {ac}")


@needs_cuda
@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("h, w, ho, wo", [*SIZES, (5, 6, 1, 1), (1, 1, 4, 7)])
def test_bicubic_is_bitwise_the_host(h, w, ho, wo, ac):
    x = _rand(2, 3, h, w, seed=w + wo)
    dev, host = _both(INTERP, x, size=(ho, wo), mode="bicubic", align_corners=ac)
    assert_bitwise(dev, host, f"bicubic {ac}")


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.uint8,
                                   torch.bool, torch.bfloat16, torch.complex64,
                                   torch.complex128])  # fmt: skip
@pytest.mark.parametrize("h, w, ho, wo", [*SIZES, (7, 7, 14, 14), (7, 7, 7, 7)])
def test_nearest_moves_every_dtype_as_the_host(h, w, ho, wo, dtype):
    x = _rand(2, 3, h, w, dtype=torch.float64, seed=h)
    x = (x > 0) if dtype == torch.bool else x.to(dtype)
    dev, host = _both(INTERP, x, size=(ho, wo), mode="nearest")
    assert dev.dtype == dtype
    assert_bitwise(dev, host, f"nearest {dtype}")


@needs_cuda
@pytest.mark.parametrize("mode", ["bilinear", "bicubic", "nearest"])
def test_special_lanes_move_as_the_host_moves_them(mode):
    x = _rand(2, 2, 17, 13)
    seed_specials(x)
    ac = None if mode == "nearest" else True
    for size in ((9, 31), (40, 60)):
        dev, host = _both(INTERP, x, size=size, mode=mode, align_corners=ac)
        assert_bitwise(dev, host, f"{mode} {size}")


@needs_cuda
def test_area_through_interpolate_is_the_area_entry():
    x = _rand(2, 2, 9, 11, dtype=torch.float64)
    dev, host = _both(INTERP, x, size=(4, 5), mode="area")
    assert_bitwise(dev, host, "area")


@needs_cuda
def test_a_noncontiguous_input_and_a_side_stream_give_the_same_bits():
    x = _rand(2, 3, 20, 40)
    _, host = _both(INTERP, x, size=(11, 17), mode="bicubic")
    wide = x.cuda().transpose(2, 3).contiguous().transpose(2, 3)
    assert not wide.is_contiguous()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        dev = resample_ops.resample_interpolate_cuda(
            wide, size=(11, 17), mode="bicubic", frame=dispatch.frame(wide.device)
        )
    torch.cuda.current_stream().wait_stream(s)
    assert_bitwise(dev, host, "side stream")


@needs_cuda
def test_neither_op_syncs_the_host():
    x = _rand(2, 3, 20, 30).cuda()
    xg, grid = (t.cuda() for t in _gs_case(2))
    dispatch.op(INTERP, x, size=(8, 9))  # the first call compiles the module
    dispatch.op(GS, xg, grid)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mode in ("bilinear", "bicubic", "nearest"):
            dispatch.op(INTERP, x, size=(8, 9), mode=mode)
        dispatch.op(GS, xg, grid, padding_mode="border", align_corners=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@needs_cuda
def test_planted_wrong_align_corners_and_wrong_dtype_differ_or_raise():
    x = _rand(1, 2, 9, 9)
    for mode in ("bilinear", "bicubic"):
        dev = dispatch.op(INTERP, x.cuda(), size=(14, 23), mode=mode, align_corners=True)
        wrong = dispatch.op(INTERP, x, size=(14, 23), mode=mode, align_corners=False)
        with pytest.raises(AssertionError):
            assert_bitwise(dev, wrong, mode)
    with pytest.raises(TypeError, match="bicubic takes float32"):
        dispatch.op(INTERP, x.double().cuda(), size=(4, 4), mode="bicubic")
    with pytest.raises(TypeError, match="bilinear takes float32 or float64"):
        dispatch.op(INTERP, x.to(torch.int16).cuda(), size=(4, 4), mode="bilinear")
    with pytest.raises(TypeError, match="bilinear takes float32 or float64"):
        dispatch.op(INTERP, x.to(torch.bfloat16).cuda(), size=(4, 4), mode="bilinear")


# ---- grid_sample ----------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("pad", ["zeros", "border"])
@pytest.mark.parametrize("ac", [False, True])
def test_grid_sample_is_bitwise_the_host(k, pad, ac):
    x, grid = _gs_case(k)
    dev, host = _both(GS, x, grid, padding_mode=pad, align_corners=ac)
    assert_bitwise(dev, host, f"{k}-D {pad} {ac}")


@needs_cuda
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("pad", ["zeros", "border"])
@pytest.mark.parametrize("ac", [False, True])
def test_nonfinite_grids_and_special_lanes_match_the_host(k, pad, ac):
    x, grid = _gs_case(k, seed=3)
    seed_specials(x)
    g = grid.view(grid.shape[0], -1, k)
    g[:, 0] = float("nan")
    g[:, 1, 0] = float("inf")
    g[:, 2, -1] = -float("inf")
    g[:, 3] = 3e9
    dev, host = _both(GS, x, grid, padding_mode=pad, align_corners=ac)
    assert_bitwise(dev, host, f"{k}-D {pad} {ac}")


def _gs_golden():
    with np.load(GOLD / "grid_sample_golden.npz") as z:
        return sorted(k.split("__", 1)[1] for k in z.files if k.startswith("out__"))


@needs_cuda
@pytest.mark.parametrize("case", _gs_golden())
def test_grid_sample_goldens_are_bitwise_on_the_device(case):
    # The host owner's NaN-grid goldens fail on AVX-512 CPUs (tests/test_grid_sample.py); the
    # device is compared with the host here and with the golden where the host matches it.
    key, pad, ac = case.split("__")
    with np.load(GOLD / "grid_sample_golden.npz") as z:
        grid = z[f"gridnan__{key}"] if pad == "zeros" else z[f"grid__{key}"]
        x, want = z[f"x__{key}"], z[f"out__{case}"]
    kw = {"padding_mode": pad, "align_corners": bool(int(ac))}
    dev, host = _both(GS, torch.from_numpy(x), torch.from_numpy(grid), **kw)
    assert_bitwise(dev, host, case)
    if host.numpy().tobytes() == want.tobytes():
        assert_bitwise(dev, want, case)


@needs_cuda
def test_planted_swapped_grid_axes_and_bad_inputs_differ_or_raise():
    x, grid = _gs_case(2)
    dev, _ = _both(GS, x, grid.flip(-1))
    with pytest.raises(AssertionError):
        assert_bitwise(dev, dispatch.op(GS, x, grid))
    with pytest.raises(TypeError, match="float32"):
        dispatch.op(GS, x.double().cuda(), grid.double().cuda())
    with pytest.raises(ValueError, match="padding_mode"):
        dispatch.op(GS, x.cuda(), grid.cuda(), padding_mode="reflection")
    with pytest.raises(ValueError, match="mixes devices"):
        dispatch.op(GS, x.cuda(), grid)
