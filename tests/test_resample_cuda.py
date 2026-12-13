"""``resample:grid`` on CUDA: the Resample stage's kernels called as a function, bitwise the host
owner (``resample_into``), the bound the stage's own CUDA test claims. The GPU-free tests cover the
plan's refusals and the table; the GPU tests run the goldens' grids, dtypes, interpolations, the
batch fold, and planted violations (wrong axis order, an off-by-one grid) that must differ."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
from _device_parity import assert_bitwise, seed_specials  # noqa: E402
from spectramr_io import coverage, dispatch, gpu, resample_ops  # noqa: E402
from test_resample_ops import GRID_CASES, _kw, _x  # noqa: E402

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
DEVICE_CASES = [c for c in GRID_CASES if int(c["kind"]) == 0]
DTYPES = [torch.float32, torch.float64, torch.int8, torch.uint8, torch.int16, torch.int32,
          torch.int64]  # fmt: skip


def _grid(size, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0)):
    return [*map(float, size), *origin, *spacing, 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]


def _both(x, **kw):
    host = dispatch.op("resample:grid", x, **kw)
    dev = dispatch.op("resample:grid", x.cuda(), **kw)
    return dev, host


def test_the_table_has_a_cuda_entry_and_the_ceiling_fell_by_one():
    assert coverage.TENSOR_OPS["resample:grid"]["cuda"] is resample_ops.resample_grid_cuda
    assert "resample:grid" not in coverage.MISSING_CUDA and coverage.CEILING == 2
    assert coverage.violations() == []


def test_a_grad_input_and_a_cpu_tensor_raise_before_any_launch():
    kw = dict(src_grid=_grid((4, 4, 4)), dst_grid=_grid((4, 4, 4)), frame=(0, 0))
    with pytest.raises(ValueError, match="requires grad"):
        resample_ops.resample_grid_cuda(torch.zeros(1, 4, 4, 4, requires_grad=True), **kw)
    with pytest.raises(NotImplementedError, match="CUDA tensor"):
        resample_ops.resample_grid_cuda(torch.zeros(1, 4, 4, 4), **kw)


@pytest.mark.skipif(not hasattr(nat, "gpu_resample_grid_workspace"), reason="no cuda build")
class TestPlan:
    """The shape and refusal checks run before any device is touched."""

    s, d = _grid((4, 5, 6)), _grid((2, 3, 7))

    def ws(self, xs=(1, 4, 5, 6), os=(1, 2, 3, 7), interp="linear", dtype="float32", **kw):
        return nat.gpu_resample_grid_workspace(xs, os, self.s, self.d, interp, dtype, **kw)

    def test_workspace_grows_with_bspline_only(self):
        assert self.ws(interp="linear") == self.ws(interp="nearest") < self.ws(interp="bspline")

    @pytest.mark.parametrize("xs, os", [
        ((1, 5, 4, 6), (1, 2, 3, 7)), ((1, 4, 5, 6), (1, 3, 2, 7)),
        ((1, 4, 5, 6), (2, 2, 3, 7)), ((2, 4, 5, 6), (1, 2, 3, 7)),
    ])  # fmt: skip
    def test_a_shape_that_is_not_the_grids_raises(self, xs, os):
        with pytest.raises(ValueError, match="must be"):
            self.ws(xs, os)

    @pytest.mark.parametrize("kw, match", [
        (dict(chain=1), "affine chain"), (dict(default=1.0), r"\+0"), (dict(default=-0.0), r"\+0"),
        (dict(interp="lanczos"), "lanczos"), (dict(dtype="uint16"), "uint16"),
        (dict(dtype="float16"), "float16"), (dict(dtype="complex64"), "complex64"),
    ])  # fmt: skip
    def test_what_the_kernels_lack_raises_by_name(self, kw, match):
        with pytest.raises((ValueError, NotImplementedError, TypeError), match=match):
            self.ws(**kw)


@needs_cuda
@pytest.mark.parametrize("c", DEVICE_CASES, ids=lambda c: f"i{int(c['interp'])}-{c['x'].dtype}")
def test_the_goldens_grids_are_bitwise_the_host(c):
    x = torch.from_numpy(_x(c))
    dev, host = _both(x, **_kw(c))
    assert dev.is_cuda and dev.shape == host.shape
    assert_bitwise(dev, host, "golden")
    assert_bitwise(dev, c["out"], "owner golden")


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interp", ["nearest", "linear", "bspline"])
def test_every_dtype_and_interpolation_is_bitwise_the_host(dtype, interp):
    g = torch.Generator().manual_seed(7)
    x = (torch.rand((2, 9, 7, 5), generator=g) * 50 - 10).to(dtype)
    kw = dict(src_grid=_grid((9, 7, 5), (0.5, -1.0, 2.0), (0.9, 1.35, 2.0)),
              dst_grid=_grid((12, 6, 4), (-0.5, 0.25, 1.0), (0.7, 1.6, 2.5)),
              interpolation=interp)  # fmt: skip
    dev, host = _both(x, **kw)
    assert_bitwise(dev, host, f"{dtype} {interp}")


@needs_cuda
def test_float_specials_move_as_the_host_moves_them():
    g = torch.Generator().manual_seed(1)
    x = torch.rand((1, 9, 7, 5), generator=g) * 50
    seed_specials(x)
    kw = dict(src_grid=_grid((9, 7, 5)), dst_grid=_grid((11, 8, 6), spacing=(0.8, 0.9, 0.8)))
    for interp in ("nearest", "linear"):
        dev, host = _both(x, interpolation=interp, **kw)
        assert_bitwise(dev, host, interp)


@needs_cuda
def test_the_batch_folds_into_the_channels_and_equals_per_item_results():
    x = torch.randn(3, 2, 9, 7, 5)
    kw = dict(src_grid=_grid((9, 7, 5)), dst_grid=_grid((6, 8, 5), spacing=(1.4, 0.9, 1.0)))
    dev, host = _both(x, **kw)
    assert dev.shape == (3, 2, 6, 8, 5)
    assert_bitwise(dev, host, "batch")
    for b in range(3):
        assert_bitwise(dev[b], dispatch.op("resample:grid", x[b], **kw), f"item {b}")


@needs_cuda
def test_provenance_names_the_backend_and_a_noncontiguous_input_is_the_same_values():
    x = torch.randn(2, 9, 7, 5)
    kw = dict(src_grid=_grid((9, 7, 5)), dst_grid=_grid((5, 5, 5), spacing=(1.8, 1.4, 1.0)))
    prov: dict = {}
    dev = dispatch.op("resample:grid", x.cuda(), provenance=prov, **kw)
    assert prov == {"backends": {"resample:grid": "cuda"}}
    wide = torch.randn(2, 9, 7, 10).cuda()[..., ::2]
    flat = dispatch.op("resample:grid", wide.contiguous(), **kw)
    assert_bitwise(dispatch.op("resample:grid", wide, **kw), flat)
    assert dev.device.type == "cuda"


@needs_cuda
def test_planted_wrong_axis_order_is_refused_or_differs():
    x = torch.randn(1, 9, 7, 5)
    kw = dict(src_grid=_grid((9, 7, 5)), dst_grid=_grid((6, 6, 5)))
    # A tensor with its axes swapped against src_grid: a shape error, never a silent read.
    with pytest.raises(ValueError, match="must be"):
        dispatch.op("resample:grid", x.transpose(1, 2).contiguous().cuda(), **kw)
    # The grid's spacing in the wrong axis order resamples elsewhere: the output differs.
    bad = {**kw, "dst_grid": _grid((6, 6, 5), spacing=(1.0, 2.0, 1.0))}
    good = {**kw, "dst_grid": _grid((6, 6, 5), spacing=(2.0, 1.0, 1.0))}
    with pytest.raises(AssertionError):
        assert_bitwise(dispatch.op("resample:grid", x.cuda(), **bad),
                       dispatch.op("resample:grid", x, **good))  # fmt: skip


@needs_cuda
def test_planted_off_by_one_grid_differs_from_the_host():
    x = torch.randn(1, 9, 7, 5)
    kw = dict(src_grid=_grid((9, 7, 5)), interpolation="linear")
    on = _grid((6, 6, 5), origin=(1.0, 0.5, 0.0), spacing=(1.3, 1.0, 1.0))
    off = _grid((6, 6, 5), origin=(2.0, 0.5, 0.0), spacing=(1.3, 1.0, 1.0))
    assert_bitwise(dispatch.op("resample:grid", x.cuda(), dst_grid=on, **kw),
                   dispatch.op("resample:grid", x, dst_grid=on, **kw))  # fmt: skip
    with pytest.raises(AssertionError):
        assert_bitwise(dispatch.op("resample:grid", x.cuda(), dst_grid=off, **kw),
                       dispatch.op("resample:grid", x, dst_grid=on, **kw))  # fmt: skip
    short = _grid((5, 6, 5), origin=(1.0, 0.5, 0.0), spacing=(1.3, 1.0, 1.0))
    with pytest.raises(AssertionError):
        assert_bitwise(dispatch.op("resample:grid", x.cuda(), dst_grid=short, **kw),
                       dispatch.op("resample:grid", x, dst_grid=on, **kw))  # fmt: skip


@needs_cuda
def test_a_chain_and_a_default_raise_instead_of_being_dropped():
    x = torch.randn(1, 9, 7, 5).cuda()
    kw = dict(src_grid=_grid((9, 7, 5)), dst_grid=_grid((9, 7, 5)))
    with pytest.raises(NotImplementedError, match="affine chain"):
        dispatch.op("resample:grid", x, chain=[[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]], **kw)
    with pytest.raises(NotImplementedError, match=r"\+0"):
        dispatch.op("resample:grid", x, default=3.0, **kw)
