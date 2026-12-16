"""``kernels/interp/bilinear.rs`` against ``F.interpolate(mode="bilinear" | "nearest")`` live on
this CPU (bitwise on torch's AVX2/AVX-512 kernels; skipped where torch runs its ``DEFAULT``
build, which does not fuse). Sizes on both sides of torch's ``Ho + Wo <= 128`` kernel switch,
up and down, non-integer ratios, both ``align_corners``, float32 and float64, ``inf``/NaN."""

from __future__ import annotations

import numpy as np
import pytest
from _device_parity import canonical_nans

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
F = torch.nn.functional
pytestmark = pytest.mark.skipif(
    torch.backends.cpu.get_cpu_capability() == "DEFAULT", reason="torch's unfused DEFAULT kernel"
)

SIZES = [(9, 9, 14, 23), (100, 100, 33, 47), (37, 37, 29, 101), (50, 50, 150, 200), (8, 21, 8, 130)]


def _torch(x, size, mode, ac):
    return F.interpolate(torch.from_numpy(x), size=size, mode=mode, align_corners=ac).numpy()


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("h, w, ho, wo", SIZES)
def test_bilinear_is_bitwise_torchs(h, w, ho, wo, dtype, ac, threads):
    x = (np.random.default_rng(h * w + ho).standard_normal((3, 1, h, w)) * 50).astype(dtype)
    out = np.empty((3, 1, ho, wo), dtype)
    native.interpolate_bilinear_into(x, out, align_corners=ac, threads=threads)
    np.testing.assert_array_equal(
        out.view(np.uint8), _torch(x, (ho, wo), "bilinear", ac).view(np.uint8)
    )


@pytest.mark.parametrize("ho, wo", [(5, 4), (40, 120), (6, 9), (6, 140)])
def test_inf_and_nan_spread_as_torchs(ho, wo):
    x = np.random.default_rng(0).standard_normal((1, 1, 6, 6)).astype(np.float32)
    x[0, 0, 5, 5], x[0, 0, 2, 3] = np.inf, np.nan
    out = np.empty((1, 1, ho, wo), np.float32)
    native.interpolate_bilinear_into(x, out)
    want = canonical_nans(_torch(x, (ho, wo), "bilinear", False))
    np.testing.assert_array_equal(out.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("h, w, ho, wo", [*SIZES, (7, 7, 14, 14), (300, 300, 77, 64)])
def test_nearest_taps_are_torchs(h, w, ho, wo, double):
    dtype = np.float64 if double else np.float32
    ramp = np.arange(h * w, dtype=dtype).reshape(1, 1, h, w)
    want = _torch(ramp, (ho, wo), "nearest", None)[0, 0].astype(np.int64)
    small = ho + wo <= 128
    ty = native.interpolate_nearest_taps(h, ho, small, double)
    tx = native.interpolate_nearest_taps(w, wo, small, double)
    np.testing.assert_array_equal(np.add.outer(np.asarray(ty) * w, tx), want)


def test_zero_sizes_and_shapes_raise():
    with pytest.raises(RuntimeError, match="sizes should be greater than 0"):
        native.interpolate_bilinear_into(
            np.zeros((1, 1, 0, 3), np.float32), np.empty((1, 1, 2, 2), np.float32)
        )
    with pytest.raises(ValueError, match="one-channel"):
        native.interpolate_bilinear_into(
            np.zeros((1, 2, 3, 3), np.float32), np.empty((1, 2, 4, 4), np.float32)
        )
    with pytest.raises(TypeError, match="float32 or float64"):
        native.interpolate_bilinear_into(
            np.zeros((1, 1, 3, 3), np.int16), np.empty((1, 1, 4, 4), np.int16)
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_output_overlapping_the_input_raises(dtype):
    # np.frombuffer gets past rust-numpy's borrow tracker; the binding's own check refuses it.
    flat = np.zeros(32, dtype)
    x = flat[:16].reshape(1, 1, 4, 4)
    out = np.frombuffer(flat.data, dtype=dtype)[8:24].reshape(1, 1, 4, 4)
    with pytest.raises(ValueError, match="overlap"):
        native.interpolate_bilinear_into(x, out, False)
