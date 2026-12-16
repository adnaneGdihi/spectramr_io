"""Differential and planted-violation tests for spectramr_io (run: make -C native test)."""

import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

CHUNK = 16 * 1024  # mirrors kernels::math::CHUNK; the ragged sizes below straddle it


def _z(shape, seed=0):
    r = np.random.default_rng(seed)
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)).astype(np.complex64)


def _abs(x):
    out = np.empty(x.shape, np.float32)
    native.complex_abs_into(x, out)
    return out


@pytest.mark.parametrize(
    "shape", [(0,), (1,), (37,), (CHUNK * 2 + 37,), (3, 5, 129), (2, 8, 64, 65)]
)
def test_complex_abs_matches_numpy_and_torch(shape):
    x = _z(shape)
    got = _abs(x)
    np.testing.assert_allclose(got, np.abs(x), rtol=1e-6, atol=0)
    np.testing.assert_array_equal(got, torch.from_numpy(x).abs().numpy())


def test_complex_abs_into_fills_the_callers_buffer_without_copying():
    x = _z((4, CHUNK + 5))
    buf = torch.empty(x.shape, dtype=torch.float32)  # torch owns the memory, Rust fills it
    ptr = buf.data_ptr()
    native.complex_abs_into(x, buf.numpy())
    assert buf.data_ptr() == ptr
    np.testing.assert_allclose(buf.numpy(), np.abs(x), rtol=1e-6, atol=0)


# Planted violations: each rejected shape must raise, never degrade to a copy or a default.
def test_non_contiguous_input_raises():
    with pytest.raises(ValueError, match="C-contiguous"):
        native.complex_abs_into(_z((8, 8))[:, ::2], np.zeros((8, 4), dtype=np.float32))


def test_non_contiguous_output_raises():
    out = np.zeros((8, 16), dtype=np.float32)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        native.complex_abs_into(_z((8, 8)), out)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        native.complex_abs_into(_z((8, 8)), np.zeros((8, 9), dtype=np.float32))


@pytest.mark.parametrize("dtype", [np.complex128, np.float32])
def test_wrong_input_dtype_raises(dtype):
    with pytest.raises(TypeError):
        native.complex_abs_into(np.zeros((4, 4), dtype=dtype), np.zeros((4, 4), np.float32))


def test_resizing_an_initialised_pool_raises_instead_of_keeping_the_old_size():
    _abs(_z((8,)))  # the first parallel call initialises the global pool
    with pytest.raises(RuntimeError, match="already initialised"):
        native.set_num_threads(3)


def test_cpu_features_lists_a_baseline_last():
    feats = native.cpu_features()
    assert feats[-1] == "baseline" and native.num_threads() >= 1


@pytest.mark.parametrize("order", ["fortran", "transposed"])
def test_fortran_ordered_arrays_raise_instead_of_being_read_in_memory_order(order):
    x = (np.arange(54) + 1j * np.arange(54)[::-1]).astype(np.complex64).reshape(6, 9)
    bad = np.asfortranarray(x) if order == "fortran" else x.T
    with pytest.raises(ValueError, match="C-contiguous"):
        native.complex_abs_into(bad, np.zeros(bad.shape, dtype=np.float32))
    out = np.zeros(bad.shape, dtype=np.float32, order="F")
    with pytest.raises(ValueError, match="C-contiguous"):
        native.complex_abs_into(np.ascontiguousarray(bad), out)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.png_encode(np.asfortranarray(np.arange(12, dtype=np.uint8).reshape(3, 4)))
    with pytest.raises(ValueError, match="C-contiguous"):
        native.masks.poisson_disc(np.asfortranarray(np.ones((8, 6), dtype=bool)), 1.0, 1, 1)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.masks.poisson_disc_into(
            np.ones((8, 6), dtype=bool), 1.0, np.zeros((2, 8, 6), dtype=bool, order="F"), 1
        )
