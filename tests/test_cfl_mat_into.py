"""`read_cfl_into` and `read_mat_into`: the caller's buffer holds the allocating reader's array.

No torch and no scipy: the expected values are written here, so these run without the oracle
stack that `test_cfl.py` and `test_mat.py` need.
"""

import struct

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")


def _cfl(base, arr):
    dims = list(arr.shape) + [1] * (16 - arr.ndim)
    base.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, dims)) + "\n")
    np.asarray(arr, dtype="<c8").ravel(order="F").tofile(base.with_suffix(".cfl"))
    return str(base)


def _v5_double(name, arr):
    """A little-endian MATLAB v5 file holding one real float64 matrix."""

    def el(mi, data):
        return struct.pack("<II", mi, len(data)) + data + b"\0" * (-len(data) % 8)

    arr = np.asarray(arr, dtype="<f8")
    body = (
        el(6, struct.pack("<II", 6, 0))
        + el(5, struct.pack("<ii", *arr.shape))
        + el(1, name.encode())
        + el(9, arr.ravel(order="F").tobytes())
    )
    head = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + bytes(8) + b"\x00\x01IM"
    return head + el(14, body)


def test_read_cfl_into_fills_the_selection_in_place(tmp_path):
    arr = (np.arange(24).reshape(2, 3, 4) + 1j * np.arange(24).reshape(2, 3, 4)).astype(
        np.complex64
    )
    path = _cfl(tmp_path / "a", arr)
    want, _ = native.read_cfl(path, (1,))
    out = np.zeros(want.shape, dtype=np.complex64, order="F")
    attrs = native.read_cfl_into(path, out, (1,))
    np.testing.assert_array_equal(out, want)
    assert attrs["source_format"] == "bart_cfl"


@pytest.mark.parametrize("bad", ["dtype", "c_order", "read_only", "shape"])
def test_read_cfl_into_refuses_a_wrong_buffer(tmp_path, bad):
    arr = np.ones((2, 3), dtype=np.complex64)
    path = _cfl(tmp_path / "b", arr)
    out = np.zeros((2, 3), dtype=np.complex64, order="F")
    if bad == "dtype":
        out = out.astype(np.complex128)
    elif bad == "c_order":
        out = np.zeros((2, 3), dtype=np.complex64, order="C")
    elif bad == "read_only":
        out.flags.writeable = False
    elif bad == "shape":
        out = np.zeros((3, 2), dtype=np.complex64, order="F")
    with pytest.raises(ValueError):
        native.read_cfl_into(path, out)


def test_read_mat_into_matches_read_mat(tmp_path):
    arr = np.arange(6.0).reshape(2, 3)
    path = tmp_path / "v.mat"
    path.write_bytes(_v5_double("x", arr))
    want, _ = native.read_mat(str(path), "x")
    out = np.zeros((2, 3), dtype=np.float64, order="F")
    native.read_mat_into(str(path), out, "x")
    np.testing.assert_array_equal(out, want)
    np.testing.assert_array_equal(out, arr)


def test_read_mat_into_refuses_a_wrong_dtype(tmp_path):
    path = tmp_path / "w.mat"
    path.write_bytes(_v5_double("x", np.zeros((2, 3))))
    out = np.zeros((2, 3), dtype=np.float32, order="F")
    with pytest.raises(ValueError):
        native.read_mat_into(str(path), out, "x")
