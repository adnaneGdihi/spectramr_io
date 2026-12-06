"""The writers' zero-copy borrow refuses arrays whose strides reach outside their memory, and the
format limits a field cannot hold (zip name length, HDF5 rank) raise instead of truncating."""

import numpy as np
import pytest
from numpy.lib.stride_tricks import as_strided

native = pytest.importorskip("spectramr_native")

WRITERS = [
    lambda p, a: native.write_npy(p / "x.npy", a),
    lambda p, a: native.write_npz(p / "x.npz", {"a": a}),
    lambda p, a: native.write_h5(p / "x.h5", {"a": a}),
    lambda p, a: native.write_nifti(p / "x.nii", a, np.eye(4)),
    lambda p, a: native.cast_output(a, "float16"),
]


def _escaping():
    base = np.zeros(16, np.float32)
    return {
        "past_the_end": as_strided(base, shape=(4, 4), strides=(64, 4)),
        "before_the_start": as_strided(base[8:], shape=(4,), strides=(-16,)),
        "wrapping": as_strided(base, shape=(3, 2), strides=(2**62, 4)),
        "of_a_view": as_strided(base[4:8], shape=(16,), strides=(4,)),
    }


@pytest.mark.parametrize("case", list(_escaping()))
@pytest.mark.parametrize("write", WRITERS)
def test_strides_outside_the_owner_raise_and_write_nothing(tmp_path, case, write):
    with pytest.raises(ValueError, match=r"outside|overflows"):
        write(tmp_path, _escaping()[case])
    assert not list(tmp_path.iterdir())


def test_in_bounds_strided_and_broadcast_views_are_written(tmp_path):
    base = np.arange(16, dtype=np.float32)
    for a in (as_strided(base, shape=(4, 4), strides=(4, 4)), np.broadcast_to(base[:4], (3, 4))):
        native.write_npy(tmp_path / "x.npy", a)
        np.testing.assert_array_equal(np.load(tmp_path / "x.npy"), a)


def test_a_bytes_backed_array_is_checked_against_the_buffer(tmp_path):
    a = np.frombuffer(b"\0" * 16, np.float32)
    native.write_npy(tmp_path / "x.npy", a)
    with pytest.raises(ValueError, match="outside"):
        native.write_npy(tmp_path / "y.npy", as_strided(a, shape=(8,), strides=(4,)))


@pytest.mark.parametrize("write", WRITERS)
def test_foreign_memory_is_bounded_by_the_array_its_creator_made(tmp_path, write):
    torch = pytest.importorskip("torch")
    a = torch.arange(16, dtype=torch.float32).numpy()  # base is the tensor: no numpy owner
    write(tmp_path, a[::2])
    with pytest.raises(ValueError, match="outside"):
        write(tmp_path, as_strided(a[4:8], shape=(16,), strides=(4,)))


def test_a_zip_name_past_16_bits_raises_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="65531"):
        native.write_npz(tmp_path / "x.npz", {"k" * 65532: np.zeros(1)})
    assert not list(tmp_path.iterdir())


def test_hdf5_rank_past_32_raises_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="at most 32"):
        native.write_h5(tmp_path / "x.h5", {"a": np.zeros((1,) * 33)})
    assert not list(tmp_path.iterdir())
