"""The one selector every native reader shares: what changed against the per-format parsers.

numpy integer scalars index like ints (h5py accepts them; the old HDF5 binding refused them),
and a bad entry raises the shared message on every format that takes a NumPy index.
"""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")


def test_numpy_integers_index_like_ints(tmp_path):
    path = tmp_path / "k.h5"
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=data)
    got, _ = native.read_hdf5(str(path), "x", (np.int64(2), slice(np.int32(1), 3)))
    np.testing.assert_array_equal(got, data[2, 1:3])


@pytest.mark.parametrize("bad", [(True,), (1.5,), ("a",)], ids=str)
def test_bad_entries_raise_the_shared_message(tmp_path, bad):
    path = tmp_path / "a.npy"
    np.save(path, np.zeros((3, 4)))
    with pytest.raises(TypeError, match="axis 0: index must be an int or a slice"):
        native.read_npy(str(path), None, bad)
