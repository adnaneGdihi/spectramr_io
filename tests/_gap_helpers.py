"""Shared checks of the HDF5 writer-gap tests: h5py is the oracle in both directions."""

import h5py
import numpy as np
import spectramr_io as native
from spectramr_io import _native

ISMRMRD_HEAD = np.dtype([("flags", "<u8"), ("idx", "<u2", (3,)), ("pos", "<f4", (3,)), ("tag", "S8")])
ISMRMRD = np.dtype([("head", ISMRMRD_HEAD), ("traj", h5py.vlen_dtype(np.dtype("<f4"))),
                    ("data", h5py.vlen_dtype(np.dtype("<f4")))])
COMPLEX_RI = np.dtype([("real", "<f4"), ("imag", "<f4")])


def acquisitions(n):
    a = np.zeros(n, ISMRMRD)
    for i in range(n):
        a["head"]["flags"][i] = i + 1
        a["head"]["idx"][i] = (i, 2 * i, 3 * i)
        a["head"]["pos"][i] = (i, 0.5, -1.0)
        a["head"]["tag"][i] = f"acq{i}".encode()
        a["traj"][i] = np.arange(2 * (i + 1), dtype="<f4")
        a["data"][i] = np.arange(4 * (i + 1), dtype="<f4") * 0.25
    return a


def same(a, b):
    """Equal dtype, shape and bytes; object (vlen) fields compare by their values."""
    assert a.dtype == b.dtype and a.shape == b.shape
    if a.dtype.names is None:
        if a.dtype.kind == "O":
            assert all(np.array_equal(x, y) for x, y in zip(a.ravel(), b.ravel()))
        else:
            assert a.tobytes() == b.tobytes()
        return
    for name in a.dtype.names:
        same(np.ascontiguousarray(a[name]), np.ascontiguousarray(b[name]))


def spec_dtype(spec):
    """numpy dtype of an ``hdf5_info`` dtype spec; vlen specs return ``(kind, inner)``."""
    if isinstance(spec, dict):
        return np.dtype({**spec, "formats": [spec_dtype(f) for f in spec["formats"]]})
    if isinstance(spec, tuple) and spec[0] == "vlen":
        return spec
    if isinstance(spec, tuple):
        return np.dtype((spec_dtype(spec[0]), spec[1]))
    return np.dtype(spec)


def records(path, key):
    """The native reader's records of a fixed-size compound/string dataset, as an array."""
    spec, shape, raw = _native.hdf5_records(str(path), key)
    return np.frombuffer(raw, spec_dtype(spec)).reshape(shape)
