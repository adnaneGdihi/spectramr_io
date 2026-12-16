"""HDF5 attributes, string datasets and MATLAB complex compounds against h5py (the oracle).

Covers `hdf5_attrs` and `hdf5_string` (host-only file I/O, probe opens: no handle stays cached)
on groups and datasets, with and without the read cache holding the same file, and
`read_hdf5` of a MATLAB `{real, imag}` compound against h5py + numpy composition.
"""

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io._native", reason="build it first: maturin develop")


def _same(a, b, where=""):
    assert type(a) is type(b), (where, a, b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, (where, a, b)
        assert a.tolist() == b.tolist(), where
    else:
        assert a == b, where


def _file(path):
    vl, fx = h5py.string_dtype(), np.dtype("S3")
    with h5py.File(path, "w") as f:
        a = f.attrs
        a["s"] = "abc"
        a["u"] = "é"
        a["vl"] = np.array(["a", "bcd"], dtype=vl)
        a["vl2d"] = np.array([["a", "b"], ["c", "d"]], dtype=vl)
        a["fx"] = np.array([b"ab", b"c"], dtype=fx)
        a["fx0"] = np.array([], dtype=fx)
        a["b"] = np.bytes_(b"xy\xff")
        a["i32"] = np.int32(-3)
        a["u16"] = np.uint16(7)
        a["f64"] = np.float64(0.25)
        a["f32"] = np.float32(1.5)
        a["c64"] = np.complex64(1 + 2j)
        a["arr"] = np.arange(6, dtype="<f4").reshape(2, 3)
        a["flag"] = np.bool_(True)
        f["sc"] = np.float32(2.5)
        f["isc"] = np.int16(-9)
        f["vls"] = np.array(["a", "bcd", "", "é"], dtype=vl)
        f["vls2d"] = np.array([["a", "b"], ["cd", "e"]], dtype=vl)
        f["fxs"] = np.array([b"ab", b"c", b"def"], dtype=fx)
        f["fxs2d"] = np.array([[b"a", b"b"], [b"cc", b"d"]], dtype="S2")
        f["vsc"] = "<h/>"
        g = f.create_group("g")
        g.attrs["x"] = "grp"
        d = g.create_dataset("d", data=np.arange(3))
        d.attrs["y"] = np.array([b"p", b"q"], dtype="S1")
        d.attrs["n"] = np.int64(5)
    return path


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("obj", ["/", "g", "/g/d", "sc", "vls"])
def test_attrs_match_h5py(tmp_path, obj, cached):
    p = str(_file(tmp_path / "f.h5"))
    if cached:  # a read that leaves the file in the process cache
        native.read_hdf5(p, "sc")
    got = native.hdf5_attrs(p, obj, arrays=True)
    with h5py.File(p) as f:
        want = dict(f[obj].attrs) if obj != "/" else dict(f.attrs)
    assert got.keys() == want.keys()
    for k in want:
        _same(got[k], want[k], k)


def test_string_array_attrs_are_lists_by_default(tmp_path):
    p = str(_file(tmp_path / "f.h5"))
    got = native.hdf5_attrs(p)
    assert got["vl"] == ["a", "bcd"] and got["fx"] == [b"ab", b"c"]
    assert native.read_hdf5(p, "sc")[1]["file_attrs"]["vl"] == ["a", "bcd"]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("key", ["sc", "isc", "vls", "vls2d", "fxs", "fxs2d", "vsc"])
def test_string_and_scalar_datasets_match_h5py(tmp_path, key, cached):
    p = str(_file(tmp_path / "f.h5"))
    if cached:
        native.read_hdf5(p, "sc")
    with h5py.File(p) as f:
        want = f[key][()]
    if key in ("sc", "isc"):
        got, _ = native.read_hdf5(p, key)
        assert got.dtype == want.dtype and got.shape == () and got[()] == want
        return
    _same(native.hdf5_string(p, key), want, key)


def test_planted_violations_raise(tmp_path):
    p = str(_file(tmp_path / "f.h5"))
    with pytest.raises(NotImplementedError, match="not a string dataset"):
        native.hdf5_string(p, "sc")
    with pytest.raises(KeyError, match="no dataset"):
        native.hdf5_string(p, "nope")
    with pytest.raises(KeyError, match="no object"):
        native.hdf5_attrs(p, "nope")


def _mat_complex(path, dtype, shape, order_names=("real", "imag")):
    rng = np.random.default_rng(3)
    re, im = (rng.standard_normal(shape).astype(dtype) for _ in range(2))
    ct = np.dtype([(order_names[0], dtype), (order_names[1], dtype)])
    data = np.zeros(shape, ct)
    data[order_names[0]], data[order_names[1]] = re, im
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=data)
        f.create_dataset("chunked", data=data, chunks=(1,) + shape[1:], compression="gzip")
    return re, im


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("key", ["x", "chunked"])
def test_matlab_complex_compound_matches_h5py_composition(tmp_path, dtype, key):
    p = str(tmp_path / "m.h5")
    _mat_complex(p, dtype, (3, 4, 5))
    with h5py.File(p) as f:
        raw = f[key][()]
    want = raw["real"] + 1j * raw["imag"]
    got, _ = native.read_hdf5(p, key)
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
    part, _ = native.read_hdf5(p, key, (1,))
    assert part.tobytes() == want[1].tobytes()


def test_other_compound_names_still_raise(tmp_path):
    p = str(tmp_path / "m.h5")
    _mat_complex(p, "float32", (2, 2), order_names=("re", "im"))
    with pytest.raises(NotImplementedError):
        native.read_hdf5(p, "x")
