"""MATLAB `.mat` native reader against scipy.io.loadmat (v5) and h5py's `[()]` (v7.3).

Fixtures are written by scipy (v5, compressed and not) and h5py (v7.3 with a 512-byte MATLAB
userblock). v5 results are compared on MATLAB's dims, F-ordered as loadmat returns them; v7.3
results on the HDF5 dataspace's dims, C-ordered as h5py returns them. Corrupt inputs run in a child
process under an address-space cap, so an allocation sized from a corrupt header cannot pass.
"""

import os
import resource
import subprocess
import sys

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
from scipy import io as sio  # noqa: E402
from scipy import sparse  # noqa: E402


def _v5(tmp_path, name, variables, compress):
    path = tmp_path / f"{name}.mat"
    sio.savemat(str(path), variables, do_compression=compress)
    return path


def _data(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "c":
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    if np.dtype(dtype).kind == "b":
        return rng.random(shape) > 0.5
    if np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        return rng.integers(max(info.min, -1000), min(info.max, 1000), size=shape, dtype=dtype)
    return rng.standard_normal(shape).astype(dtype)


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
@pytest.mark.parametrize(
    "dtype",
    ["float64", "float32", "int16", "uint8", "int64", "uint16", "complex128", "complex64", "bool"],
)
def test_v5_matches_loadmat(tmp_path, compress, dtype):
    arr = _data((4, 5, 3), dtype, seed=1)
    path = _v5(tmp_path, "v", {"x": arr}, compress)
    got, attrs = native.read_mat(str(path), "x")
    want = sio.loadmat(str(path))["x"]
    assert got.shape == want.shape == (4, 5, 3)
    assert got.dtype == want.dtype
    assert np.array_equal(got, want)
    assert attrs["source_format"] == "mat_v5"


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_v5_selections_match_numpy_on_loadmat(tmp_path, compress):
    arr = _data((6, 7, 4), "float64", seed=2)
    path = _v5(tmp_path, "s", {"x": arr}, compress)
    want = sio.loadmat(str(path))["x"]
    for sel in [
        (slice(1, 4), slice(0, 7), 2),
        (0, slice(2, 5)),
        (slice(None), 3, slice(1, 3)),
        (5,),
    ]:
        got, _ = native.read_mat(str(path), "x", sel)
        assert got.shape == want[sel].shape
        assert np.array_equal(got, want[sel]), sel


def test_struct_field_by_name_matches_loadmat(tmp_path):
    inner = _data((3, 4), "float64", seed=3)
    path = _v5(tmp_path, "st", {"s": {"kb": inner, "other": np.arange(3.0)}}, True)
    want = sio.loadmat(str(path), struct_as_record=False, squeeze_me=False)["s"][0, 0].kb
    got, _ = native.read_mat(str(path), "s/kb")
    assert got.shape == want.shape == (3, 4)
    assert np.array_equal(got, want)


def test_v5_refuses_what_it_cannot_read_and_names_it(tmp_path):
    cell = _v5(tmp_path, "cell", {"c": np.array([[np.array([1.0])]], dtype=object)}, False)
    with pytest.raises(NotImplementedError, match="cell"):
        native.read_mat(str(cell), "c")
    char = _v5(tmp_path, "char", {"t": "hello"}, False)
    with pytest.raises(NotImplementedError, match="char"):
        native.read_mat(str(char), "t")
    sp = _v5(tmp_path, "sparse", {"m": sparse.csr_matrix(np.eye(3))}, False)
    with pytest.raises(NotImplementedError, match="sparse"):
        native.read_mat(str(sp), "m")
    st = _v5(tmp_path, "struct", {"s": {"a": np.zeros(2)}}, False)
    with pytest.raises(NotImplementedError, match="name a field"):
        native.read_mat(str(st), "s")


def test_missing_variable_and_key_raise(tmp_path):
    path = _v5(tmp_path, "m", {"x": np.zeros(2)}, False)
    with pytest.raises(KeyError, match="no variable"):
        native.read_mat(str(path), "nope")
    with pytest.raises(ValueError, match="name a MAT variable"):
        native.read_mat(str(path))


def _v73(tmp_path, name, mats):
    """An h5py file with a MATLAB 7.3 userblock; `mats` maps names to (array, MATLAB class)."""
    path = tmp_path / f"{name}.mat"
    head = (
        b"MATLAB 7.3 MAT-file, Platform: GLNXA64, synthetic".ljust(116) + b"\0" * 8 + b"\x00\x01IM"
    )
    with h5py.File(str(path), "w", userblock_size=512) as f:
        for var, (arr, cls) in mats.items():
            if np.iscomplexobj(arr):
                ct = np.dtype([("real", arr.real.dtype), ("imag", arr.real.dtype)])
                data = np.zeros(arr.T.shape, ct)
                data["real"], data["imag"] = arr.T.real, arr.T.imag
            else:
                data = np.asarray(arr).T
            ds = f.create_dataset(var, data=data)
            ds.attrs["MATLAB_class"] = np.bytes_(cls)
    raw = bytearray(path.read_bytes())
    raw[: len(head)] = head
    path.write_bytes(bytes(raw))
    return path


@pytest.mark.parametrize(
    "dtype, cls",
    [("float64", "double"), ("float32", "single"), ("int16", "int16"), ("uint8", "uint8")],
)
def test_v73_matches_h5py_shape_and_order(tmp_path, dtype, cls):
    arr = _data((4, 5, 3), dtype, seed=4)
    path = _v73(tmp_path, "h", {"x": (arr, cls)})
    with h5py.File(str(path), "r") as f:
        h5 = f["x"][()]
    got, attrs = native.read_mat(str(path), "x")
    assert got.shape == h5.shape == (3, 5, 4) and got.flags.c_contiguous
    assert got.dtype == h5.dtype
    assert np.array_equal(got, h5)
    assert attrs["source_format"] == "mat_v73"
    assert attrs["matlab_dims"] == (4, 5, 3)


def test_v73_complex_compound_and_logical(tmp_path):
    arr = _data((3, 4), "complex128", seed=5)
    flags = _data((3, 4), "bool", seed=6)
    path = _v73(tmp_path, "c", {"z": (arr, "double"), "b": (flags.astype(np.uint8), "logical")})
    got, _ = native.read_mat(str(path), "z")
    assert got.dtype == np.complex128 and np.array_equal(got, arr.T)
    got, _ = native.read_mat(str(path), "b")
    assert got.dtype == np.uint8 and np.array_equal(got, flags.T)


def test_v73_is_the_v5_array_transposed(tmp_path):
    """v5 keeps MATLAB's dims (scipy), v7.3 the dataspace's (h5py), as MatStrategy did."""
    arr = _data((5, 2), "float64", seed=7)
    v5 = _v5(tmp_path, "a", {"x": arr}, True)
    v73 = _v73(tmp_path, "b", {"x": (arr, "double")})
    a, _ = native.read_mat(str(v5), "x")
    b, attrs = native.read_mat(str(v73), "x")
    assert a.shape == attrs["matlab_dims"] == (5, 2) and b.shape == (2, 5)
    assert np.array_equal(a, b.T)


_PROBE = """
import sys, numpy as np, spectramr_native as n
try:
    got = n.read_mat(sys.argv[1], sys.argv[2])
except Exception as e:
    print("RAISED", type(e).__name__, str(e)[:200])
else:
    print("RETURNED", type(got).__name__)
"""


def _probe(path, key):
    def cap():
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))

    r = subprocess.run(
        [sys.executable, "-c", _PROBE, str(path), key],
        capture_output=True,
        text=True,
        timeout=120,
        preexec_fn=cap,
        env={**os.environ},
    )
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-400:]}"
    return r.stdout.strip()


def _with_body(tmp_path, name, body):
    """A v5 file: the header from a valid file, then `body` as the only element."""
    good = _v5(tmp_path, "hdr_" + name, {"x": np.zeros(1)}, False).read_bytes()
    path = tmp_path / f"{name}.mat"
    path.write_bytes(good[:128] + body)
    return path


def test_compressed_bomb_raises_under_a_cap(tmp_path):
    import zlib

    inner = (14).to_bytes(4, "little") + (0xFFFFFFFF).to_bytes(4, "little")
    z = zlib.compress(inner, 9)
    body = (15).to_bytes(4, "little") + len(z).to_bytes(4, "little") + z
    body += b"\0" * (-len(body) % 8)
    out = _probe(_with_body(tmp_path, "bomb", body), "x")
    assert out.startswith("RAISED ValueError") and "expand" in out, out


def test_truncated_and_bad_endian_raise_under_a_cap(tmp_path):
    good = _v5(tmp_path, "t", {"x": np.arange(64.0)}, False)
    cut = tmp_path / "cut.mat"
    cut.write_bytes(good.read_bytes()[:-100])
    out = _probe(cut, "x")
    assert out.startswith("RAISED ValueError"), out
    raw = bytearray(good.read_bytes())
    raw[126:128] = b"XX"
    bad = tmp_path / "endian.mat"
    bad.write_bytes(bytes(raw))
    out = _probe(bad, "x")
    assert out.startswith("RAISED ValueError") and "endian" in out, out


def test_v73_selection_matches_h5py(tmp_path):
    arr = _data((6, 7, 4), "float64", seed=8)
    path = _v73(tmp_path, "sel73", {"x": (arr, "double")})
    with h5py.File(str(path), "r") as f:
        want = f["x"][()]
    for sel in [(slice(1, 4), 2), (slice(None), slice(2, 5), 3), (3,), (-1, slice(None), 5)]:
        got, _ = native.read_mat(str(path), "x", sel)
        assert np.array_equal(got, want[sel]), sel


def test_v73_struct_field_by_name(tmp_path):
    arr = _data((3, 4), "float64", seed=9)
    path = tmp_path / "st73.mat"
    head = (
        b"MATLAB 7.3 MAT-file, Platform: GLNXA64, synthetic".ljust(116) + b"\0" * 8 + b"\x00\x01IM"
    )
    with h5py.File(str(path), "w", userblock_size=512) as f:
        f.create_dataset("s/kb", data=arr.T)
    raw = bytearray(path.read_bytes())
    raw[: len(head)] = head
    path.write_bytes(bytes(raw))
    got, _ = native.read_mat(str(path), "s/kb")
    assert np.array_equal(got, arr.T)


@pytest.mark.parametrize("compress", [False, True])
def test_a_variable_stored_after_an_empty_struct_is_read(tmp_path, compress):
    # A 0x0 struct stores its field names and no field matrix; parsing one anyway ran into the
    # next variable and failed every read past it.
    empty = np.empty((0, 0), dtype=[("f", "O")])
    path = _v5(tmp_path, "es", {"a": empty, "x": np.arange(3.0)}, compress)
    want = sio.loadmat(str(path))["x"]
    got, _ = native.read_mat(str(path), "x")
    assert np.array_equal(got, want)


def test_v73_empty_variable_is_refused_not_returned_as_its_dims(tmp_path):
    # MATLAB stores zeros(0, 5) as the uint64 vector [0, 5] flagged MATLAB_empty.
    path = _v73(tmp_path, "empty", {"x": (np.array([0, 5], np.uint64), "double")})
    with h5py.File(str(path), "r+") as f:
        f["x"].attrs["MATLAB_empty"] = np.uint8(1)
    with pytest.raises(NotImplementedError, match="MATLAB_empty"):
        native.read_mat(str(path), "x")
