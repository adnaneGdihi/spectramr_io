"""``write_npz`` against ``numpy.savez_compressed`` / ``numpy.savez``: every member inflates to
``numpy.save``'s bytes and ``np.load`` (and the Rust reader) return the arrays bitwise; the zip
records match ``zipfile``'s field for field except the member date (fixed at 1980-01-01 here,
the local time in numpy) and, deflated, the compressed bytes and sizes (zlib-rs, not CPython's
zlib). Level 1 deflated; stored archives are byte-identical once the dates are equalised."""

import io
import struct
import zipfile

import numpy as np
import pytest
from _writer_checks import DTYPES, failing_write, layouts, values

native = pytest.importorskip("spectramr_io", reason="build it first")


def _npy(a) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def _arrays(dtype):
    return {f"{dtype}_{name}": a for name, a in layouts(dtype).items()}


@pytest.mark.parametrize("compressed", [True, False], ids=["deflated", "stored"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_members_are_numpy_save_bytes_and_load_back(tmp_path, dtype, compressed):
    arrays = _arrays(dtype)
    path = tmp_path / "a.npz"
    native.write_npz(path, arrays, compressed=compressed)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert z.namelist() == [f"{k}.npy" for k in arrays]
        for k, a in arrays.items():
            info = z.getinfo(f"{k}.npy")
            assert info.compress_type == (
                zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
            )
            assert z.read(info) == _npy(a)
    with np.load(path) as got:
        for k, a in arrays.items():
            assert got[k].dtype == a.dtype and got[k].tobytes() == np.ascontiguousarray(a).tobytes()
            arr, _ = native.read_npy(path, key=k)
            assert arr.tobytes() == np.ascontiguousarray(a, a.dtype.newbyteorder("=")).tobytes()


def _dated(raw: bytes) -> bytes:
    """``raw`` with every local and central record's DOS time and date zeroed."""
    b = bytearray(raw)
    for sig, at in ((b"PK\x03\x04", 10), (b"PK\x01\x02", 12)):
        i = b.find(sig)
        while i >= 0:
            b[i + at : i + at + 4] = bytes(4)
            i = b.find(sig, i + 4)
    return bytes(b)


def test_stored_archive_equals_numpy_savez_but_for_the_dates(tmp_path):
    arrays = {
        "x": values((3, 4), "f4"),
        "y": values((5,), "i2"),
        "z": np.asfortranarray(values((2, 3), "c8")),
    }
    native.write_npz(tmp_path / "plane.npz", arrays, compressed=False)
    np.savez(tmp_path / "owner.npz", **arrays)
    plane, owner = (tmp_path / "plane.npz").read_bytes(), (tmp_path / "owner.npz").read_bytes()
    assert _dated(plane) == _dated(owner)
    time, date = struct.unpack("<HH", plane[10:14])
    assert (time, date) == (0, (1 << 5) | 1)


def test_deflated_records_match_zipfile_but_for_dates_and_sizes(tmp_path):
    arrays = {"labels": values((16, 64, 64), "u2"), "affine": np.eye(4)}
    native.write_npz(tmp_path / "plane.npz", arrays)
    np.savez_compressed(tmp_path / "owner.npz", **arrays)
    with zipfile.ZipFile(tmp_path / "plane.npz") as p, zipfile.ZipFile(tmp_path / "owner.npz") as o:
        for a, b in zip(p.infolist(), o.infolist(), strict=True):
            for field in (
                "filename",
                "flag_bits",
                "compress_type",
                "create_system",
                "create_version",
                "extract_version",
                "external_attr",
                "internal_attr",
                "CRC",
                "file_size",
                "extra",
            ):
                assert getattr(a, field) == getattr(b, field), field


def test_a_member_bigger_than_the_chunk_streams(tmp_path):
    big = np.arange(3 * 1024 * 1024, dtype=np.float32).reshape(1024, 3072)[:, ::-2]
    native.write_npz(tmp_path / "b.npz", {"big": big})
    with np.load(tmp_path / "b.npz") as got:
        assert np.array_equal(got["big"], big)


def test_empty_mapping_writes_an_empty_archive_like_numpy(tmp_path):
    native.write_npz(tmp_path / "e.npz", {})
    np.savez_compressed(tmp_path / "o.npz")
    assert (tmp_path / "e.npz").read_bytes() == (tmp_path / "o.npz").read_bytes()


def test_object_member_and_non_str_key_raise(tmp_path):
    with pytest.raises(TypeError, match="numeric"):
        native.write_npz(tmp_path / "x.npz", {"qc_keys": np.array(["a"], dtype=object)})
    with pytest.raises(TypeError):
        native.write_npz(tmp_path / "x.npz", {1: np.zeros(2)})
    assert not list(tmp_path.iterdir())


def test_a_failure_mid_write_leaves_no_partial_file(tmp_path):
    dest = tmp_path / "f.npz"
    call = "native.write_npz(dest, {'a': np.random.rand(1 << 18)}, compressed=False)"
    done = failing_write(call, str(dest), 1 << 20)
    assert "OSError" in done.stdout, done.stdout + done.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("compressed", [True, False])
def test_a_text_member_reads_back_in_numpy(tmp_path, compressed):
    names = np.array(["s1", "subject-02", ""])
    native.write_npz(tmp_path / "t.npz", {"names": names, "x": np.arange(3.0)}, compressed)
    with np.load(tmp_path / "t.npz") as got:
        np.testing.assert_array_equal(got["names"], names)
