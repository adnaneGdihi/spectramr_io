"""Corrupt NIfTI and DICOM headers, unsupported HDF5 storage and impossible output sizes raise.

Each read runs in a subprocess: a Rust panic that escapes, or an allocation failure, kills that
process instead of pytest, and the test then fails on its exit status. Only ``Exception`` counts
as a raise; pyo3's ``PanicException`` derives from ``BaseException`` and so exits non-zero too.
"""

import gzip
import os
import struct
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from pydicom.valuerep import IS

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

import _dicom_oracle as dcm
import test_nifti
from spectramr_io.testing import dicom as dcm_writer

_PROBE = textwrap.dedent(
    """
    import sys, numpy as np, spectramr_io as n
    try:
        got = eval(sys.argv[1], {"n": n, "np": np})
    except Exception as e:
        print("RAISED", type(e).__name__, str(e)[:300])
    else:
        print("RETURNED", type(got).__name__)
    """
)


def _probe(call, **env):
    """What `call` does in a fresh interpreter: ``"RAISED <type> ..."`` or ``"RETURNED ..."``."""
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, call],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    return r.stdout.strip()


def _raises(call, exc, match="", **env):
    out = _probe(call, **env)
    assert out.startswith(f"RAISED {exc}"), out
    assert match in out, out


# ---- NIfTI -------------------------------------------------------------------------------------


def _nifti(tmp_path, name, *, version=1, data=None, patch=(), gz=False, cut=None):
    """A valid NIfTI with `patch` = [(offset, bytes)] overwritten, then cut and/or gzipped."""
    data = test_nifti._data((4, 5, 6), np.int16) if data is None else data
    path = test_nifti.write(tmp_path / "src.nii", data, version=version)
    raw = bytearray(path.read_bytes())
    for at, b in patch:
        raw[at : at + len(b)] = b
    raw = bytes(raw[:cut])
    out = tmp_path / (name + (".nii.gz" if gz else ".nii"))
    out.write_bytes(gzip.compress(raw, 1, mtime=0) if gz else raw)
    return f"n.read_nifti({str(out)!r})"


_F32_OFFSET = 108  # NIfTI-1 vox_offset (float32)


@pytest.mark.parametrize("gz", [False, True], ids=["nii", "nii.gz"])
@pytest.mark.parametrize("offset", [3.0e38, 1.8446744e19, 1.0e12, 1.0e6], ids=str)
def test_nifti1_vox_offset_beyond_the_data_raises(tmp_path, gz, offset):
    call = _nifti(tmp_path, "v", patch=[(_F32_OFFSET, struct.pack("<f", offset))], gz=gz)
    _raises(call, "ValueError")


@pytest.mark.parametrize("gz", [False, True], ids=["nii", "nii.gz"])
def test_nifti2_byte_count_that_wraps_raises(tmp_path, gz):
    # dim[1] = 2**61 float64 voxels: the byte count is 2**64, which wraps to 0 unchecked.
    data = np.zeros(2, np.float64)
    patch = [(24, struct.pack("<q", 2**61))]
    _raises(_nifti(tmp_path, "w", version=2, data=data, patch=patch, gz=gz), "ValueError")


@pytest.mark.parametrize("gz", [False, True], ids=["nii", "nii.gz"])
def test_nifti_dims_whose_product_overflows_raise(tmp_path, gz):
    patch = [(40, struct.pack("<8h", 7, *[32767] * 7))]
    _raises(_nifti(tmp_path, "d", patch=patch, gz=gz), "ValueError", "overflow")


@pytest.mark.parametrize("gz", [False, True], ids=["nii", "nii.gz"])
@pytest.mark.parametrize("cut", [0, 3, 200, 352, -1], ids=str)
def test_truncated_nifti_raises(tmp_path, gz, cut):
    _raises(_nifti(tmp_path, "t", cut=cut, gz=gz), "ValueError")


_NIFTI_FUZZ = textwrap.dedent(
    """
    import gzip, sys, numpy as np, spectramr_io as n
    src, out, cases = sys.argv[1], sys.argv[2], int(sys.argv[3])
    raw = bytearray(open(src, "rb").read())
    rng = np.random.default_rng(1)
    fields = [(40, 16), (70, 2), (76, 32), (108, 12), (0, 4), (344, 4)]
    for k in range(cases):
        blob = raw[:]
        at, span = fields[k % len(fields)]
        at += int(rng.integers(0, span))
        ln = int(rng.integers(1, 5))
        blob[at : at + ln] = rng.integers(0, 256, ln, dtype=np.uint8).tobytes()
        data = gzip.compress(bytes(blob), 1, mtime=0) if out.endswith(".gz") else bytes(blob)
        open(out, "wb").write(data)
        for sel in (None, (Ellipsis, 0), (Ellipsis, -1)):
            try:
                n.read_nifti(out, sel)
            except Exception:
                pass
    print("SURVIVED")
    """
)


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_fuzzed_nifti_header_never_kills_the_interpreter(tmp_path, suffix):
    src = test_nifti.write(tmp_path / "f.nii", test_nifti._data((4, 5, 6), np.float32))
    cmd = [sys.executable, "-c", _NIFTI_FUZZ, str(src), str(tmp_path / ("c" + suffix)), "300"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    assert r.stdout.strip() == "SURVIVED"


# ---- DICOM -------------------------------------------------------------------------------------


def _patched_dicom(tmp_path, pixels, old, new, **tags):
    """A valid file with the element bytes `old` replaced by the same-length `new`."""
    assert len(old) == len(new)
    path = dcm_writer.write(tmp_path / "x.dcm", pixels, **tags)
    raw = path.read_bytes()
    assert raw.count(old) == 1, f"{old!r} occurs {raw.count(old)} times"
    path.write_bytes(raw.replace(old, new))
    return f"n.read_dicom({str(path)!r})"


_FRAMES = b"\x28\x00\x08\x00IS\x04\x00"  # (0028,0008) NumberOfFrames, IS, 4 bytes
_ROWS = b"\x28\x00\x10\x00US\x02\x00"  # (0028,0010) Rows, US
_COLS = b"\x28\x00\x11\x00US\x02\x00"  # (0028,0011) Columns, US


@pytest.mark.parametrize("value", [b"1e30", b"1.5 ", b"-1  ", b"inf ", b"abc "], ids=repr)
def test_dicom_number_of_frames_not_a_count_raises(tmp_path, value):
    pixels = np.zeros((2, 6, 4), np.int16)
    call = _patched_dicom(
        tmp_path, pixels, _FRAMES + b"0002", _FRAMES + value, NumberOfFrames=IS("0002")
    )
    _raises(call, "ValueError")


def test_dicom_declared_size_beyond_the_file_raises_before_allocating(tmp_path):
    # 65535 x 65535 x 9999 int16 is 86 TB: allocating it first would fail inside NumPy.
    pixels = np.zeros((2, 6, 4), np.int16)
    path = dcm_writer.write(tmp_path / "x.dcm", pixels, NumberOfFrames=IS("0002"))
    raw = path.read_bytes()
    raw = raw.replace(_FRAMES + b"0002", _FRAMES + b"9999")
    raw = raw.replace(_ROWS + struct.pack("<H", 6), _ROWS + b"\xff\xff")
    raw = raw.replace(_COLS + struct.pack("<H", 4), _COLS + b"\xff\xff")
    path.write_bytes(raw)
    _raises(f"n.read_dicom({str(path)!r})", "ValueError", "file")


@pytest.mark.parametrize(("rows", "cols"), [(7, 4), (6, 5), (600, 400)])
def test_dicom_rows_columns_beyond_pixel_data_raise(tmp_path, rows, cols):
    pixels = np.zeros((6, 4), np.int16)
    path = dcm_writer.write(tmp_path / "x.dcm", pixels)
    raw = path.read_bytes()
    raw = raw.replace(_ROWS + struct.pack("<H", 6), _ROWS + struct.pack("<H", rows))
    raw = raw.replace(_COLS + struct.pack("<H", 4), _COLS + struct.pack("<H", cols))
    path.write_bytes(raw)
    _raises(f"n.read_dicom({str(path)!r})", "ValueError")


@pytest.mark.parametrize("index", [(0, 0, Ellipsis), (0, Ellipsis), (Ellipsis,), (1, 2, ...)])
def test_dicom_trailing_ellipsis_on_a_file(tmp_path, index):
    path = dcm_writer.write(tmp_path / "e.dcm", np.arange(12, dtype=np.int16).reshape(3, 4))
    out = _probe(f"n.read_dicom({str(path)!r}, {index!r})")
    assert out.startswith("RETURNED"), out
    arr, _ = dcm.check(path, index)
    assert arr.shape == np.empty((3, 4))[index].shape


# ---- HDF5 and allocations ----------------------------------------------------------------------


def test_hdf5_external_storage_raises_instead_of_reading_fill(tmp_path):
    h5py = pytest.importorskip("h5py")
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    ext = tmp_path / "raw.bin"
    with h5py.File(tmp_path / "e.h5", "w") as f:
        f.create_dataset("kspace", data=data, external=[(str(ext), 0, data.nbytes)])
    with h5py.File(tmp_path / "e.h5", "r") as f:
        assert np.array_equal(f["kspace"][()], data)  # the file is valid; h5py reads it
    _raises(f"n.read_hdf5({str(tmp_path / 'e.h5')!r}, 'kspace')", "NotImplementedError", "xternal")


def test_hdf5_virtual_dataset_raises(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["x"] = np.arange(6, dtype=np.float32)
    layout = h5py.VirtualLayout(shape=(6,), dtype=np.float32)
    layout[:] = h5py.VirtualSource(tmp_path / "a.h5", "x", shape=(6,))
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f.create_virtual_dataset("kspace", layout)
    _raises(f"n.read_hdf5({str(tmp_path / 'v.h5')!r}, 'kspace')", "NotImplementedError")


@pytest.mark.parametrize("fn", ["poisson_disc", "poisson_masks"])
def test_impossible_mask_batch_raises(fn):
    grid = "np.ones((8, 8), bool)"
    args = f"{grid}, 1.4, 2**62, 0" if fn == "poisson_disc" else f"{grid}, {grid}, 4, 1.4, 2**62, 0"
    out = _probe(f"n.masks.{fn}({args})")
    assert out.startswith(("RAISED ValueError", "RAISED MemoryError")), out


@pytest.mark.parametrize("value", ["abc", "", "-2"])
def test_unparsable_thread_count_raises_where_rayon_would_ignore_it(tmp_path, value):
    folder = dcm_writer.write_series(tmp_path / "s", n=3)
    _raises(
        f"n.read_dicom({str(folder)!r})", "ValueError", "RAYON_NUM_THREADS", RAYON_NUM_THREADS=value
    )
    _raises("n.set_num_threads(0)", "ValueError", "RAYON_NUM_THREADS", RAYON_NUM_THREADS=value)
    assert _probe(f"n.read_dicom({str(folder)!r})", RAYON_NUM_THREADS="0").startswith("RETURNED")
