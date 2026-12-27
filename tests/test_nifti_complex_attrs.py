"""NIfTI complex datatypes, the NIfTI-2 EOL matrix and the header attributes, against nibabel.

Complex data is bit-exact to nibabel's dataobj: unscaled as stored, scaled as complex128
``x * slope + inter`` (nibabel's proxy). complex256 is refused by name. The EOL matrix pins which
8-byte NIfTI-2 magic values are accepted: the stem and an all-zero or ``0D 0A 1A 0A`` tail.
"""

import gzip

import nibabel as nib
import numpy as np
import pytest
from test_nifti import write

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

VALID_EOL = b"\r\n\x1a\n"
EOLS = {
    "valid": VALID_EOL,
    "zeros": b"\0\0\0\0",
    "cr_doubled": b"\r\r\x1a\n",
    "lf_only": b"\n\x1a\n\0",
    "no_subst": b"\r\n\0\n",
    "no_final_lf": b"\r\n\x1a\0",
}


def _cube(dtype, seed=0):
    r = np.random.default_rng(seed)
    z = r.standard_normal((4, 5, 6)) + 1j * r.standard_normal((4, 5, 6))
    return z.astype(dtype)


def _ref(path):
    """nibabel's dataobj in native byte order, the reference for every complex case."""
    raw = np.asarray(nib.load(str(path), mmap=False).dataobj)
    return raw.astype(raw.dtype.newbyteorder("="))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("gz", [None, "zlib", "members"])
@pytest.mark.parametrize("version", [1, 2])
def test_unscaled_complex_matches_nibabel(tmp_path, dtype, be, gz, version):
    data = _cube(dtype)
    name = f"c_{np.dtype(dtype).name}_{be}_{gz}_{version}.nii" + (".gz" if gz else "")
    path = write(tmp_path / name, data, be=be, gz=gz, version=version)
    want = _ref(path)
    arr, meta = native.read_nifti(str(path))
    assert arr.dtype == want.dtype == np.dtype(dtype)
    assert np.array_equal(np.asarray(arr), want)
    sl, _ = native.read_nifti(str(path), (Ellipsis, 2))
    assert np.array_equal(np.asarray(sl), want[..., 2])
    # Endian-qualified, as nibabel's get_data_dtype().
    stored = nib.load(str(path)).header.get_data_dtype()
    assert meta["disk_dtype"] == stored and meta["disk_dtype"].str == stored.str


@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("gz", [None, "zlib", "members"])
def test_scaled_complex_matches_nibabel_proxy(tmp_path, be, gz):
    data = _cube(np.complex64)
    name = "scaled.nii" + (".gz" if gz else "")
    path = write(tmp_path / name, data, slope=2.0, inter=1.0, be=be, gz=gz)
    want = _ref(path)
    assert want.dtype == np.complex128
    arr, meta = native.read_nifti(str(path))
    assert arr.dtype == np.complex128
    assert np.array_equal(np.asarray(arr), want)
    assert meta["scaling_applied"] is True
    sl, _ = native.read_nifti(str(path), (Ellipsis, 1))
    assert np.array_equal(np.asarray(sl), want[..., 1])


def test_complex256_is_refused_by_name(tmp_path):
    path = write(tmp_path / "c.nii", _cube(np.complex64), version=1)
    raw = bytearray(path.read_bytes())
    raw[70:72] = (2048).to_bytes(2, "little")
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="complex256"):
        native.read_nifti(str(path))


@pytest.mark.parametrize("stem", [b"n+2\x00", b"ni2\x00"])
@pytest.mark.parametrize("eol_name", list(EOLS))
@pytest.mark.parametrize("be", [False, True])
def test_nifti2_magic_matrix(tmp_path, stem, eol_name, be):
    """8-byte magic = stem + EOL. Accepted: single-file stem with a valid or zero EOL."""
    path = write(
        tmp_path / "m.nii", np.arange(60, dtype=np.float32).reshape(4, 5, 3), version=2, be=be
    )
    raw = bytearray(path.read_bytes())
    raw[4:8] = stem
    raw[8:12] = EOLS[eol_name]
    path.write_bytes(bytes(raw))
    accepted = stem == b"n+2\x00" and eol_name in ("valid", "zeros")
    if accepted:
        want = _ref(path)
        arr, _ = native.read_nifti(str(path))
        assert np.array_equal(np.asarray(arr), want)
        return
    if stem == b"ni2\x00":
        # A pair header: native refuses it by design; nibabel reads a single .nii with this stem.
        with pytest.raises(ValueError, match="pairs"):
            native.read_nifti(str(path))
        return
    # A corrupted EOL: nibabel raises HeaderDataError, native raises ValueError.
    with pytest.raises(nib.spatialimages.HeaderDataError):
        _ref(path)
    with pytest.raises(ValueError, match="newline"):
        native.read_nifti(str(path))


def _attr_image(tmp_path, version):
    klass = nib.Nifti1Image if version == 1 else nib.Nifti2Image
    data = np.arange(4 * 5 * 6 * 3, dtype=np.float32).reshape(4, 5, 6, 3)
    img = klass(data, np.eye(4))
    h = img.header
    h.set_intent("t test", (10,), name="some score")
    h.set_xyzt_units("mm", "sec")
    h.set_dim_info(freq=0, phase=1, slice=2)
    h["slice_code"] = 2
    h["slice_duration"] = 0.04
    h["slice_start"], h["slice_end"] = 1, 4
    h.set_zooms((1.5, 1.5, 3.0, 2.5))
    h["qform_code"] = 1
    h["sform_code"] = 2
    img.header.extensions.append(nib.nifti1.Nifti1Extension(4, b"hello"))
    # The third record starts past the 544 header bytes the reader already holds.
    img.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"x" * 300))
    img.header.extensions.append(nib.nifti1.Nifti1Extension(4, b"tail"))
    path = tmp_path / f"attrs{version}.nii"
    img.to_filename(str(path))
    return path


@pytest.mark.parametrize("version", [1, 2])
def test_header_attrs_match_nibabel(tmp_path, version):
    path = _attr_image(tmp_path, version)
    hdr = nib.load(str(path)).header
    _, meta = native.read_nifti(str(path))
    assert meta["intent_code"] == int(hdr["intent_code"])
    assert meta["intent_name"] == hdr.get_intent()[2]
    assert tuple(meta["xyzt_units"]) == hdr.get_xyzt_units()
    assert tuple(meta["dim_info"]) == hdr.get_dim_info()
    assert meta["slice_code"] == int(hdr["slice_code"])
    assert meta["slice_duration"] == pytest.approx(float(hdr["slice_duration"]))
    assert (meta["slice_start"], meta["slice_end"]) == (1, 4)
    assert meta["tr"] == pytest.approx(float(hdr.get_zooms()[3]))
    assert meta["qform_code"] == int(hdr["qform_code"])
    assert meta["sform_code"] == int(hdr["sform_code"])
    assert [(c, s) for c, s in meta["extensions"]] == [
        (e.get_code(), e.get_sizeondisk()) for e in hdr.extensions
    ]


def test_tr_is_none_below_four_dimensions(tmp_path):
    path = write(tmp_path / "v.nii", np.zeros((4, 5, 6), np.float32))
    _, meta = native.read_nifti(str(path))
    assert meta["tr"] is None
    assert meta["extensions"] == []


def test_extension_size_below_header_raises(tmp_path):
    path = write(tmp_path / "e.nii", np.zeros((4, 5, 6), np.float32), ext=32)
    raw = bytearray(path.read_bytes())
    assert raw[348] == 1  # the flag is set: an extension follows the header
    raw[352:356] = (4).to_bytes(4, "little")  # esize below its own 8-byte header
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="extension"):
        native.read_nifti(str(path))


def test_gzip_attrs_match_plain(tmp_path):
    path = _attr_image(tmp_path, 1)
    gz = tmp_path / "attrs1.nii.gz"
    gz.write_bytes(gzip.compress(path.read_bytes(), 6, mtime=0))
    _, plain = native.read_nifti(str(path))
    _, packed = native.read_nifti(str(gz))
    for key in ("intent_name", "xyzt_units", "dim_info", "tr", "extensions", "qform_code"):
        assert plain[key] == packed[key], key


def test_unknown_xyzt_unit_is_reported_and_the_data_still_reads(tmp_path):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    path = write(tmp_path / "u.nii", data, version=1)
    raw = bytearray(path.read_bytes())
    raw[123] = 4  # xyzt_units: spatial code 4 is not in NIfTI's table
    path.write_bytes(bytes(raw))
    assert np.array_equal(np.asarray(nib.load(str(path)).dataobj), data)
    arr, meta = native.read_nifti(str(path))
    assert np.array_equal(np.asarray(arr), data)
    assert tuple(meta["xyzt_units"]) == (4, "unknown")
