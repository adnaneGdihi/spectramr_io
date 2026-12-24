"""Rust NIfTI reader vs nibabel, bit for bit; planted violations must turn red."""

import gzip
import io
import math

import nibabel as nib
import numpy as np
import pytest
from spectramr.data.encodings import decode

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

DTYPES = [np.uint8, np.int16, np.uint16, np.int32, np.float32, np.float64]


def _data(shape, dtype, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return r.standard_normal(shape).astype(dtype) * 100
    info = np.iinfo(dtype)
    wide = np.uint64 if info.max > np.iinfo(np.int64).max else np.int64  # int64 bounds cap uint64
    return r.integers(info.min, info.max, shape, endpoint=True, dtype=wide).astype(dtype)


def write(
    path,
    data,
    *,
    slope=1.0,
    inter=0.0,
    be=False,
    version=1,
    ext=0,
    gz=None,
    seed=0,
    qform=1,
    sform=0,
    quat=None,
    pixdim=None,
):
    """A single-file NIfTI with the given header; ``gz`` is None, "zlib" or "members"."""
    klass = nib.Nifti1Header if version == 1 else nib.Nifti2Header
    h = klass(endianness=">" if be else "<")
    h.set_data_shape(data.shape)
    h.set_data_dtype(data.dtype)
    r = np.random.default_rng(seed)
    h["pixdim"][1 : 1 + data.ndim] = pixdim if pixdim is not None else r.uniform(0.5, 3, data.ndim)
    h["pixdim"][0] = -1 if seed % 2 else 1
    b, c, d = quat if quat is not None else r.uniform(-1, 1, 3) / 2
    h["quatern_b"], h["quatern_c"], h["quatern_d"] = b, c, d
    h["qoffset_x"], h["qoffset_y"], h["qoffset_z"] = r.uniform(-90, 90, 3)
    h["srow_x"], h["srow_y"], h["srow_z"] = r.uniform(-5, 5, (3, 4))
    h["qform_code"], h["sform_code"] = qform, sform
    h["scl_slope"], h["scl_inter"] = slope, inter
    head = h.sizeof_hdr
    extension = b""
    if ext:
        extension = np.array([ext + 8, 0], dtype=h.endianness + "i4").tobytes() + bytes(ext)
    offset = head + 4 + len(extension)
    h["vox_offset"] = offset
    flag = bytes([1 if ext else 0, 0, 0, 0])
    stored = data.astype(data.dtype.newbyteorder(h.endianness)).tobytes(order="F")
    raw = h.binaryblock + flag + extension + stored
    if gz == "zlib":
        raw = gzip.compress(raw, 6, mtime=0)
    elif gz == "members":
        raw = native.gzip_compress(raw, 1, 4)
    path.write_bytes(raw)
    # The fixture is what was asked for: nibabel reads back the same header.
    got = raw_header(path)
    assert (got.endianness == ">") == be
    assert int(got["qform_code"]) == qform and int(got["sform_code"]) == sform
    assert np.array_equal(got["scl_slope"], np.float32(slope) if version == 1 else slope, True)
    assert int(got["vox_offset"]) == offset
    return path


def raw_header(path):
    """The header as stored; ``nib.load(...).header`` resets scl_slope/inter to NaN."""
    raw = path.read_bytes()
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    klass = nib.Nifti2Header if raw[4:8] == b"n+2\x00" else nib.Nifti1Header
    return klass.from_fileobj(io.BytesIO(raw))


def nibabel_attrs(path):
    """The header facts ``assert_meta`` compares, as nibabel reports them."""
    img = nib.load(str(path), mmap=False)
    return {
        "affine": np.asarray(img.affine, dtype=np.float64),
        "spacing": tuple(float(z) for z in img.header.get_zooms()),
        "disk_dtype": img.get_data_dtype(),
        "shape_on_disk": tuple(int(n) for n in img.shape),
        "scaling_applied": (float(img.dataobj.slope), float(img.dataobj.inter)) != (1.0, 0.0),
    }


def decoded_reference(path, sel):
    """``decode`` of the stored values (float64 scaling, then float32), native-endian."""
    img = nib.load(str(path), mmap=False)
    p = img.dataobj
    stored = np.asarray(p.get_unscaled())
    stored = stored.astype(stored.dtype.newbyteorder("="))
    out = decode(stored, float(p.slope), float(p.inter))
    return out[sel] if sel else out


def assert_same(got, want):
    """Bit-exact: dtype, shape, Fortran layout, native byte order and every bit of every value."""
    assert got.dtype.isnative, "output must be native-endian"
    assert got.dtype == want.dtype.newbyteorder("="), (got.dtype, want.dtype)
    assert got.shape == want.shape
    assert got.flags.f_contiguous, "on-disk (Fortran) layout must be kept"
    want = np.asarray(want, dtype=got.dtype)
    assert got.tobytes(order="F") == want.tobytes(order="F"), "values differ"


def assert_meta(meta, attrs, path):
    assert meta["affine"].dtype == np.float64 and meta["affine"].shape == (4, 4)
    assert meta["affine"].tobytes() == np.asarray(attrs["affine"]).tobytes(), (
        meta["affine"],
        attrs["affine"],
    )
    assert meta["spacing"] == attrs["spacing"]
    # The stored byte order is kept, as nibabel's get_data_dtype() keeps it.
    assert meta["disk_dtype"].str == np.dtype(attrs["disk_dtype"]).str
    assert meta["shape_on_disk"] == attrs["shape_on_disk"]
    assert meta["scaling_applied"] == attrs["scaling_applied"]
    hdr = raw_header(path)
    for key in ("scl_slope", "scl_inter"):
        assert np.array_equal(meta[key], float(hdr[key]), equal_nan=True)


def check(path, sel=None):
    got, meta = native.read_nifti(str(path), sel)
    assert_same(got, decoded_reference(path, sel))
    assert_meta(meta, nibabel_attrs(path), path)
    out = np.empty(got.shape, got.dtype, order="F")
    meta2 = native.read_nifti_into(str(path), out, sel)
    assert_same(out, got)
    assert meta2.keys() == meta.keys()
    return got


SHAPES = [(17, 23), (9, 11, 13), (6, 7, 5, 3)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("gz", [None, "zlib"])
def test_matches_nibabel(tmp_path, dtype, scaled, gz):
    for i, shape in enumerate(SHAPES):
        data = _data(shape, dtype, seed=i)
        slope, inter = (0.37, -12.5) if scaled else (1.0, 0.0)
        p = write(
            tmp_path / f"v{i}.nii{'.gz' if gz else ''}",
            data,
            slope=slope,
            inter=inter,
            gz=gz,
            seed=i,
            sform=i % 2,
        )
        got = check(p)
        assert got.dtype == (np.float32 if scaled else dtype)
        for k in (0, shape[-1] - 1, -2):
            check(p, (Ellipsis, k))


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int32, np.float32, np.float64])
@pytest.mark.parametrize("scaled", [False, True])
def test_big_endian(tmp_path, dtype, scaled):
    data = _data((8, 9, 10), dtype, seed=3)
    slope = 2.5 if scaled else 1.0
    for gz in (None, "zlib"):
        p = write(tmp_path / f"be.nii{'.gz' if gz else ''}", data, slope=slope, be=True, gz=gz)
        check(p)
        check(p, (Ellipsis, 4))


def test_nifti2_extension_and_multimember_gzip(tmp_path):
    data = _data((128, 128, 40), np.int16, seed=5)  # 1.3 MB -> two gzip members
    p = write(tmp_path / "m.nii.gz", data, slope=0.5, inter=3.0, gz="members", ext=40)
    assert gzip.decompress(p.read_bytes())[344:348] == b"n+1\x00"
    check(p)
    check(p, (Ellipsis, 39))
    for gz in (None, "zlib"):
        p2 = write(
            tmp_path / f"n2.nii{'.gz' if gz else ''}",
            data[:20, :30],
            version=2,
            gz=gz,
            ext=24,
            sform=1,
        )
        check(p2)
        check(p2, (Ellipsis, -1))
        assert native.read_nifti(str(p2))[0].shape == (20, 30, 40)


def test_affine_paths_match_nibabel(tmp_path):
    data = _data((5, 6, 7), np.int16)
    r = np.random.default_rng(11)
    for i in range(40):
        quat = r.uniform(-1, 1, 3)
        quat = quat / np.linalg.norm(quat) * r.uniform(0, 1)
        write(tmp_path / "q.nii", data, quat=quat, seed=i, qform=1 + i % 4, sform=0)
        check(tmp_path / "q.nii")
    for q, s in [(0, 0), (0, 3), (2, 5)]:  # base affine, sform alone, sform over qform
        write(tmp_path / "f.nii", data, qform=q, sform=s, seed=1)
        check(tmp_path / "f.nii")
    write(tmp_path / "z.nii", data, qform=0, pixdim=(-2.0, 0.0, 4.0))  # load-time pixdim fixes
    check(tmp_path / "z.nii")


@pytest.mark.parametrize("quat", [(-0.0, 0.5, 0.0), (0.0, -0.0, 0.6), (0.3, -0.0, 0.0)])
def test_a_zero_quaternion_component_gives_nibabels_positive_zero(tmp_path, quat):
    # nibabel sums dot(R, diag(vox)) from +0, so a -0 product must not reach the affine bytes.
    write(tmp_path / "z.nii", _data((4, 5, 6), np.int16), quat=quat)
    check(tmp_path / "z.nii")


def test_a_gz_slice_read_inflates_only_up_to_the_slice(tmp_path):
    # Incompressible voxels, so cutting the file in half cuts the volume near its middle.
    data = np.random.default_rng(3).integers(-3000, 3000, (32, 32, 64), dtype=np.int16)
    p = tmp_path / "v.nii.gz"
    write(p, data, gz="zlib")
    whole = p.read_bytes()
    p.write_bytes(whole[: len(whole) // 2])
    first, _ = native.read_nifti(str(p), (Ellipsis, 0))
    np.testing.assert_array_equal(first, data[..., 0])
    with pytest.raises(ValueError, match=r"gzip|truncated"):
        native.read_nifti(str(p), (Ellipsis, 63))
    with pytest.raises(ValueError, match=r"gzip|truncated"):
        native.read_nifti(str(p))


@pytest.mark.parametrize("w2", [0.0, 1e-8, 2e-7, 1e-6])
def test_near_unit_quaternions(tmp_path, w2):
    b, c = np.float32(0.6), np.float32(0.5)
    d = np.float32(math.sqrt(max(0.0, 1 - w2 - float(b) ** 2 - float(c) ** 2)))
    write(tmp_path / "u.nii", _data((4, 5, 6), np.int16), quat=(b, c, d))
    check(tmp_path / "u.nii")


@pytest.mark.parametrize(
    ("slope", "inter"), [(0.0, 5.0), (math.nan, 5.0), (1.0, 5.0), (math.inf, 1.0)]
)
def test_slope_rules(tmp_path, slope, inter):
    p = tmp_path / "s.nii"
    write(p, _data((4, 5, 6), np.int16), slope=slope, inter=inter)
    got = check(p)
    assert got.dtype == (np.float32 if (slope, inter) == (1.0, 5.0) else np.int16)


def test_errors(tmp_path):
    p = write(tmp_path / "e.nii", _data((4, 5, 6), np.int16))
    for bad in [(Ellipsis, True), [Ellipsis, 1], (Ellipsis, 1.5), (None, 1)]:
        with pytest.raises(ValueError, match="selector"):
            native.read_nifti(str(p), bad)
    with pytest.raises(IndexError, match="too many"):
        native.read_nifti(str(p), (0, 1, 2, 3))
    with pytest.raises(IndexError, match="out of range"):
        native.read_nifti(str(p), (Ellipsis, 6))
    with pytest.raises(OSError):
        native.read_nifti(str(tmp_path / "missing.nii"))
    raw = bytearray(p.read_bytes())
    raw[70:72] = np.int16(2048).tobytes()  # complex256: refused, complex64/128 are read
    (tmp_path / "c.nii").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="complex256"):
        native.read_nifti(str(tmp_path / "c.nii"))
    write(tmp_path / "n.nii", _data((4, 5, 6), np.int16), slope=2.0, inter=math.nan)
    with pytest.raises(ValueError, match="scl_inter"):
        native.read_nifti(str(tmp_path / "n.nii"))
    (tmp_path / "t.nii").write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        native.read_nifti(str(tmp_path / "t.nii"))
    for out, exc in [
        (np.empty((4, 5, 6), np.float32, order="F"), ValueError),
        (np.empty((4, 5, 7), np.int16, order="F"), ValueError),
        (np.empty((4, 5, 6), np.int16), ValueError),
    ]:
        with pytest.raises(exc):
            native.read_nifti_into(str(p), out)


def test_into_a_transposed_torch_buffer(tmp_path):
    torch = pytest.importorskip("torch")
    p = write(tmp_path / "t.nii.gz", _data((6, 7, 8), np.int16), slope=0.25, gz="zlib")
    buf = torch.empty((8, 7, 6), dtype=torch.float32)
    native.read_nifti_into(str(p), buf.numpy().T)
    assert_same(buf.numpy().T, decoded_reference(p, None))


# --- planted violations: each must turn the comparison red -------------------------------------


@pytest.fixture
def scaled_cube(tmp_path):
    p = write(tmp_path / "cube.nii", _data((9, 9, 9), np.int16, seed=8), slope=0.1, inter=-3.3)
    return p, native.read_nifti(str(p))[0], decoded_reference(p, None)


def test_plant_float32_scaling(scaled_cube):
    p, _, want = scaled_cube
    stored = np.asarray(nib.load(str(p)).dataobj.get_unscaled())
    planted = np.asfortranarray(stored.astype(np.float32) * np.float32(0.1) + np.float32(-3.3))
    assert not np.array_equal(planted, want), "the plant must differ on this fixture"
    with pytest.raises(AssertionError):
        assert_same(planted, want)


def test_plant_transposed_output(scaled_cube):
    _, got, want = scaled_cube
    with pytest.raises(AssertionError):
        assert_same(np.asfortranarray(got.T), want)  # same cube shape: caught by values
    with pytest.raises(AssertionError):
        assert_same(np.ascontiguousarray(got), want)  # C layout


def test_plant_dropped_swap(tmp_path):
    p = write(tmp_path / "be.nii", _data((6, 7, 8), np.int16, seed=2), be=True)
    got = native.read_nifti(str(p))[0]
    with pytest.raises(AssertionError):
        assert_same(got.byteswap(), decoded_reference(p, None))
    with pytest.raises(AssertionError):
        assert_same(got.view(got.dtype.newbyteorder(">")), decoded_reference(p, None))


def test_a_whole_read_of_a_multi_member_file_checks_the_last_member(tmp_path):
    data = np.random.default_rng(4).integers(-3000, 3000, (16, 16, 8), dtype=np.int16)
    p = tmp_path / "m.nii.gz"
    write(p, data, gz="members")
    np.testing.assert_array_equal(native.read_nifti(str(p))[0], data)
    raw = bytearray(p.read_bytes())
    raw[-6] ^= 0x55  # the last member's CRC
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="gzip"):
        native.read_nifti(str(p))


def test_zero_padding_after_the_stream_is_accepted_even_for_a_tiny_volume(tmp_path):
    # 352 + 64 inflated bytes, fewer than the 540 the header probe asks for.
    data = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    p = tmp_path / "t.nii.gz"
    write(p, data, gz="zlib")
    p.write_bytes(p.read_bytes() + bytes(8))
    np.testing.assert_array_equal(native.read_nifti(str(p))[0], data)
    np.testing.assert_array_equal(native.read_nifti(str(p), (Ellipsis, 1))[0], data[..., 1])


def test_a_read_to_the_volume_end_checks_the_crc_of_a_corrupt_stream(tmp_path):
    """Zeroed deflate bytes inflate to more than ISIZE: the one-shot path declines, and the stream
    path used to stop at the declared end without reaching the CRC. nibabel reads it (pinned)."""
    img = nib.Nifti1Image(np.zeros((64, 64, 64), np.float32), np.eye(4))
    img.header.set_data_offset(352)
    rng = np.random.default_rng(0)
    raw = img.header.binaryblock + b"\0" * 4 + rng.random(64**3).astype("<f4").tobytes()
    gz = bytearray(gzip.compress(raw, compresslevel=1))
    gz[len(gz) // 2 : len(gz) // 2 + 64] = bytes(64)
    p = tmp_path / "z.nii.gz"
    p.write_bytes(bytes(gz))
    with pytest.raises(gzip.BadGzipFile):
        gzip.decompress(bytes(gz))
    for selector in (None, (Ellipsis, 63), (Ellipsis, -1)):
        with pytest.raises(ValueError, match="corrupt gzip"):
            native.read_nifti(str(p), selector)
    native.read_nifti(str(p), (Ellipsis, 0))  # stops before the damage: no CRC reached (pinned)
    nib.load(str(p)).get_fdata()  # nibabel reads exactly the declared bytes and never checks
