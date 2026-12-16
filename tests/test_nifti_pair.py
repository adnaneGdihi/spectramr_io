"""NIfTI ``.hdr``/``.img`` pairs against nibabel, bit for bit; planted violations must turn red.

The oracle is ``nib.load(hdr)`` (``Nifti1Pair`` / ``Nifti2Pair``). A pair is cut from the single-file
fixture of ``test_nifti.write`` so every header field is controlled: the header gets the pair magic
and a ``vox_offset`` of ``pad`` bytes, the ``.img`` is ``pad`` junk bytes then the voxels.
Standalone of the Python reader: run with ``pytest --noconftest``.
"""

import gzip
import shutil

import nibabel as nib
import numpy as np
import pytest
from test_nifti import _data, write
from test_nifti_selector import same, selectors

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
from spectramr_io.nifti_proxy import NiftiProxy  # noqa: E402

SHAPE = (5, 6, 7)


def make_pair(tmp, data, *, version=1, be=False, slope=1.0, inter=0.0, gz=False, pad=0, name="v"):
    """``(hdr, img)`` paths of a pair holding ``data``; ``gz`` writes ``.hdr.gz``/``.img.gz``."""
    nii = write(tmp / f"{name}_src.nii", data, slope=slope, inter=inter, version=version, be=be)
    raw, size, end = nii.read_bytes(), 348 if version == 1 else 540, ">" if be else "<"
    head = bytearray(raw[:size])
    if version == 1:
        head[344:348] = b"ni1\0"
        head[108:112] = np.array(pad, end + "f4").tobytes()
    else:
        head[4:8] = b"ni2\0"
        head[168:176] = np.array(pad, end + "i8").tobytes()
    img = b"\x7f" * pad + raw[size + 4 :]
    ext = ".gz" if gz else ""
    hdr_path, img_path = tmp / f"{name}.hdr{ext}", tmp / f"{name}.img{ext}"
    for path, blob in ((hdr_path, bytes(head)), (img_path, img)):
        path.write_bytes(gzip.compress(blob, 6, mtime=0) if gz else blob)
    return hdr_path, img_path


def assert_meta(meta, img):
    assert np.asarray(meta["affine"]).tobytes() == np.asarray(img.affine, np.float64).tobytes()
    assert tuple(meta["shape_on_disk"]) == img.shape
    assert tuple(meta["spacing"]) == tuple(float(z) for z in img.header.get_zooms())
    assert np.dtype(meta["disk_dtype"]) == img.header.get_data_dtype()


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32])
@pytest.mark.parametrize("scaling", [None, (0.37, -12.5)], ids=str)
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("gz", [False, True])
def test_pair_equals_nibabel(tmp_path, dtype, scaling, version, be, gz):
    slope, inter = scaling or (1.0, 0.0)
    data = _data(SHAPE, dtype, seed=version)
    for pad in (0, 24):
        hdr, img_path = make_pair(
            tmp_path, data, version=version, be=be, slope=slope, inter=inter, gz=gz, pad=pad
        )
        img = nib.load(str(hdr), mmap=False)
        assert isinstance(img, nib.Nifti1Pair if version == 1 else nib.Nifti2Pair)
        fdata32 = np.asarray(img.get_fdata(dtype=np.float32))
        for p in (hdr, img_path):  # either file names the pair
            for sel in selectors(SHAPE):
                want = np.asarray(img.dataobj[sel if sel is not None else ...])
                if scaling is None:
                    got, meta = native.read_nifti(str(p), sel)
                    same(got, want.astype(want.dtype.newbyteorder("=")))  # native-endian by design
                    got, _ = native.read_nifti(str(p), sel, dtype="float64")
                    same(got, np.asarray(img.get_fdata())[sel if sel is not None else ...])
                else:
                    got, meta = native.read_nifti(str(p), sel, dtype="float64")
                    same(got, want)
                    got, _ = native.read_nifti(str(p), sel, dtype="float32")
                    same(got, fdata32[sel if sel is not None else ...])
            assert_meta(meta, img)
            header_only = native.read_nifti_header(str(p))
            assert_meta(header_only, img)
            assert header_only.keys() >= {"scl_slope", "scl_inter", "scaling_applied"}
            out = np.empty(SHAPE, np.float64, order="F")
            native.read_nifti_into(str(p), out, None, dtype="float64")
            same(out, np.asarray(img.get_fdata()))


@pytest.mark.parametrize("gz", [False, True])
def test_proxy_reads_pairs(tmp_path, gz):
    data = _data(SHAPE, np.int16, seed=3)
    hdr, img_path = make_pair(tmp_path, data, slope=0.5, inter=2.0, gz=gz, pad=8)
    img = nib.load(str(hdr), mmap=False)
    for p in (hdr, img_path):
        proxy = NiftiProxy(p, dtype="float64")
        assert proxy.shape == img.shape and proxy.dtype == img.header.get_data_dtype()
        assert proxy.affine.tobytes() == np.asarray(img.affine, np.float64).tobytes()
        assert (proxy.scl_slope, proxy.scl_inter) == (0.5, 2.0)
        for sel in selectors(SHAPE):
            same(proxy[sel], np.asarray(img.dataobj[sel if sel is not None else ...]))
        same(proxy.get_fdata(), np.asarray(img.get_fdata()))
        same(np.asarray(proxy), np.asarray(img.get_fdata()))


def test_a_pair_header_in_a_single_file_name_still_raises(tmp_path):
    hdr, _ = make_pair(tmp_path, _data(SHAPE, np.int16))
    shutil.copy(hdr, tmp_path / "single.nii")
    with pytest.raises(ValueError, match="pairs"):
        native.read_nifti(str(tmp_path / "single.nii"))


def test_missing_sibling_and_unsupported_names_raise(tmp_path):
    hdr, img = make_pair(tmp_path, _data(SHAPE, np.int16))
    img.rename(tmp_path / "moved.img")
    for p in (hdr, tmp_path / "moved.img"):
        with pytest.raises(OSError, match=r"does not exist"):
            native.read_nifti(str(p))
    with pytest.raises(OSError, match=r"does not exist"):
        native.read_nifti_header(str(tmp_path / "moved.img"))
    # nibabel reads a header without the .img, and so does a header-only read of the .hdr.
    assert tuple(native.read_nifti_header(str(hdr))["shape_on_disk"]) == (5, 6, 7)
    hdr2, _ = make_pair(tmp_path, _data(SHAPE, np.int16), name="w")
    shutil.copy(hdr2, tmp_path / "w.hdr.bz2")
    with pytest.raises(ValueError, match="gzip"):
        native.read_nifti(str(tmp_path / "w.hdr.bz2"))


def test_mismatched_sizes_and_foreign_magic_raise(tmp_path):
    data = _data(SHAPE, np.int16)
    hdr, img = make_pair(tmp_path, data)
    img.write_bytes(img.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        native.read_nifti(str(hdr))
    # Extra trailing bytes are fine: nibabel reads the first shape-many voxels too.
    img.write_bytes(img.read_bytes() + b"\0" * 9)
    same(native.read_nifti(str(hdr))[0], np.asarray(nib.load(str(hdr), mmap=False).dataobj[...]))
    # A single-file `n+1` header under a .hdr name, and an Analyze 7.5 header (no magic), raise.
    for magic in (b"n+1\0", b"\0\0\0\0"):
        h2, _ = make_pair(tmp_path, data, name=f"m{magic[0]}")
        raw = bytearray(h2.read_bytes())
        raw[344:348] = magic
        h2.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="pair header"):
            native.read_nifti(str(h2))
        with pytest.raises(ValueError, match="pair header"):
            native.read_nifti_header(str(h2))
    assert not isinstance(nib.load(str(h2)), nib.Nifti1Pair)  # nibabel falls back to Analyze


def test_planted_wrong_endianness_and_swapped_sibling_turn_the_comparison_red(tmp_path):
    data = _data(SHAPE, np.int16, seed=5)
    hdr, img = make_pair(tmp_path, data)
    want = np.asarray(nib.load(str(hdr), mmap=False).dataobj[...])
    same(native.read_nifti(str(hdr))[0], want)  # the unplanted read passes
    img.write_bytes(np.frombuffer(img.read_bytes(), "<i2").byteswap().tobytes())
    with pytest.raises(AssertionError):  # voxels in the other byte order than the header says
        same(native.read_nifti(str(hdr))[0], want)
    _, other_img = make_pair(tmp_path, _data(SHAPE, np.int16, seed=6), name="o")
    shutil.copy(other_img, img)  # the sibling of another pair
    with pytest.raises(AssertionError):
        same(native.read_nifti(str(hdr))[0], want)
