"""``NiftiProxy`` against nibabel's ``ArrayProxy``, plus the byte and memory budget of a lazy read.

Host-side file I/O: no device path. Standalone of the Python reader: run with ``pytest --noconftest``.
The budget tests measure ``rchar`` (bytes the process asked ``read``/``pread`` for) and the
planted whole-volume read must turn them red.
"""

import gzip
import resource
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from test_nifti import _data, write

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
from spectramr_io.nifti_proxy import NiftiProxy  # noqa: E402

SELECTORS = [
    (Ellipsis, 2),
    (slice(None), slice(1, 4), 3),
    (1, slice(None, None, 2), Ellipsis),
    (slice(2, 5),),
    (3,),
    (Ellipsis,),
]


def _rchar() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("rchar:"):
            return int(line.split()[1])
    raise RuntimeError("no rchar")


def _pair(tmp_path, dtype, slope, inter, gz=None):
    data = _data((6, 7, 8), dtype, seed=3)
    p = write(tmp_path / f"v.nii{'.gz' if gz else ''}", data, slope=slope, inter=inter, gz=gz, sform=2)
    return p, nib.load(str(p), mmap=False)


@pytest.mark.parametrize("gz", [None, "zlib"])
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
@pytest.mark.parametrize(("slope", "inter"), [(1.0, 0.0), (0.37, -12.5)])
def test_header_fields_equal_nibabel(tmp_path, gz, dtype, slope, inter):
    p, img = _pair(tmp_path, dtype, slope, inter, gz)
    prox = NiftiProxy(p)
    assert prox.shape == img.dataobj.shape and prox.ndim == len(img.shape)
    assert prox.dtype == img.header.get_data_dtype() and prox.dtype.str == img.header.get_data_dtype().str
    assert prox.affine.tobytes() == img.affine.tobytes()
    assert prox.zooms == tuple(img.header.get_zooms())
    assert (prox.scl_slope, prox.scl_inter) == (float(img.dataobj.slope), float(img.dataobj.inter))
    assert prox.header["qform_code"] == int(img.header["qform_code"])
    assert prox.header["sform_code"] == int(img.header["sform_code"])


@pytest.mark.parametrize("gz", [None, "zlib"])
@pytest.mark.parametrize("sel", SELECTORS)
@pytest.mark.parametrize(("dtype", "slope", "inter"), [(np.int16, 1.0, 0.0), (np.int16, 0.37, -12.5), (np.float32, 2.0, 1.0)])
def test_indexing_equals_dataobj(tmp_path, gz, sel, dtype, slope, inter):
    p, img = _pair(tmp_path, dtype, slope, inter, gz)
    got = NiftiProxy(p, dtype="float64")[sel]
    want = img.get_fdata(dtype=np.float64)[sel]
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes()
    if slope == 1.0 and inter == 0.0:
        raw = NiftiProxy(p)[sel]
        ref = np.asarray(img.dataobj[sel])
        assert raw.dtype == ref.dtype and np.ascontiguousarray(raw).tobytes() == np.ascontiguousarray(ref).tobytes()


def test_get_fdata_and_array_equal_nibabel(tmp_path):
    p, img = _pair(tmp_path, np.int16, 0.37, -12.5)
    prox = NiftiProxy(p)
    for name, np_dtype in [("float64", np.float64), ("float32", np.float32)]:
        assert prox.get_fdata(np_dtype).tobytes() == img.get_fdata(dtype=np_dtype).tobytes()
        assert NiftiProxy(p, dtype=name).__array__().tobytes() == img.get_fdata(dtype=np_dtype).tobytes()
    assert np.asarray(prox, dtype=np.float64).shape == img.shape


def test_header_is_read_only_and_array_honours_copy(tmp_path):
    p, _ = _pair(tmp_path, np.int16, 0.37, -12.5)
    prox = NiftiProxy(p)
    for arr in (prox.affine, prox.header["affine"]):
        with pytest.raises(ValueError):
            arr[0, 0] = 9.0
    assert prox.affine.tobytes() == NiftiProxy(p).affine.tobytes()
    assert np.array(prox, copy=False).dtype == np.float32
    assert np.asarray(prox, dtype=np.float32, copy=False).dtype == np.float32
    assert np.array(prox, dtype=np.float64, copy=True).dtype == np.float64
    with pytest.raises(ValueError):
        np.array(prox, dtype=np.float64, copy=False)


def test_unknown_dtype_and_selector_raise(tmp_path):
    p, _ = _pair(tmp_path, np.int16, 1.0, 0.0)
    with pytest.raises(ValueError):
        NiftiProxy(p, dtype="int16")[...]  # read_nifti is the one dtype validator
    with pytest.raises(ValueError):
        NiftiProxy(p).get_fdata("float16")
    with pytest.raises((IndexError, ValueError, TypeError)):
        NiftiProxy(p)[99]
    with pytest.raises((ValueError, OSError)):
        NiftiProxy(tmp_path / "missing.nii")


def _huge(tmp_path, shape=(1024, 1024, 1024), dtype=np.float32):
    """A sparse ``.nii`` of 4 GiB: only the header and the extension flag are real bytes."""
    h = nib.Nifti1Header()
    h.set_data_shape(shape)
    h.set_data_dtype(dtype)
    h.set_data_offset(352)
    p = tmp_path / "huge.nii"
    with p.open("wb") as f:
        f.write(h.binaryblock + b"\0" * 4)
        f.truncate(352 + int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return p


def test_a_probe_of_a_huge_file_reads_only_the_header(tmp_path):
    p = _huge(tmp_path)
    before, rss = _rchar(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    prox = NiftiProxy(p)
    assert prox.shape == (1024, 1024, 1024)
    assert _rchar() - before <= 4096
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss < 16 * 1024  # KiB


def test_indexing_reads_only_the_region(tmp_path):
    p = _huge(tmp_path)
    prox = NiftiProxy(p)
    before = _rchar()
    out = prox[:, :, 5]  # one slice: 1024 * 1024 floats gathered from strided runs of 4 bytes
    assert out.shape == (1024, 1024)
    assert _rchar() - before <= 4 * out.size * 2 + 4096
    before = _rchar()
    assert prox[..., :2].shape == (1024, 1024, 2)
    assert _rchar() - before <= 4 * 1024 * 1024 * 2 * 2 + 4096


def test_a_gzip_probe_inflates_only_the_header(tmp_path):
    p = tmp_path / "v.nii.gz"
    img = nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), None)
    img.header.set_data_offset(352)
    raw = img.header.binaryblock + b"\0" * 4 + np.random.default_rng(0).random(64**3).astype("<f4").tobytes()
    img.header.set_data_shape((64, 64, 64))
    raw = img.header.binaryblock + b"\0" * 4 + raw[352:]
    gz = gzip.compress(raw, compresslevel=1)
    p.write_bytes(gz[: len(gz) // 2])  # ends past the header: only a header-only read can succeed
    assert NiftiProxy(p).shape == (64, 64, 64)
    with pytest.raises(ValueError):
        NiftiProxy(p)[...]


@pytest.mark.parametrize("probe", ["whole_volume_read"])
def test_planted_whole_volume_read_turns_the_budget_red(tmp_path, probe):
    """A probe that decodes the volume must fail the same bound the real probe passes."""
    p = _huge(tmp_path, shape=(256, 256, 256))
    before = _rchar()
    native.read_nifti(str(p))
    assert _rchar() - before > 4096
