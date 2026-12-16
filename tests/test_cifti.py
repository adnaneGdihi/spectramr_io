"""``read_cifti`` against ``np.asarray(nib.load(p).get_fdata(), dtype=np.float32)``, bit for bit:
the shape nibabel gives each dense type, scaling and its rounding order, ``.nii.gz``; the CIFTI-2
checks nibabel does not make."""

import gzip

import nibabel as nib
import numpy as np
import pytest
from nibabel import cifti2 as c2
from nibabel.cifti2 import BrainModelAxis, ScalarAxis, SeriesAxis

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

N = 11


def _bm():
    return BrainModelAxis.from_mask(np.ones(N, bool), name="CortexLeft")


def _oracle(path):
    # nibabel cannot open a gzipped CIFTI by name, so its bytes are inflated first.
    if str(path).endswith(".gz"):
        img = c2.Cifti2Image.from_bytes(gzip.decompress(path.read_bytes()))
    else:
        img = c2.Cifti2Image.from_filename(str(path))
    return np.asarray(img.get_fdata(), dtype=np.float32)


def _same(got, want):
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(want).view(np.uint32))


def _save(path, rows, axis, dtype="f4", seed=0, scale=1.0, matrix=None):
    r = np.random.default_rng(seed)
    cols = _bm() if matrix is None else matrix
    data = (r.standard_normal((rows, len(cols))) * scale).astype("f4")
    img = c2.Cifti2Image(data, c2.Cifti2Header.from_axes((axis, cols)))
    img.set_data_dtype(dtype)
    img.to_filename(str(path))
    return data


CASES = {
    "dscalar": (".dscalar.nii", 3, ScalarAxis(["a", "b", "c"])),
    "single": (".dscalar.nii", 1, ScalarAxis(["a"])),
    "dtseries": (".dtseries.nii", 5, SeriesAxis(0.0, 0.72, 5)),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", ["f4", "f8", "i2", "u1", "i4"])
def test_matches_nibabel(tmp_path, case, dtype):
    ext, rows, axis = CASES[case]
    p = tmp_path / ("x" + ext)
    _save(p, rows, axis, dtype=dtype, scale=60.0)
    got = native.read_cifti(p)
    want = _oracle(p)
    _same(got, want)
    assert got.shape == (rows, N)
    assert got.flags["F_CONTIGUOUS"]


def test_gzip_matches_nibabel(tmp_path):
    p = tmp_path / "x.dtseries.nii"
    _save(p, 5, SeriesAxis(0.0, 0.72, 5), dtype="i2", scale=40.0)
    z = tmp_path / "x.dtseries.nii.gz"
    z.write_bytes(gzip.compress(p.read_bytes()))
    _same(native.read_cifti(z), _oracle(z))
    _same(native.read_cifti(z), native.read_cifti(p))


def test_scaled_integers_round_as_nibabel_does(tmp_path):
    p = tmp_path / "s.dscalar.nii"
    _save(p, 4, ScalarAxis(list("abcd")), dtype="i2", seed=3, scale=1234.5)
    h = nib.load(str(p)).nifti_header
    assert h["scl_slope"] != 1.0 or h["scl_inter"] != 0.0
    _same(native.read_cifti(p), _oracle(p))


def test_dense_connectivity_is_two_dimensional(tmp_path):
    p = tmp_path / "x.dconn.nii"
    _save(p, N, _bm())
    got = native.read_cifti(p)
    assert got.shape == (N, N)
    _same(got, _oracle(p))


def test_rows_are_the_first_axis(tmp_path):
    p = tmp_path / "x.dscalar.nii"
    data = _save(p, 3, ScalarAxis(["a", "b", "c"]))
    assert np.array_equal(native.read_cifti(p), data)


def test_matches_what_the_consumer_calls(tmp_path):
    p = tmp_path / "x.dtseries.nii"
    _save(p, 5, SeriesAxis(0.0, 1.0, 5))
    assert np.array_equal(
        native.read_cifti(p), np.asarray(nib.load(str(p)).get_fdata(), dtype=np.float32)
    )


def test_a_file_without_cifti_2_raises_where_nibabel_raises(tmp_path):
    p = tmp_path / "plain.nii"
    nib.Nifti2Image(np.zeros((1, 1, 1, 1, 2, 3), "f4"), np.eye(4)).to_filename(str(p))
    with pytest.raises(ValueError):
        c2.Cifti2Image.from_filename(str(p))
    with pytest.raises(ValueError, match="no CIFTI-2 extension"):
        native.read_cifti(p)
    q = tmp_path / "one.nii"
    nib.Nifti1Image(np.zeros((1, 1, 1, 1, 2, 3), "f4"), np.eye(4)).to_filename(str(q))
    with pytest.raises(ValueError, match="NIfTI-2"):
        native.read_cifti(q)


def test_cifti_version_1_raises(tmp_path):
    p = tmp_path / "x.dscalar.nii"
    _save(p, 1, ScalarAxis(["a"]))
    raw = p.read_bytes()
    assert raw.count(b'Version="2.0"') == 1
    q = tmp_path / "v1.dscalar.nii"
    q.write_bytes(raw.replace(b'Version="2.0"', b'Version="1.0"'))
    with pytest.raises(ValueError):
        nib.load(str(q))
    with pytest.raises(ValueError, match="Version"):
        native.read_cifti(q)


def test_truncated_and_missing_files_raise(tmp_path):
    p = tmp_path / "x.dscalar.nii"
    _save(p, 2, ScalarAxis(["a", "b"]))
    q = tmp_path / "t.dscalar.nii"
    q.write_bytes(p.read_bytes()[:-8])
    with pytest.raises(ValueError):
        native.read_cifti(q)
    with pytest.raises(OSError):
        native.read_cifti(tmp_path / "none.nii")
