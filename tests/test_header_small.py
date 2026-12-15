"""``spectramr_io.header`` and ``read.list_mat`` / ``read.read_morph_data`` against goldens
frozen from nibabel, scipy and h5py (``goldens/gen_header_golden.py``). Standalone: run with
``pytest --noconftest`` (the shared conftest imports spectramr).

Pinned differences: ``apply_affine`` and an oblique canonical affine agree to 1e-12 (nibabel
multiplies through BLAS); a rank-deficient affine raises where nibabel drops the axis; a morph
file shorter than its header raises where nibabel returns the short array.
"""

import json

import numpy as np
import pytest
from _golden import Golden, same_bits

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io import header, read  # noqa: E402

HEAD = Golden("io_header")
CASES = HEAD.out_cases("codes")
EXACT = [c for c in CASES if c.startswith("signed")]


def test_the_submodules_forward_the_core():
    assert header.axcodes is native.axcodes and read.list_mat is native.list_mat
    assert read.read_nifti is native.read_nifti and read.read_morph_data is native.read_morph_data


@pytest.mark.parametrize("case", CASES)
def test_axcodes_equal_nibabel(case):
    assert header.axcodes(HEAD.out("aff", case)) == tuple(HEAD.out("codes", case))


@pytest.mark.parametrize("case", CASES)
def test_canonical_equals_as_closest_canonical(case):
    data, aff = HEAD.out("data", case), HEAD.out("aff", case)
    got, got_aff = header.canonical(data, aff)
    assert same_bits(got, HEAD.out("canon_data", case))
    want = HEAD.out("canon_aff", case)
    assert got_aff.dtype == np.float64 and got_aff.shape == (4, 4)
    if case in EXACT:
        assert same_bits(got_aff, want)
    np.testing.assert_allclose(got_aff, want, rtol=1e-12, atol=1e-12)


def test_canonical_of_ras_returns_the_array_itself_and_views_otherwise():
    ras = HEAD.out("aff", "signed00")
    data = np.arange(60).reshape(3, 4, 5)
    assert header.canonical(data, ras)[0] is data
    lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    out, _ = header.canonical(data, lps)
    assert np.shares_memory(out, data) and np.array_equal(out, data[::-1, ::-1])


APPLY = [c for c in HEAD.out_cases("applied") if c != "rect" and c != "two_d"]


@pytest.mark.parametrize("case", APPLY)
def test_apply_affine_equals_nibabel(case):
    got = header.apply_affine(HEAD.out("aff", f"apply_{case}"), HEAD.out("pts", case))
    want = HEAD.out("applied", case)
    assert got.dtype == np.float64 and got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    if case == "exact":
        assert same_bits(got, want)


def test_apply_affine_non_square_and_ignored_bottom_row():
    got = header.apply_affine(HEAD.out("aff", "apply_2d"), HEAD.out("pts", "two_d"))
    np.testing.assert_allclose(got, HEAD.out("applied", "two_d"), rtol=1e-12)
    aff = HEAD.out("aff", "apply_p1").copy()
    aff[3] = 9.0  # the bottom row is ignored, as nibabel does
    rect = header.apply_affine(aff, HEAD.out("pts", "rect"))
    np.testing.assert_allclose(rect, HEAD.out("applied", "rect"), rtol=1e-12)
    pts = HEAD.out("pts", "rect")
    # A 3x4 affine is (m+1)x(n+1) with m=2: the first two rows map the three coordinates to two.
    got = header.apply_affine(aff[:3], pts)
    assert got.shape == (7, 2)
    np.testing.assert_allclose(got, pts @ aff[:2, :3].T + aff[:2, 3], rtol=1e-12)
    nib = pytest.importorskip("nibabel", reason="the direct nibabel comparison needs nibabel")
    # nibabel takes (N, N) only: embed the two rows in a 4x4 and keep the two outputs it defines.
    square = np.vstack([aff[:2], np.zeros((1, 4)), aff[3:]])
    np.testing.assert_allclose(got, nib.affines.apply_affine(square, pts)[:, :2], rtol=1e-12)


def test_planted_header_errors():
    eye = np.eye(4)
    with pytest.raises(ValueError, match="4x4"):
        header.axcodes(np.eye(3))
    bad = eye.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        header.axcodes(bad)
    flat = np.diag([1.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="rank deficient"):
        header.axcodes(flat)
    with pytest.raises(ValueError, match="rank deficient"):
        header.canonical(np.zeros((2, 3, 4)), flat)
    with pytest.raises(ValueError, match="3-D or 4-D"):
        header.canonical(np.zeros((3, 4)), eye)
    with pytest.raises(ValueError, match="pts must end in 3"):
        header.apply_affine(eye, np.zeros((5, 2)))
    with pytest.raises(ValueError, match="2-D affine"):
        header.apply_affine(np.eye(4)[0], np.zeros(3))


MATS = Golden("io_mat_list")


@pytest.mark.parametrize("case", MATS.cases)
def test_list_mat_equals_whosmat(tmp_path, case):
    path = MATS.materialize(case, tmp_path)
    got = [(n, tuple(s), c) for n, s, c in read.list_mat(str(path))]
    want = [(n, tuple(s), c) for n, s, c in json.loads(MATS.out("whos", case).item())]
    assert got == want


def test_list_mat_errors_name_the_file(tmp_path):
    with pytest.raises(OSError):
        read.list_mat(str(tmp_path / "missing.mat"))
    junk = tmp_path / "junk.mat"
    junk.write_bytes(b"not a mat file")
    with pytest.raises(ValueError, match="junk.mat"):
        read.list_mat(str(junk))
    raw = MATS.materialize("v5_plain", tmp_path).read_bytes()
    cut = tmp_path / "cut.mat"
    cut.write_bytes(raw[:200])
    with pytest.raises(ValueError):
        read.list_mat(str(cut))


MORPH = Golden("io_morph")


@pytest.mark.parametrize("case", MORPH.out_cases("values"))
def test_read_morph_data_equals_nibabel(tmp_path, case):
    got = read.read_morph_data(str(MORPH.materialize(case, tmp_path)))
    assert same_bits(got, MORPH.out("values", case))


def test_read_morph_data_refuses_short_and_missing_files(tmp_path):
    path = MORPH.materialize("truncated", tmp_path)
    with pytest.raises(ValueError, match=r"truncated\.curv.*declares 10 vertices"):
        read.read_morph_data(str(path))
    path.write_bytes(b"\xff\xff")
    with pytest.raises(ValueError, match="magic"):
        read.read_morph_data(str(path))
    with pytest.raises(OSError):
        read.read_morph_data(str(tmp_path / "none.curv"))
