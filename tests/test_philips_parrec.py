"""PAR/REC reader against nibabel on the Philips files nibabel ships (headers of real scans)."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first")
nib = pytest.importorskip("nibabel")
parrec = pytest.importorskip("nibabel.parrec")

DATA = Path(nib.__file__).parent / "tests" / "data"
REAL = DATA / "phantom_EPI_asc_CLEAR_2_1.PAR"
pytestmark = pytest.mark.skipif(not REAL.exists(), reason="nibabel without its test data")
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _nibabel(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parrec.load(str(path), permit_truncated=True, **kw)


def _with_rec(tmp_path, par, seed=0):
    """A copy of a shipped header with random pixels of the size it declares."""
    with par.open(encoding="utf-8", errors="replace") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, images = parrec.parse_PAR_header(f)
    x, y = images["recon resolution"][0]
    bits = images["image pixel size"][0]
    pixels = np.random.default_rng(seed).integers(0, 2**bits, (len(images), y, x))
    out = tmp_path / par.name
    out.write_bytes(par.read_bytes())
    out.with_suffix(".REC").write_bytes(pixels.astype(f"<u{bits // 8}").tobytes())
    return out, pixels, images


@pytest.mark.parametrize("scaling", ["dv", "fp"])
def test_a_scanner_file_equals_nibabel(scaling):
    got, a = sio.load(REAL, scaling=scaling)
    want = _nibabel(REAL, scaling=scaling)
    np.testing.assert_allclose(got, want.get_fdata(), rtol=1e-14)
    np.testing.assert_allclose(a["affine"], LPS @ want.affine, atol=1e-9)
    np.testing.assert_allclose(a["spacing"], want.header.get_zooms()[:3])
    assert a["volumes"]["repetition"] == (1, 2, 3) and a["version"] == "V4.2"
    assert a["protocol_name"] == "EPI_asc CLEAR" and a["repetition_time_ms"] == (2000.0,)
    raw = sio.read_parrec(REAL, rescale=False)[0]
    np.testing.assert_array_equal(raw, np.asarray(want.dataobj.get_unscaled()))


@pytest.mark.parametrize("name", sorted(p.name for p in DATA.glob("*.PAR")) or ["none"])
def test_real_headers_equal_nibabel(tmp_path, name):
    path = _with_rec(tmp_path, DATA / name)[0]
    truncated = name == "phantom_truncated.PAR"
    if truncated:
        with pytest.raises(ValueError, match="3 dynamics but announces 4"):
            sio.read_parrec(path)
    if name == "ASL_3D_Multiecho.PAR":  # 96 rows cut from a header of more images
        with pytest.raises(ValueError, match="index in REC file"):
            sio.read_parrec(path)
        return
    got, a = sio.read_parrec(path, permit_truncated=truncated)
    if name == "NA.PAR":  # three orientations, which nibabel stacks as one
        return
    # Without strict_sort nibabel mixes the echoes of slices stored out of order.
    want = _nibabel(path, strict_sort=name == "T1_dual_echo.PAR")
    data = want.get_fdata()
    np.testing.assert_allclose(got, data[..., None] if data.ndim == 3 else data, rtol=1e-13)
    np.testing.assert_allclose(a["affine"], LPS @ want.affine, atol=1e-6)


def test_the_declared_index_places_each_image(tmp_path):
    path, pixels, images = _with_rec(tmp_path, REAL)
    order = np.random.default_rng(3).permutation(len(images))
    rows = iter(order)
    text = re.sub(
        r"^(  \d   1    \d  1 0 2)  +\d+(?=  16 )",
        lambda m: f"{m[1]} {next(rows)}",
        path.read_text(),
        flags=re.M,
    )
    assert next(rows, None) is None
    path.write_text(text)
    got = sio.read_parrec(path, rescale=False)[0]
    want = pixels[order].reshape(3, 9, 64, 64).transpose(3, 2, 1, 0)
    np.testing.assert_array_equal(got, want)


def test_images_of_several_orientations_have_no_affine(tmp_path):
    a = sio.read_parrec(_with_rec(tmp_path, DATA / "NA.PAR")[0])[1]
    assert a["affine"] is None and a["spacing"] is None


def test_selection_matches_numpy_indexing():
    full = sio.read_parrec(REAL)[0]
    for sel in [(Ellipsis, 1), (3, slice(None, None, -5), 2), (slice(2, 9), slice(4), -1, 0), 7]:
        np.testing.assert_array_equal(sio.read_parrec(REAL, selector=sel)[0], full[sel])


def _edit(tmp_path, pattern, new, count=1):
    path = _with_rec(tmp_path, REAL)[0]
    path.write_text(re.sub(pattern, new, path.read_text(), count=count, flags=re.M))
    return path


def test_corrupt_headers_raise(tmp_path):
    row = r"^  1   1    1  1 0 2     0  16    62   64   64"
    for i, (pattern, new, exc) in enumerate(
        [
            (r"V4\.2", "V3", NotImplementedError),
            (r"image export tool", "tool", ValueError),
            (row, "  1   1    1  1 0 2     1  16    62   64   64", ValueError),
            (row, "  1   1    1  1 0 2    -1  16    62   64   64", ValueError),
            (row, "  1   1    1  1 0 2     0  16    62   64   63", NotImplementedError),
            (row, "  1   1    1  1 0 2     0  99    62   64   64", NotImplementedError),
            (row, "  1   1    1  1 0 2     0  16    62   64", ValueError),
            (row, "  2   1    1  1 0 2     0  16    62   64   64", ValueError),
            (r"^  9 .*\n", "", ValueError),
        ]
    ):
        folder = tmp_path / str(i)
        folder.mkdir()
        with pytest.raises(exc):
            sio.read_parrec(_edit(folder, pattern, new))


def test_a_size_no_file_can_hold_raises(tmp_path):
    path = _with_rec(tmp_path, REAL)[0]
    huge = path.read_text().replace("   64   64 ", " 4000000000 4000000000 ")
    path.write_text(huge)
    with pytest.raises(ValueError, match="bytes"):
        sio.read_parrec(path)
    path.write_bytes(REAL.read_bytes())
    rec = path.with_suffix(".REC")
    rec.write_bytes(rec.read_bytes()[:-1])
    with pytest.raises(ValueError, match="221183"):
        sio.read_parrec(path)
    with pytest.raises(ValueError, match="scaling"):
        sio.read_parrec(path, scaling="pv")
