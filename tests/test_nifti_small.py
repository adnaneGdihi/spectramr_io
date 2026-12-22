"""``read.read_nifti`` from an in-memory buffer and ``write.write_nifti(pair=True)`` against
goldens frozen from nibabel (``goldens/gen_nifti_io_golden.py``): ``Nifti1Image.from_bytes`` and
``Nifti1Pair`` saved to ``.hdr``/``.img``. Standalone: run with ``pytest --noconftest``.

Pinned differences: gzip buffers are accepted (nibabel needs them inflated); scaled data comes
back float32 where nibabel gives float64; an oblique affine's float32 quaternion bytes
(256..268 of the header) may differ from nibabel's and nothing read back depends on them.
"""

import gzip
import json

import numpy as np
import pytest
from _golden import Golden, same_bits

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io import read, write

BYTES = Golden("io_nifti_bytes")
PAIR = Golden("io_nifti_pair")
SCALED = {"scaled_i2", "slope_f4"}
QUAT = slice(256, 268)
OBLIQUE_PAIRS = {"f4_oblique"}


def _raw(case: str) -> bytes:
    return BYTES._files[case]["x.nii"]


@pytest.mark.parametrize("case", BYTES.cases)
@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview, gzip.compress], ids=lambda f: f.__name__)
def test_buffer_equals_from_bytes(case, wrap):
    got, meta = read.read_nifti(wrap(_raw(case)))
    want = BYTES.out("data", case)
    if case in SCALED:
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-6, atol=1e-6)
    else:
        assert same_bits(got, want)
    assert np.array_equal(meta["affine"], BYTES.out("affine", case))
    assert np.allclose(meta["spacing"], BYTES.out("zooms", case))
    assert meta["shape_on_disk"] == want.shape


def test_buffer_equals_the_file_reader(tmp_path):
    for case in BYTES.cases:
        path = tmp_path / f"{case}.nii"
        path.write_bytes(_raw(case))
        (a, am), (b, bm) = read.read_nifti(path), read.read_nifti(_raw(case))
        assert same_bits(a, b) and am.keys() == bm.keys()


def test_buffer_selector_reads_the_last_axis_index():
    got, _ = read.read_nifti(_raw("f4_4d"), (Ellipsis, 2))
    assert same_bits(got, BYTES.out("data", "f4_4d")[..., 2])


def test_planted_buffer_errors():
    raw = _raw("i2_3d")
    with pytest.raises(ValueError, match="header"):
        read.read_nifti(raw[:100])
    with pytest.raises(ValueError):
        read.read_nifti(raw[:-2])
    pair = bytearray(raw)
    pair[344:348] = b"ni1\0"
    with pytest.raises(ValueError, match="pair"):
        read.read_nifti(bytes(pair))
    with pytest.raises(ValueError, match="gzip"):
        read.read_nifti(b"\x1f\x8b\x08garbage")
    with pytest.raises(ValueError):
        read.read_nifti(b"")
    with pytest.raises(TypeError, match="path or a bytes-like"):
        read.read_nifti(3.5)


def _pair_files(case, tmp_path):
    folder = PAIR.materialize(case, tmp_path)
    return (folder / "x.hdr").read_bytes(), (folder / "x.img").read_bytes()


def _masked(raw: bytes, case: str) -> bytes:
    return raw[: QUAT.start] + raw[QUAT.stop :] if case in OBLIQUE_PAIRS else raw


@pytest.mark.parametrize("case", PAIR.cases)
@pytest.mark.parametrize("name", ["x.hdr", "x.img"])
def test_pair_bytes_equal_nibabel(tmp_path, case, name):
    meta = json.loads(PAIR.out("meta", case).item())
    out = tmp_path / "out"
    out.mkdir()
    write.write_nifti(
        out / name,
        PAIR.out("array", case),
        PAIR.out("affine", case),
        pair=True,
        recipe=meta["recipe"],
        vector=meta["vector"],
    )
    want_hdr, want_img = _pair_files(case, tmp_path)
    assert _masked((out / "x.hdr").read_bytes(), case) == _masked(want_hdr, case)
    assert (out / "x.img").read_bytes() == want_img
    assert sorted(p.name for p in out.iterdir()) == ["x.hdr", "x.img"]


def test_pair_gzip_inflates_to_the_pair_bytes_and_reads_back(tmp_path):
    case = "f4_eye_4d"
    write.write_nifti(
        tmp_path / "v.img.gz", PAIR.out("array", case), PAIR.out("affine", case), pair=True,
        gzip_level=1,
    )
    hdr = gzip.decompress((tmp_path / "v.hdr.gz").read_bytes())
    img = gzip.decompress((tmp_path / "v.img.gz").read_bytes())
    ref = tmp_path / "ref"
    ref.mkdir()
    want_hdr, want_img = _pair_files(case, ref)
    assert (hdr, img) == (want_hdr, want_img)
    (tmp_path / "u.hdr").write_bytes(hdr)
    meta = native.read_nifti_header(tmp_path / "u.hdr")
    assert meta["shape_on_disk"] == PAIR.out("array", case).shape


def test_planted_pair_errors(tmp_path):
    a, aff = PAIR.out("array", "f4_eye_4d"), PAIR.out("affine", "f4_eye_4d")
    for bad in ("x.nii", "x.nii.gz", "x", "x.npy"):
        with pytest.raises(ValueError, match=r"pair=True.*\.hdr or \.img"):
            write.write_nifti(tmp_path / bad, a, aff, pair=True)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="recipe"):
        write.write_nifti(tmp_path / "x.hdr", a, aff, pair=True, recipe="nope")
    with pytest.raises(ValueError, match="int64"):
        write.write_nifti(tmp_path / "x.hdr", a.astype(np.int64), aff, pair=True)
    assert list(tmp_path.iterdir()) == []


def test_pair_whose_image_cannot_publish_keeps_the_old_header(tmp_path):
    (tmp_path / "v.hdr").write_bytes(b"old header")
    (tmp_path / "v.img").mkdir()  # the rename onto a directory fails
    a, aff = PAIR.out("array", "f4_eye_4d"), PAIR.out("affine", "f4_eye_4d")
    with pytest.raises(OSError, match="v.img"):
        write.write_nifti(tmp_path / "v.hdr", a, aff, pair=True)
    assert (tmp_path / "v.hdr").read_bytes() == b"old header"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.hdr", "v.img"]
