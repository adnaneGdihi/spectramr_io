"""``write_nifti`` against the owners: ``nib.Nifti1Image(array, affine)`` saved by nibabel
(``WriterService.write_volume``) and ``encodings.write_nifti``. ``.nii`` is byte-identical
(level 2) where the quaternion agrees, which every axis-aligned affine does; an oblique affine
may differ in the f32 quaternion fields only (bytes 256..268), and nothing read back depends on
them under sform code 2. ``.nii.gz`` inflates to the ``.nii`` bytes (level 1: libdeflate is not
zlib). Read back by nibabel and by the Rust reader."""

import gzip

import nibabel as nib
import numpy as np
import pytest
import torch
from _writer_checks import assert_releases_the_gil, failing_write, layouts, values

native = pytest.importorskip("spectramr_native", reason="build it first")
ACCEPTED = ["i1", "u1", "i2", "u2", "i4", "u4", "f4", "f8", "c8", "c16"]
QUAT = slice(256, 268)
PERM = np.array([[-1.0, 0, 0, 5], [0, 0, 2, 0], [0, 1.5, 0, -7], [0, 0, 0, 1]])
TURN = np.array([[0, -1.5, 0, 10], [2.0, 0, 0, -3], [0, 0, 3, 1], [0, 0, 0, 1]])


def _owner(array, affine, zooms=None, units=None) -> bytes:
    """``service._nifti_image`` then ``nib.save``'s bytes."""
    image = nib.Nifti1Image(array, affine)
    if zooms is not None:
        image.header.set_zooms(zooms)
    if units is not None:
        image.header.set_xyzt_units(units)
    return image.to_bytes()


def _oblique(seed):
    r = np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.standard_normal((3, 3)))
    a = np.eye(4)
    a[:3, :3] = q * r.uniform(0.3, 4.0, 3)
    a[:3, 3] = r.uniform(-200, 200, 3)
    return a


@pytest.mark.parametrize("dtype", ACCEPTED)
@pytest.mark.parametrize("affine", [np.eye(4), PERM, TURN], ids=["eye", "perm", "turn"])
def test_nii_bytes_equal_nibabel(tmp_path, dtype, affine):
    for name, a in layouts(dtype).items():
        path = tmp_path / f"{name}.nii"
        native.write_nifti(path, a, affine)
        assert path.read_bytes() == _owner(a, affine), name


@pytest.mark.parametrize("seed", range(40))
def test_oblique_affines_differ_at_most_in_the_quaternion(tmp_path, seed):
    affine, a = _oblique(seed), values((4, 5, 6), "f4")
    native.write_nifti(tmp_path / "o.nii", a, affine)
    got, want = (tmp_path / "o.nii").read_bytes(), _owner(a, affine)
    assert got[: QUAT.start] + got[QUAT.stop :] == want[: QUAT.start] + want[QUAT.stop :]
    ours = np.frombuffer(got[QUAT], "<f4")
    theirs = np.frombuffer(want[QUAT], "<f4")
    np.testing.assert_allclose(ours, theirs, atol=2e-7)
    back = nib.load(tmp_path / "o.nii")
    assert np.array_equal(back.affine, nib.Nifti1Image.from_bytes(want).affine)


@pytest.mark.parametrize("dtype", ["?", "f2", "i8", "u8"])
def test_nibabel_refusals_raise(tmp_path, dtype):
    with pytest.raises((TypeError, ValueError), match=np.dtype(dtype).name):
        native.write_nifti(tmp_path / "x.nii", values((2, 3), dtype), np.eye(4))
    assert not list(tmp_path.iterdir())


def test_zooms_and_units_as_the_owner_sets_them(tmp_path):
    a = values((4, 5, 6), "f4")
    for zooms, units in [((0.5, 0.7, 3.0), "mm"), ((5.0, 6.0, 7.0), None), (None, "micron")]:
        native.write_nifti(tmp_path / "z.nii", a, PERM, zooms=zooms, units=units)
        assert (tmp_path / "z.nii").read_bytes() == _owner(a, PERM, zooms, units)
    with pytest.raises(ValueError, match="sec"):
        native.write_nifti(tmp_path / "z.nii", a, PERM, units="sec")
    with pytest.raises(ValueError, match="zoom"):
        native.write_nifti(tmp_path / "z.nii", a, PERM, zooms=(1.0, 1.0))


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("affine", [PERM, TURN, _oblique(7)], ids=["perm", "turn", "oblique"])
def test_scanner_recipe_matches_encodings_write_nifti(tmp_path, channels, affine):
    from spectramr.data.volumes.encodings import write_nifti

    tensor = torch.from_numpy(values((channels, 4, 5, 6), "f4"))
    write_nifti(tensor, affine, tmp_path / "owner.nii")
    data = tensor[0].numpy() if channels == 1 else tensor.numpy()[None].transpose(2, 3, 4, 0, 1)
    native.write_nifti(tmp_path / "plane.nii", data, affine, recipe="scanner", vector=channels > 1)
    got, want = (tmp_path / "plane.nii").read_bytes(), (tmp_path / "owner.nii").read_bytes()
    assert got[: QUAT.start] + got[QUAT.stop :] == want[: QUAT.start] + want[QUAT.stop :]
    np.testing.assert_allclose(
        nib.load(tmp_path / "plane.nii").affine,
        nib.load(tmp_path / "owner.nii").affine,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("dtype", ["u1", "i2", "f4", "c8"])
def test_nii_gz_inflates_to_the_nii_bytes_and_reads_back(tmp_path, dtype):
    a = values((40, 50, 60), dtype)
    native.write_nifti(tmp_path / "v.nii.gz", a, PERM, gzip_level=1)
    raw = gzip.decompress((tmp_path / "v.nii.gz").read_bytes())
    assert raw == _owner(a, PERM)
    back = nib.load(tmp_path / "v.nii.gz")
    assert back.get_data_dtype() == a.dtype and np.array_equal(
        back.affine, nib.Nifti1Image.from_bytes(raw).affine
    )
    assert np.array_equal(np.asanyarray(back.dataobj), a, equal_nan=True)
    got, attrs = native.read_nifti(tmp_path / "v.nii.gz")
    assert np.array_equal(got.reshape(a.shape), a, equal_nan=True)
    assert np.array_equal(attrs["affine"], back.affine)


def test_a_volume_bigger_than_the_chunk_and_gzip_block(tmp_path):
    a = values((320, 320, 32), "f4")
    native.write_nifti(tmp_path / "b.nii", a, PERM)
    assert (tmp_path / "b.nii").read_bytes() == _owner(a, PERM)
    native.write_nifti(tmp_path / "b.nii.gz", a, PERM, gzip_level=1, threads=3)
    assert gzip.decompress((tmp_path / "b.nii.gz").read_bytes()) == _owner(a, PERM)
    # 13 gzip members: both readers must walk past the first member's ISIZE.
    assert np.array_equal(np.asanyarray(nib.load(tmp_path / "b.nii.gz").dataobj), a, equal_nan=True)
    got, _ = native.read_nifti(tmp_path / "b.nii.gz")
    assert np.array_equal(got.reshape(a.shape), a, equal_nan=True)


def test_bad_affine_and_recipe_raise(tmp_path):
    a = values((2, 3, 4), "f4")
    with pytest.raises(ValueError, match="decompose"):
        native.write_nifti(tmp_path / "x.nii", a, np.diag([0.0, 1, 1, 1]))
    with pytest.raises(ValueError, match="recipe"):
        native.write_nifti(tmp_path / "x.nii", a, np.eye(4), recipe="pair")
    with pytest.raises(ValueError, match="4, 4"):
        native.write_nifti(tmp_path / "x.nii", a, np.eye(3))
    assert not list(tmp_path.iterdir())


def test_unwritable_destination_raises_os_error(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(OSError):
        native.write_nifti(tmp_path / "file" / "x.nii.gz", np.zeros((2, 2), "f4"), np.eye(4))


def test_a_failure_mid_write_leaves_no_partial_file(tmp_path):
    dest = tmp_path / "v.nii.gz"
    call = "native.write_nifti(dest, np.random.rand(64, 64, 64), np.eye(4), gzip_level=1, atomic=True)"
    done = failing_write(call, str(dest), 100_000)
    assert "OSError" in done.stdout, done.stdout + done.stderr
    assert not list(tmp_path.iterdir())


def test_call_releases_the_gil(tmp_path):
    a = np.ones((256, 256, 256), np.float32)
    assert_releases_the_gil(
        lambda: native.write_nifti(tmp_path / "g.nii.gz", a, np.eye(4), gzip_level=1)
    )
