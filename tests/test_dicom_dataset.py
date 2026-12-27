"""Items of the `dicom_series` family: every voxel at its place in the (x, y, z) axes and RAS frame
the NIfTI family uses, one volume or one slice of a folder, and pairs of DICOM inputs and targets."""

import os
import shutil
import time

import numpy as np
import pytest
import spectramr_io as sio
from spectramr_io import read
from spectramr_io.reorient import canonical_tensor
from spectramr_io.testing.dicom import rotation
from spectramr_io.write import to_dicom_axes, write_dicom

pytest.importorskip("pydicom")
from _plain_items import Image, Subject, index, item

native = sio._native
SHAPE = (7, 9, 5)
UNIVERSAL = [("layout", "universal")]
MAPS = [("layout", "maps"), ("target_maps", ["T1"]), ("units", "physical")]


def phantom(seed=0):
    return np.random.default_rng(seed).integers(0, 999, SHAPE).astype(np.int16)


def ras(seed=3, mirrored=False):
    """An oblique (x, y, z) to RAS affine of unequal voxel sizes, right- or left-handed."""
    a = np.eye(4)
    a[:3, :3] = rotation(seed) * (0.8, 1.1, 2.5)
    if (np.linalg.det(a[:3, :3]) < 0) != mirrored:
        a[:3, 0] *= -1
    a[:3, 3] = -30, 12, 5
    return a


def rotation_by(t):
    """A turn of `t` radians about z: oblique, and near enough to the axes to keep their order."""
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def write(folder, x, a, **labels):
    write_dicom(folder, *to_dicom_axes(x, a), **labels)
    return folder


def together(folder, *parts):
    """The files of the series folders `parts` in one folder."""
    folder.mkdir(exist_ok=True)
    for p in parts:
        for f in p.iterdir():
            shutil.move(f, folder / f"{p.name}_{f.name}")
        p.rmdir()
    return folder


def array(image):
    return image.data.numpy()[0]


def assert_at_its_place(image, x, a):
    """Every voxel of `x` under `a` is in `image` at the same point of space, and nothing else."""
    got, b = array(image), np.asarray(image.affine)
    at = np.stack([g.ravel() for g in np.indices(x.shape)] + [np.ones(x.size)])
    place = np.linalg.inv(b) @ a @ at
    i, j, k = np.rint(place[:3]).astype(int)
    np.testing.assert_allclose(place[:3], [i, j, k], atol=1e-4)
    assert got.size == x.size
    np.testing.assert_array_equal(got[i, j, k], x.ravel())


@pytest.mark.parametrize("seed", [1, 3, 8])
def test_a_volume_comes_back_voxel_for_voxel_with_its_affine(tmp_path, seed):
    x, a = phantom(), ras(seed)
    image = item("dicom_series", write(tmp_path / "s", x, a))["image"]
    assert tuple(image.data.shape) == (1, *SHAPE)
    np.testing.assert_array_equal(array(image), x)
    np.testing.assert_allclose(image.affine, a, atol=1e-5)


@pytest.mark.parametrize("flip", ["x", "y", "z", "files", "mirrored"])
def test_any_storage_order_keeps_every_voxel_at_its_place(tmp_path, flip):
    x, a = phantom(), ras(mirrored=flip == "mirrored")
    if flip in "xyz":
        k = "xyz".index(flip)
        x = np.flip(x, k)
        a[:3, 3] += a[:3, k] * (SHAPE[k] - 1)
        a[:3, k] *= -1
    s = write(tmp_path / "s", x, a)
    if flip == "files":
        for n, f in enumerate(sorted(s.iterdir(), reverse=True)):
            f.rename(s / f"slice{n}.dcm")
    assert_at_its_place(item("dicom_series", s)["image"], x, a)


def test_the_nifti_family_gives_the_same_item(tmp_path):
    x, a = phantom(), ras()
    sio.save(str(tmp_path / "x.nii"), x, affine=a)
    nifti = item("volume", tmp_path / "x.nii", options=UNIVERSAL)["image"]
    dicom = item("dicom_series", write(tmp_path / "s", x, a))["image"]
    assert dicom.data.dtype == nifti.data.dtype
    np.testing.assert_array_equal(array(dicom), array(nifti))
    np.testing.assert_allclose(dicom.affine, nifti.affine, atol=1e-5)
    one = item("dicom_series", tmp_path / "s", 2)["image"]
    same = item("volume", tmp_path / "x.nii", 2, options=UNIVERSAL)["image"]
    np.testing.assert_array_equal(array(one), array(same))
    np.testing.assert_allclose(one.affine, same.affine, atol=1e-5)


def test_a_scan_and_its_conversions_are_equal_once_canonical(tmp_path):
    """One RAS frame, three directions of the axes: the affines are right and the arrays mirrored."""
    x, a = phantom(), np.diag([-0.8, -1.1, 2.5, 1.0])
    a[:3, :3] = rotation_by(0.2) @ a[:3, :3]
    a[:3, 3] = 30, 12, 5
    rows, b = x[:, ::-1], a.copy()
    b[:3, 1] *= -1
    b[:3, 3] += a[:3, 1] * (SHAPE[1] - 1)
    ras_x, ras_a, _ = canonical_tensor(x.copy(), a)
    images = [item("dicom_series", write(tmp_path / "s", x, a))["image"]]
    for name, y, c in (("rows", rows, b), ("ras", ras_x, ras_a)):
        sio.save(str(tmp_path / f"{name}.nii"), y, affine=c)
        images.append(item("volume", tmp_path / f"{name}.nii", options=UNIVERSAL)["image"])
    held = [array(i) for i in images]
    assert not np.array_equal(held[0], held[1]) and not np.array_equal(held[0], held[2])
    for i in images:
        assert_at_its_place(i, x, a)
        y, c, _ = canonical_tensor(i.data[0], i.affine)
        np.testing.assert_array_equal(y.numpy(), ras_x)
        np.testing.assert_allclose(c, ras_a, atol=1e-5)


def test_a_slice_is_the_slice_of_the_volume(tmp_path):
    s = write(tmp_path / "s", phantom(), ras())
    whole = item("dicom_series", s)["image"]
    for k in range(SHAPE[2]):
        one = item("dicom_series", s, k)["image"]
        assert tuple(one.data.shape) == (1, 7, 9, 1)
        np.testing.assert_array_equal(array(one), array(whole)[:, :, k : k + 1])
        np.testing.assert_array_equal(one.affine, whole.affine)
    with pytest.raises(IndexError):
        item("dicom_series", s, SHAPE[2])


def read_bytes():
    with open("/proc/self/io") as f:
        return int(next(line for line in f if line.startswith("rchar")).split()[1])


@pytest.mark.skipif(not os.path.exists("/proc/self/io"), reason="no per-process read counter")
def test_a_slice_reads_the_file_of_that_slice_alone(tmp_path):
    x = np.random.default_rng(0).integers(0, 999, (256, 256, 24)).astype(np.int16)
    s = write(tmp_path / "s", x, ras())
    time.sleep(2.1)  # past the window in which a file has no usable identity
    d = index("dicom_series", [(s, k, (), []) for k in range(24)])
    d.get(0, Image, Subject, None)
    before = read_bytes()
    image = d.get(7, Image, Subject, None)["image"]
    assert read_bytes() - before < 1.2 * 256 * 256 * 2
    np.testing.assert_array_equal(array(image)[..., 0], x[..., 7])


def two_parts(tmp_path):
    """Magnitude and phase in one folder, and what each holds."""
    m, p = phantom(1), phantom(2)
    parts = [
        write(tmp_path / name, x, ras(), part=name, series_number=n)
        for n, (name, x) in enumerate([("magnitude", m), ("phase", p)], 1)
    ]
    return together(tmp_path / "both", *parts), {"s1": m, "s2": p}


def test_a_folder_of_two_volumes_serves_each_by_name(tmp_path):
    folder, held = two_parts(tmp_path)
    assert [v["name"] for v in read.list_dicom(str(folder))] == list(held)
    for name, x in held.items():
        for k in (None, 3):
            got = array(item("dicom_series", folder, k, derived=[("volume", name)])["image"])
            np.testing.assert_array_equal(got, x if k is None else x[..., k : k + 1])


def test_several_volumes_and_no_name_raise_with_the_names(tmp_path):
    folder, _ = two_parts(tmp_path)
    for k in (None, 0):
        with pytest.raises(ValueError, match=r"holds 2 volumes and the record names none: s1, s2"):
            item("dicom_series", folder, k)
    with pytest.raises(KeyError, match=r"no volume .*echo1.*it holds s1, s2"):
        item("dicom_series", folder, derived=[("volume", "echo1")])


def test_two_echoes_in_one_folder(tmp_path):
    x = [phantom(n) for n in (1, 2)]
    parts = [
        write(tmp_path / f"e{n}", x[n], ras(), series_number=4, acquisition={"echo_time": te})
        for n, te in enumerate((5.0, 20.0))
    ]
    folder = together(tmp_path / "both", *parts)
    names = {v["echo_time"]: v["name"] for v in read.list_dicom(str(folder))}
    assert sorted(names) == [5.0, 20.0] and names[5.0] != names[20.0]
    for te, want in zip((5.0, 20.0), x, strict=True):
        got = item("dicom_series", folder, derived=[("volume", names[te])])["image"]
        np.testing.assert_array_equal(array(got), want)


@pytest.mark.parametrize("k", [None, 2])
def test_a_dicom_input_and_a_dicom_target(tmp_path, k):
    x, y = phantom(1), phantom(2)
    low, high = write(tmp_path / "low", x, ras()), write(tmp_path / "high", y, ras())
    got = item("dicom_series", low, k, links=[("target", high)])
    at = slice(None) if k is None else slice(k, k + 1)
    np.testing.assert_array_equal(array(got["image"]), x[..., at])
    np.testing.assert_array_equal(array(got["target"]), y[..., at])
    folder, held = two_parts(tmp_path)
    names = [("volume", "s2"), ("target_volume", "s1")]
    got = item("dicom_series", folder, k, links=[("target", folder)], derived=names)
    np.testing.assert_array_equal(array(got["image"]), held["s2"][..., at])
    np.testing.assert_array_equal(array(got["target"]), held["s1"][..., at])


def test_the_files_to_stage_are_those_the_items_read(tmp_path):
    low, high = (write(tmp_path / n, phantom(), ras()) for n in ("low", "high"))
    d = index("dicom_series", [(low, 0, (("target", high),), []), (low, 1, (), [])])
    want = [str(f) for s in (low, high) for f in sorted(s.iterdir())]
    assert native.staged_first_use(d, [1, 0]) == want
    assert [str(f) for f in read.dicom_files(str(low))] == want[: SHAPE[2]]


def test_the_map_folders_to_stage_are_listed_by_file_too(tmp_path):
    t1, t2 = (write(tmp_path / n, phantom(), ras()) for n in ("t1", "t2"))
    d = index("volume", [(t2, None, (("map:T1", t1),), [])], MAPS)
    want = [str(f) for s in (t1, t2) for f in sorted(s.iterdir())]
    assert native.staged_first_use(d, [0]) == want


def test_a_staged_folder_serves_its_copies(tmp_path):
    s = write(tmp_path / "s", phantom(), ras())
    time.sleep(2.1)
    want = array(item("dicom_series", s, 1)["image"])
    try:
        for f in read.dicom_files(str(s)):
            at = tmp_path / f"copy_{os.path.basename(f)}"
            taken = native.staged_identity(str(f))
            shutil.copyfile(f, at)
            native.staged_register(str(f), str(at), taken)
        for k in (1, 1, None):
            got = array(item("dicom_series", s, k)["image"])
            np.testing.assert_array_equal(got[..., :1] if k else got[..., 1:2], want)
        assert dict(native.staged_stats())["served"] >= 2 + SHAPE[2]
    finally:
        native.staged_clear()


def test_the_maps_of_a_dicom_folder_are_those_of_dicom_series_and_of_a_nifti(tmp_path):
    held = phantom(1), phantom(2)
    dicom = [write(tmp_path / n, x, ras()) for n, x in zip(("pd", "t1"), held, strict=True)]
    nifti = [tmp_path / f"{f.name}.nii" for f in dicom]
    for f, x in zip(nifti, held, strict=True):
        sio.save(str(f), x, affine=ras())
    for pd, t1 in (dicom, nifti):
        got = item("volume", pd, links=[("map:T1", t1)], options=MAPS)
        for name, x in zip(("input", "T1"), held, strict=True):
            np.testing.assert_array_equal(array(got[name]), x)
            assert tuple(got[name].data.shape) == (1, *SHAPE) != (1, *SHAPE[::-1])
    for f, name in zip(dicom, ("input", "T1"), strict=True):
        got = item("volume", dicom[0], links=[("map:T1", dicom[1])], options=MAPS)[name]
        series = item("dicom_series", f)["image"]
        assert got.data.dtype == series.data.dtype
        np.testing.assert_array_equal(array(got), array(series))


def test_a_map_folder_of_several_volumes_raises_with_the_names(tmp_path):
    folder, _ = two_parts(tmp_path)
    one = write(tmp_path / "one", phantom(), ras())
    for pd, t1 in ((folder, one), (one, folder)):
        with pytest.raises(ValueError, match=r"holds 2 volumes and the record names none: s1, s2"):
            item("volume", pd, links=[("map:T1", t1)], options=MAPS)
