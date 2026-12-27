"""Folders that hold several volumes: how they are told apart, named, described and read."""

import numpy as np
import pytest
import spectramr_io as sio
from spectramr_io import _native
from spectramr_io.read import list_dicom, read_dicom_volumes
from spectramr_io.testing.dicom import ds, rotation, write
from spectramr_io.write import to_dicom_axes, write_dicom
from test_dicom_compressed import RLE, rle

pydicom = pytest.importorskip("pydicom")
from _plain_items import item

SHAPE = (6, 5)


def geometry(z, rot):
    """The plane of slice `z`, 3 mm apart along the normal of `rot`'s first two rows."""
    return {
        "ImageOrientationPatient": [ds(c) for c in (*rot[0], *rot[1])],
        "ImagePositionPatient": [ds(c) for c in 3.0 * z * np.cross(rot[0], rot[1])],
        "PixelSpacing": [ds(1.5), ds(0.75)],
    }


def folder_of(path, kinds, n=3, oblique=False):
    """`n` slices per entry of `kinds` (its tags), interleaved as a scanner sends them: every
    volume's first slice, then every second one. Returns the stored pixels of each volume."""
    path.mkdir()
    rot = rotation(2) if oblique else np.eye(3)
    r = np.random.default_rng(0)
    px = r.integers(0, 4000, (len(kinds), n, *SHAPE)).astype(np.uint16)
    count = 0
    for z in range(n):
        for v, tags in enumerate(kinds):
            count += 1
            write(
                path / f"{count:04d}.dcm", px[v, z], instance=count, **{**geometry(z, rot), **tags}
            )
    return px


def names(path):
    return [v["name"] for v in list_dicom(path)]


def test_one_volume_reads_as_before_and_is_called_volume(tmp_path):
    px = folder_of(tmp_path / "s", [{"EchoTime": ds(5)}])
    assert names(tmp_path / "s") == ["volume"]
    array, attrs = sio.load(tmp_path / "s")
    np.testing.assert_array_equal(array, px[0])
    assert "volume" not in attrs


def test_multi_echo(tmp_path):
    px = folder_of(
        tmp_path / "s", [{"EchoTime": ds(t), "RepetitionTime": ds(20)} for t in (4.92, 2.46)]
    )
    with pytest.raises(ValueError, match=r"2 volumes: echo2, echo1; choose one with volume="):
        sio.load(tmp_path / "s")
    got = read_dicom_volumes(tmp_path / "s")
    assert list(got) == ["echo2", "echo1"]
    for k, name in enumerate(got):
        np.testing.assert_array_equal(got[name][0], px[k])
    assert [got[n][1]["volume"]["echo_time"] for n in got] == [4.92, 2.46]
    assert got["echo1"][1]["volume"]["repetition_time"] == 20
    one = sio.load(tmp_path / "s", key="echo1", selector=np.s_[1:, 2])
    np.testing.assert_array_equal(one.array, px[1][1:, 2])
    with pytest.raises(KeyError, match="echo3.*echo2, echo1"):
        sio.load(tmp_path / "s", key="echo3")


def test_diffusion_directions_and_b_values(tmp_path):
    vectors = [None, (1.0, 0.0, 0.0), (0.0, 0.6, 0.8), None]
    kinds = [
        {"DiffusionBValue": 0.0}
        if g is None
        else {"DiffusionBValue": 1000.0, "DiffusionGradientOrientation": list(g)}
        for g in vectors
    ]
    px = folder_of(tmp_path / "s", kinds, oblique=True)
    all_ = list_dicom(tmp_path / "s")
    assert [v["name"] for v in all_] == ["b0_t1", "b1000_dir1", "b1000_dir2", "b0_t2"]
    assert [v["b_value"] for v in all_] == [0, 1000, 1000, 0]
    assert [v["b_vector"] for v in all_] == [None, *vectors[1:3], None]
    assert [v["time_index"] for v in all_] == [0, None, None, 1]
    array, attrs = sio.load(tmp_path / "s", key="b1000_dir2")
    np.testing.assert_array_equal(array, px[2])
    # Along the array axes: the affine's columns are the axes, scaled by the voxel size.
    a = attrs["affine"][:3, :3]
    axes = a / np.linalg.norm(a, axis=0)
    np.testing.assert_allclose(attrs["volume"]["b_vector_image"], axes.T @ vectors[2], atol=1e-9)


def test_siemens_private_b_values(tmp_path):
    folder_of(tmp_path / "s", [{}, {}])
    for i, f in enumerate(sorted((tmp_path / "s").iterdir())):
        d = pydicom.dcmread(f)
        block = d.private_block(0x0019, "SIEMENS MR HEADER", create=True)
        block.add_new(0x0C, "IS", str(1000 * (i % 2)))
        if i % 2:
            block.add_new(0x0E, "FD", [0.0, 0.0, 1.0])
        d.save_as(f)
    a, b = list_dicom(tmp_path / "s")
    assert (a["name"], a["b_value"], a["b_vector"]) == ("b0", 0, None)
    assert (b["name"], b["b_value"], b["b_vector"]) == ("b1000", 1000, (0, 0, 1))


def test_magnitude_phase_inversion_flip_and_series(tmp_path):
    kind = lambda c: {"ImageType": ["ORIGINAL", "PRIMARY", c, "ND"]}  # noqa: E731
    folder_of(tmp_path / "mp", [kind("M"), kind("P")])
    assert names(tmp_path / "mp") == ["magnitude", "phase"]
    folder_of(tmp_path / "ti", [{"InversionTime": ds(t)} for t in (2500, 50, 400)])
    assert names(tmp_path / "ti") == ["ti3", "ti1", "ti2"]
    folder_of(tmp_path / "fa", [{"FlipAngle": ds(t)} for t in (2, 15)])
    assert names(tmp_path / "fa") == ["fa2", "fa15"]
    series = [
        {"SeriesInstanceUID": f"1.2.{n}", "SeriesNumber": n, "SeriesDescription": f"scan {n}"}
        for n in (7, 3)
    ]
    px = folder_of(tmp_path / "s", series)
    got = list_dicom(tmp_path / "s")
    assert [v["name"] for v in got] == ["s3", "s7"]
    assert got[0]["series_description"] == "scan 3" and got[0]["series_instance_uid"] == "1.2.3"
    np.testing.assert_array_equal(sio.load(tmp_path / "s", key="s7").array, px[0])


def test_inversion_time_separates_volumes_only_at_one_position(tmp_path):
    px = folder_of(tmp_path / "s", [{}])
    for k, f in enumerate(sorted((tmp_path / "s").iterdir())):
        write(
            f, px[0, k], instance=k + 1, **geometry(k, np.eye(3)), InversionTime=ds(100 * (k + 1))
        )
    (v,) = list_dicom(tmp_path / "s")
    assert (v["name"], v["shape"]) == ("volume", (3, *SHAPE))
    for key in (None, "volume"):
        np.testing.assert_array_equal(sio.load(tmp_path / "s", key=key).array, px[0])
    folder_of(tmp_path / "ti", [{"InversionTime": ds(t)} for t in (50, 400)])
    assert names(tmp_path / "ti") == ["ti1", "ti2"]
    with pytest.raises(ValueError, match="2 volumes: ti1, ti2"):
        sio.load(tmp_path / "ti")


def test_time_points_follow_temporal_position_then_instance(tmp_path):
    px = folder_of(tmp_path / "t", [{"TemporalPositionIdentifier": 3 - k} for k in range(3)])
    got = read_dicom_volumes(tmp_path / "t")
    assert sorted(got) == ["t1", "t2", "t3"]
    for k in range(3):
        np.testing.assert_array_equal(got[f"t{3 - k}"][0], px[k])
    plain = folder_of(tmp_path / "p", [{}] * 3)
    np.testing.assert_array_equal(sio.load(tmp_path / "p", key="t2").array, plain[1])
    sorted((tmp_path / "p").iterdir())[4].unlink()
    with pytest.raises(ValueError, match="incomplete"):
        list_dicom(tmp_path / "p")


def test_orientations_of_a_localizer(tmp_path):
    folder = tmp_path / "loc"
    folder.mkdir()
    frames = [(1, 0, 0, 0, 1, 0), (0, 1, 0, 0, 0, -1), (1, 0, 0, 0, 0, -1)]
    for k, iop in enumerate(frames):
        plane = {
            "ImageOrientationPatient": [ds(v) for v in iop],
            "ImagePositionPatient": [ds(0)] * 3,
            "PixelSpacing": [ds(1), ds(1)],
            "SliceThickness": ds(5),
        }
        write(folder / f"{k}.dcm", np.full(SHAPE, k, np.uint16), instance=k + 1, **plane)
    assert names(folder) == ["plane1", "plane2", "plane3"]
    array, attrs = sio.load(folder, key="plane2")
    assert array.shape == (1, *SHAPE) and (array == 1).all()
    np.testing.assert_allclose(attrs["affine"][:3, 1], (0, 1, 0))


@pytest.mark.parametrize("ts", [None, RLE])
def test_an_enhanced_file_with_two_echoes(tmp_path, ts):
    from pydicom.dataset import Dataset

    def seq(**kw):
        d = Dataset()
        for k, v in kw.items():
            setattr(d, k, v)
        return [d]

    shared = Dataset()
    shared.PixelMeasuresSequence = seq(PixelSpacing=[1, 1], SliceThickness=2)
    shared.PlaneOrientationSequence = seq(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])
    shared.MRFOVGeometrySequence = seq(InPlanePhaseEncodingDirection="COLUMN")
    frames = []
    for z in range(3):
        for te in (3.0, 6.0):
            f = Dataset()
            f.PlanePositionSequence = seq(ImagePositionPatient=[0, 0, 2 * z])
            f.MREchoSequence = seq(EffectiveEchoTime=te)
            frames.append(f)
    px = np.random.default_rng(0).integers(0, 99, (6, *SHAPE)).astype(np.uint16)
    f = write(
        tmp_path / "e.dcm",
        px,
        SOPClassUID="1.2.840.10008.5.1.4.1.1.4.1",
        SharedFunctionalGroupsSequence=[shared],
        PerFrameFunctionalGroupsSequence=frames,
        **({} if ts is None else {"ts": ts, "encoded": [rle(x) for x in px]}),
    )
    got = read_dicom_volumes(f)
    assert list(got) == ["echo1", "echo2"]
    for k, name in enumerate(got):
        np.testing.assert_array_equal(got[name][0], px[k::2])
    assert got["echo2"][1]["volume"]["echo_time"] == 6
    assert got["echo2"][1]["affine"][2, 2] == 2
    np.testing.assert_array_equal(_native.read_dicom(f.read_bytes(), volume="echo1")[0], px[::2])
    one, two = list_dicom(f), list_dicom(f.read_bytes())
    assert [v["acquisition"] for v in one] == [
        {"echo_time": t, "phase_encode_direction": "COL"} for t in (3, 6)
    ]
    assert [v["file"] for v in one + two] == [f, f, None, None]
    np.testing.assert_array_equal(one[1]["affine"], np.diag([-1, -1, 2, 1]))


def test_the_listing_is_bounded(tmp_path):
    folder_of(tmp_path / "t", [{}] * 20, n=2)
    with pytest.raises(ValueError, match=r"20 volumes: t01, .*t12, and 8 more"):
        sio.load(tmp_path / "t")


def test_the_listing_places_each_volume_and_says_what_writes_it_back(tmp_path):
    timing = {"EchoTime": ds(5), "RepetitionTime": ds(20), "InPlanePhaseEncodingDirection": "COL"}
    px = folder_of(tmp_path / "s", [timing, {"FlipAngle": ds(9)}], oblique=True)
    for v, x in zip(list_dicom(tmp_path / "s"), px, strict=True):
        image = item("dicom_series", tmp_path / "s", derived=[("volume", v["name"])])["image"]
        np.testing.assert_array_equal(v["affine"], image.affine)
        assert None not in v["acquisition"].values()
        out = tmp_path / v["name"]
        array, affine = to_dicom_axes(image.data[0].numpy(), v["affine"])
        write_dicom(out, array, affine, source=v["file"], acquisition=v["acquisition"])
        (back,) = list_dicom(out)
        assert back["acquisition"] == v["acquisition"]
        np.testing.assert_allclose(back["affine"], v["affine"], atol=1e-6)
        first = pydicom.dcmread(v["file"]).pixel_array
        np.testing.assert_array_equal(first, x[0])
    want = {"echo_time": 5, "repetition_time": 20, "phase_encode_direction": "COL"}
    assert list_dicom(tmp_path / "s")[0]["acquisition"] == want
    assert "affine" not in sio.load(tmp_path / "s", key=v["name"]).attrs["volume"]


def test_a_volume_of_bad_geometry_is_listed_without_an_affine(tmp_path):
    folder_of(tmp_path / "s", [{"EchoTime": ds(t)} for t in (5, 10, 15, 20)], n=4)
    for f in (tmp_path / "s").iterdir():
        d = pydicom.dcmread(f)
        z = d.ImagePositionPatient[2]
        if d.EchoTime == 10 and z == 9:
            d.ImagePositionPatient[2] = 11
        if d.EchoTime == 15:
            del d.ImagePositionPatient
        d.save_as(f)
    got = {v["echo_time"]: v for v in list_dicom(tmp_path / "s")}
    assert {t: v["affine"] is None for t, v in got.items()} == {
        5: False,
        10: True,
        15: True,
        20: False,
    }
    assert all(v["file"].parent == tmp_path / "s" for v in got.values())
    np.testing.assert_array_equal(got[5]["affine"], got[20]["affine"])


def test_one_slice_volumes_have_their_own_thickness(tmp_path):
    folder_of(tmp_path / "s", [{"EchoTime": ds(t), "SliceThickness": ds(t)} for t in (2, 4)], n=1)
    got = [np.linalg.norm(v["affine"][:3, 2]) for v in list_dicom(tmp_path / "s")]
    assert got == [2, 4]
