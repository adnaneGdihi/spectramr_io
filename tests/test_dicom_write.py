"""Written DICOM series, read back with this package, pydicom and GDCM (through SimpleITK)."""

import os

import numpy as np
import pytest
import spectramr_io as sio
from spectramr_io.read import read_dicom_volumes
from spectramr_io.testing.dicom import ds, rotation, write
from spectramr_io.write import DICOM_IDENTITY, to_dicom_axes, write_dicom

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset

SHAPE = (5, 12, 9)
PATIENT = {
    "PatientName": "Muster^Zoë",
    "PatientID": "ID-17",
    "PatientBirthDate": "19700102",
    "PatientSex": "F",
    "StudyInstanceUID": "1.2.3.4",
    "StudyDate": "20200102",
    "StudyID": "S1",
    "AccessionNumber": "A9",
    "FrameOfReferenceUID": "1.2.3.5",
    "PatientPosition": "HFS",
}


def affine(seed=1, spacing=(0.9375, 0.8, 2.5), flip=False):
    """(row, column, slice) to LPS, with slices along (or, flipped, against) the normal."""
    rot = rotation(seed)
    a = np.eye(4)
    normal = np.cross(rot[0], rot[1]) * (-1 if flip else 1)
    a[:3, :3] = np.stack([rot[1], rot[0], normal], 1) * spacing
    a[:3, 3] = -120.53125, 33.1, 1 / 3
    return a


def volume(dtype, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return r.normal(0.1, 1.0, SHAPE).astype(dtype)
    info = np.iinfo(dtype)
    return r.integers(
        max(info.min, -(2**15)), min(info.max, 2**15 - 1), SHAPE, endpoint=True
    ).astype(dtype)


def by_instance(folder):
    return sorted((pydicom.dcmread(f) for f in folder.iterdir()), key=lambda d: d.InstanceNumber)


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", ">i2", "i4", "u4", "i8", "bool"])
def test_integers_are_stored_exactly(tmp_path, dtype):
    x = volume("u1").astype(bool) if dtype == "bool" else volume(dtype)
    info = write_dicom(tmp_path / "s", x, affine())
    assert (info["scl_slope"], info["max_error"], info["error_bound"]) == (1, 0, 0)
    assert len(info["files"]) == SHAPE[0]
    got, attrs = sio.load(tmp_path / "s")
    np.testing.assert_array_equal(got, x)
    assert got.dtype.name == info["stored_dtype"]
    np.testing.assert_allclose(attrs["affine"], affine(), atol=1e-9)
    slices = by_instance(tmp_path / "s")
    assert all("RescaleSlope" not in d for d in slices)
    np.testing.assert_array_equal(np.stack([d.pixel_array for d in slices]), x)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 3.7e8])
@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
def test_floats_stay_within_the_reported_bound(tmp_path, dtype, signed, scale):
    if dtype == "f2" and scale != 1:
        pytest.skip("out of the range of half precision")
    x = (volume("f8") * scale).astype(dtype)
    x = x if signed else abs(x)
    x[0, 0, :3] = 0
    info = write_dicom(tmp_path / "s", x, affine())
    slope, bound = info["scl_slope"], info["error_bound"]
    assert info["stored_dtype"] == ("int16" if signed else "uint16")
    assert bound == slope / 2
    assert slope == pytest.approx(
        abs(x.astype("f8")).max() / (32767 if signed else 65535), rel=1e-7
    )
    slices = by_instance(tmp_path / "s")
    theirs = np.stack(
        [d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in slices]
    )
    assert len(str(slices[0]["RescaleSlope"].value.original_string)) <= 16
    ours = sio.load(tmp_path / "s", float_dtype="float64").array
    np.testing.assert_array_equal(ours, theirs)
    worst = abs(theirs - x.astype("f8")).max()
    assert worst == pytest.approx(info["max_error"], rel=1e-9)
    assert 0.3 * slope < worst <= bound * (1 + 1e-9)
    assert (ours[0, 0, :3] == 0).all()


def test_a_constant_zero_volume(tmp_path):
    info = write_dicom(tmp_path / "s", np.zeros(SHAPE, np.float32), affine())
    assert (info["scl_slope"], info["max_error"]) == (1, 0)
    assert (sio.load(tmp_path / "s").array == 0).all()


def test_geometry_is_the_affines_for_every_reader(tmp_path):
    x, a = volume("i2"), affine(seed=5)
    sio.save(tmp_path / "s", x, format="dicom", affine=a)
    for k, d in enumerate(by_instance(tmp_path / "s")):
        np.testing.assert_allclose(
            [float(v) for v in d.ImagePositionPatient], a[:3, 3] + k * a[:3, 2], atol=1e-10
        )
        np.testing.assert_allclose([float(v) for v in d.PixelSpacing], (0.9375, 0.8), atol=1e-14)
        rows = np.reshape([float(v) for v in d.ImageOrientationPatient], (2, 3))
        np.testing.assert_allclose(rows, [a[:3, 1] / 0.8, a[:3, 0] / 0.9375], atol=1e-13)
        assert float(d.SliceThickness) == pytest.approx(2.5)
        assert float(d.SpacingBetweenSlices) == pytest.approx(2.5)
    sitk = pytest.importorskip("SimpleITK")
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tmp_path / "s"))
    image = sitk.ReadImage(files)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), x)
    for k, r, c in ((0, 0, 0), (4, 11, 8), (2, 3, 7)):
        want = a @ (r, c, k, 1)
        np.testing.assert_allclose(
            image.TransformIndexToPhysicalPoint((c, r, k)), want[:3], atol=1e-6
        )


def test_slices_against_the_normal_read_back_at_the_same_place(tmp_path):
    x, a = volume("i2"), affine(flip=True)
    write_dicom(tmp_path / "s", x, a)
    got, attrs = sio.load(tmp_path / "s")
    # The reader stacks along the normal: the same voxels at the same places, last slice first.
    np.testing.assert_array_equal(got, x[::-1])
    np.testing.assert_allclose(attrs["affine"] @ (3, 4, 0, 1), a @ (3, 4, 4, 1), atol=1e-9)


def test_a_nifti_volume_goes_out_at_the_same_place(tmp_path):
    x = np.random.default_rng(0).integers(0, 999, (7, 8, 5)).astype(np.int16)
    a = affine(seed=8)
    sio.save(tmp_path / "x.nii", x, affine=a)
    array, attrs = sio.load(tmp_path / "x.nii")
    y, b = to_dicom_axes(array, attrs["affine"])
    write_dicom(tmp_path / "s", y, b)
    got, back = sio.load(tmp_path / "s")
    i, j, k = 6, 2, 3
    ras = np.asarray(attrs["affine"]) @ (i, j, k, 1)
    place = np.linalg.inv(back["affine"]) @ (-ras[0], -ras[1], ras[2], 1)
    s = np.rint(place).astype(int)
    np.testing.assert_allclose(place, s, atol=1e-4)
    assert got[s[2], s[0], s[1]] == x[i, j, k]


def test_nothing_of_the_patient_is_written_without_a_source(tmp_path):
    a = write_dicom(tmp_path / "a", volume("i2"), affine())
    write_dicom(tmp_path / "b", volume("i2"), affine())
    first, second = (by_instance(tmp_path / n) for n in "ab")
    d = first[0]
    empty = ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "StudyDate", "StudyTime")
    empty += ("StudyID", "AccessionNumber", "ReferringPhysicianName", "Manufacturer", "EchoTime")
    for name in empty:
        assert name in d and not d[name].value, name
    known = {"SpecificCharacterSet", "ImageType", "SOPClassUID", "SOPInstanceUID", "Modality"}
    known |= {"SeriesInstanceUID", "StudyInstanceUID", "FrameOfReferenceUID", "SoftwareVersions"}
    known |= {"ScanningSequence", "SequenceVariant", "InstanceNumber", "ImagePositionPatient"}
    known |= {"ImageOrientationPatient", "PixelSpacing", "SliceThickness", "SpacingBetweenSlices"}
    known |= {"SamplesPerPixel", "PhotometricInterpretation", "Rows", "Columns", "BitsAllocated"}
    known |= {"BitsStored", "HighBit", "PixelRepresentation", "PixelData"}
    assert {e.keyword for e in d if e.value not in (None, "")} == known
    assert list(d.ImageType) == ["DERIVED", "SECONDARY", "OTHER"]
    assert d.SeriesInstanceUID == a["series_instance_uid"]
    uids = [i.SOPInstanceUID for i in first + second]
    uids += [
        s[0][n].value for s in (first, second) for n in ("SeriesInstanceUID", "StudyInstanceUID")
    ]
    assert len(set(uids)) == len(uids) and all(u.is_valid and len(u) <= 64 for u in uids)
    assert all(i.file_meta.MediaStorageSOPInstanceUID == i.SOPInstanceUID for i in first)


@pytest.mark.parametrize("charset", ["ISO_IR 100", "ISO_IR 192"])
def test_a_source_gives_patient_and_study_and_nothing_else(tmp_path, charset):
    hidden = {"InstitutionName": "Clinic", "OperatorsName": "Op^One", "PatientComments": "note"}
    hidden |= {"SeriesDescription": "old", "ProtocolName": "p", "DeviceSerialNumber": "77"}
    src = write(
        tmp_path / "src.dcm",
        np.zeros((4, 4), np.int16),
        SpecificCharacterSet=charset,
        EchoTime=ds(9),
        **PATIENT,
        **hidden,
    )
    for name, source in (("a", src), ("b", src.read_bytes())):
        acq = {"echo_time": 3.5, "flip_angle": 12.0, "phase_encode_direction": "ROW"}
        write_dicom(
            tmp_path / name,
            volume("f4"),
            affine(),
            source=source,
            description="denoised é",
            derivation="network output",
            series_number=901,
            part="magnitude",
            acquisition=acq,
            slice_thickness=2.0,
        )
        d = by_instance(tmp_path / name)[2]
        assert {k: str(d[k].value) for k in PATIENT} == PATIENT
        assert set(PATIENT) <= set(DICOM_IDENTITY) and not set(hidden) & set(DICOM_IDENTITY)
        assert not any(k in d for k in hidden if k != "SeriesDescription")
        assert d.SeriesDescription == "denoised é" and d.DerivationDescription == "network output"
        assert (d.SeriesNumber, d.EchoTime, d.FlipAngle, d.SliceThickness) == (901, 3.5, 12, 2)
        assert list(d.ImageType) == ["DERIVED", "SECONDARY", "M"]
        assert d.SeriesInstanceUID != pydicom.dcmread(src).SeriesInstanceUID
        got = sio.load(tmp_path / name).attrs
        assert got["acquisition"]["echo_time"] == 3.5
        assert got["acquisition"]["phase_encode_direction"] == "ROW"


def test_a_source_whose_text_cannot_be_carried_over_is_refused(tmp_path):
    src = write(tmp_path / "s.dcm", np.zeros((4, 4), np.int16), PatientName="Muster")
    data = src.read_bytes()
    for charset, name in ((None, b"M\xfcster"), ("ISO 2022 IR 87", b"Muster")):
        d = Dataset()
        path = tmp_path / "x.dcm"
        tags = {"SpecificCharacterSet": charset} if charset else {}
        write(path, np.zeros((4, 4), np.int16), PatientName="Muster", **tags)
        raw = path.read_bytes()
        assert raw.count(b"Muster") == 1
        path.write_bytes(raw.replace(b"Muster", name))
        with pytest.raises(NotImplementedError, match="character set"):
            write_dicom(tmp_path / "o", volume("i2"), affine(), source=path)
        del d
    assert data and not (tmp_path / "o").exists()


def test_diffusion_volumes_written_apart_read_back_together(tmp_path):
    both = tmp_path / "all"
    both.mkdir()
    for k, (b, g) in enumerate([(0.0, None), (1000.0, (0.0, 0.6, 0.8))]):
        acq = {"diffusion_b_value": b, "diffusion_gradient_orientation": g}
        info = write_dicom(
            tmp_path / str(k), volume("u2", k), affine(), acquisition=acq, series_number=k
        )
        for f in info["files"]:
            os.rename(f, both / f"{k}_{os.path.basename(f)}")
    got = read_dicom_volumes(both)
    assert list(got) == ["s0", "s1"]
    assert got["s1"][1]["volume"]["b_vector"] == (0.0, 0.6, 0.8)
    for k, (array, _) in enumerate(got.values()):
        np.testing.assert_array_equal(array, volume("u2", k))


def test_a_single_slice_file(tmp_path):
    x = volume("f4")
    sio.save(tmp_path / "a.dcm", x[0], affine=affine())
    write_dicom(tmp_path / "b.dcm", x[:1], affine())
    for n in "ab":
        got = sio.load(tmp_path / f"{n}.dcm")
        assert abs(got.array - x[0]).max() < 1e-4
    odd = np.arange(15, dtype=np.uint8).reshape(3, 5)
    sio.save(tmp_path / "c.dcm", odd, affine=affine())
    np.testing.assert_array_equal(sio.load(tmp_path / "c.dcm").array, odd)
    np.testing.assert_array_equal(pydicom.dcmread(tmp_path / "c.dcm").pixel_array, odd)
    with pytest.raises(ValueError, match="holds one slice, not 5"):
        write_dicom(tmp_path / "d.dcm", x, affine())


def test_refusals_leave_nothing_behind(tmp_path):
    x, a = volume("f4"), affine()
    sheared = a.copy()
    sheared[:3, 2] += 0.1 * a[:3, 0]
    nan = x.copy()
    nan[3, 2, 1] = np.nan
    cases = [
        ((x, sheared), {}, "row and slice directions are not orthogonal"),
        ((nan, a), {}, "slice 3 holds NaN"),
        ((x[None], a), {}, "each volume as its own series"),
        ((x[:, :0], a), {}, "at least one"),
        ((np.full(SHAPE, 70000), a), {}, "more than 16 bits"),
        ((x, np.diag([1.0, 1, 0, 1])), {}, "a column is zero"),
        ((x, a), {"part": "mag"}, "part is one of"),
        ((x, a), {"acquisition": {"TE": 1.0}}, "no parameter"),
        ((x, a), {"acquisition": {"phase_encode_direction": "AP"}}, "ROW"),
        ((x, a), {"slice_thickness": 0.0}, "positive"),
        ((x, a), {"description": "a" * 65}, "at most 64"),
        ((x, a), {"source": tmp_path}, "not its folder"),
    ]
    for args, options, message in cases:
        with pytest.raises(ValueError, match=message):
            write_dicom(tmp_path / "s", *args, **options)
    with pytest.raises(TypeError, match="real values"):
        write_dicom(tmp_path / "s", x.astype(np.complex64), a)
    with pytest.raises(ValueError, match="needs affine"):
        sio.save(tmp_path / "s", x, format="dicom")
    assert list(tmp_path.iterdir()) == []
    write_dicom(tmp_path / "s", x, a)
    with pytest.raises(ValueError, match="not an empty folder"):
        write_dicom(tmp_path / "s", x, a)
    assert [p.name for p in tmp_path.iterdir()] == ["s"]


def test_the_identity_keywords_are_the_elements_copied(tmp_path):
    """A source with a value in each of them gives each, so the list and the copy are one."""
    text = {"PN": "A^B", "DA": "20200102", "TM": "101112", "AS": "030Y", "DS": "1.5", "UI": "1.2.3"}
    given = {k: text.get(pydicom.datadict.dictionary_VR(k), "X") for k in DICOM_IDENTITY}
    src = write(tmp_path / "src.dcm", np.zeros((4, 4), np.int16), **given)
    write_dicom(tmp_path / "s", volume("i2"), affine(), source=src)
    d = by_instance(tmp_path / "s")[0]
    assert len(given) == 22 and {k: str(d[k].value) for k in given} == given
