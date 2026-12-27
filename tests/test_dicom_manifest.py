"""Manifests of DICOM folders: one record per volume with its subject and slice count, pairs of
volumes, split by subject, and nothing of a patient taken from a header."""

import json
import shutil

import numpy as np
import pytest
import spectramr_io as sio
from spectramr_io.read import list_dicom
from spectramr_io.testing.dicom import rotation
from spectramr_io.write import to_dicom_axes, write_dicom

pydicom = pytest.importorskip("pydicom")
from _plain_items import item

SHAPE = (7, 9, 5)
RANDOM = {"kind": "random", "val_fraction": 0.2, "test_fraction": 0.2, "group_by_identity": True}
IDENTITY = {
    "PatientName": "Planted^Person",
    "PatientID": "PLANTED-ID-17",
    "OtherPatientIDs": "PLANTED-OTHER",
    "PatientBirthDate": "19010203",
    "PatientAddress": "1 Planted Street",
    "PatientComments": "planted comment",
    "AccessionNumber": "PLANTEDACC",
    "StudyID": "PLANTEDSTUDY",
    "StudyDate": "19040506",
    "StudyDescription": "planted study text",
    "SeriesDescription": "planted series text",
    "ProtocolName": "planted protocol",
    "ImageComments": "planted image text",
    "InstitutionName": "Planted Hospital",
    "ReferringPhysicianName": "Planted^Doctor",
    "OperatorsName": "Planted^Operator",
    "StationName": "PLANTEDST",
    "StudyInstanceUID": "1.2.826.0.1.3680043.8.498.777",
}


def write(folder, seed=0, shape=SHAPE, **labels):
    x = np.random.default_rng(seed).integers(0, 999, shape).astype(np.int16)
    a = np.eye(4)
    a[:3, :3] = rotation(3) * (0.8, 1.1, 2.5)
    a[:3, 0] *= np.sign(np.linalg.det(a[:3, :3]))
    folder.parent.mkdir(parents=True, exist_ok=True)
    write_dicom(folder, *to_dicom_axes(x, a), **labels)
    return x


def rows(m):
    r = m["records"]
    return [{k: v[i] for k, v in r.items()} for i in range(len(r["id"]))]


@pytest.fixture
def tree(tmp_path):
    """Three subjects with a low and a high field series, and one folder of two volumes."""
    root = tmp_path / "data"
    for n, s in enumerate(("a", "b", "c")):
        write(root / s / "low" / "t1", n, acquisition={"magnetic_field_strength": 0.3})
        write(root / s / "high" / "t1", n + 10, (7, 9, 6))
    both = root / "a" / "maps"
    both.mkdir()
    for n, part in enumerate(("magnitude", "phase"), 1):
        write(tmp_path / part, n, part=part, series_number=n)
        for f in (tmp_path / part).iterdir():
            shutil.move(f, both / f"{part}_{f.name}")
    (root / "notes.txt").write_text("not a series")
    return root


def test_one_record_per_volume_with_its_slices_and_subject(tree):
    r = {x["id"]: x for x in rows(sio.manifest_build(str(tree), "dicom_folders"))}
    assert sorted(r) == sorted(
        [f"{s}/{f}/t1" for s in "abc" for f in ("low", "high")] + ["a/maps#s1", "a/maps#s2"]
    )
    low = r["a/low/t1"]
    assert (low["subject_id"], low["path"], low["contrast"]) == ("a", "a/low/t1", "low_t1")
    assert (low["n_slices"], low["field_strength"]) == (5, 0.3)
    files = list((tree / "a/low/t1").iterdir())
    assert low["size_bytes"] == sum(f.stat().st_size for f in files)
    assert low["mtime_ns"] == max(f.stat().st_mtime_ns for f in files)
    assert r["a/high/t1"]["n_slices"] == 6
    maps = r["a/maps#s2"]
    assert (maps["path"], maps["volume"], maps["contrast"]) == ("a/maps", "s2", "maps_s2")


def test_a_manifest_round_trip_serves_every_record(tree, tmp_path):
    out = tmp_path / "m.json"
    built = sio.manifest_build(str(tree), "dicom_folders", str(out))
    back = sio.manifest_read(str(out))
    assert rows(back) == rows(built) and back["manifest_digest"] == built["manifest_digest"]
    for r in rows(back):
        got = item("dicom_series", f"{back['root']}/{r['path']}", derived=[("volume", r["volume"])])
        assert tuple(got["image"].data.shape) == (1, 7, 9, r["n_slices"])


def test_session_and_split_levels(tmp_path):
    write(tmp_path / "s" / "a" / "visit1" / "t1")
    (r,) = rows(sio.manifest_build(str(tmp_path / "s"), "dicom_session_folders"))
    assert (r["subject_id"], r["session"], r["contrast"]) == ("a", "visit1", "t1")
    for side, s in (("train", "a"), ("train", "b"), ("val", "c")):
        write(tmp_path / "p" / side / s / "t1")
    got = rows(sio.manifest_build(str(tmp_path / "p"), "dicom_split_folders"))
    assert [(r["split_hint"], r["subject_id"]) for r in got] == [
        ("train", "a"),
        ("train", "b"),
        ("val", "c"),
    ]
    write(tmp_path / "p" / "val" / "a" / "t1")
    by_folder = {"kind": "pre_split", "by": "hints"}
    with pytest.raises(ValueError, match=r"1 subject.s. appear in more than one split.*a"):
        sio.load_index(str(tmp_path / "p"), by_folder, 0, profile="dicom_split_folders")


@pytest.mark.parametrize(
    ("profile", "series"),
    [
        ("nist_mrf", ("T1_0011", "T1_0015")),
        ("zenodo_7789414", ("V/Rescan/MEGRE", "V/Scan/MEGRE")),
    ],
)
def test_a_person_of_a_dataset_profile_is_one_subject(tmp_path, profile, series):
    people = [f"S{n:02d}" for n in range(10)]
    for s in people:
        for one in series:
            write(tmp_path / s / one)
    (tmp_path / "nifti").mkdir()
    (tmp_path / "nifti" / "a.nii.gz").write_bytes(b"a conversion")
    got = rows(sio.manifest_build(str(tmp_path), profile))
    assert [(r["subject_id"], r["path"]) for r in got] == [
        (s, f"{s}/{one}") for s in people for one in series
    ]
    for seed in range(3):
        x = sio.load_index(str(tmp_path), RANDOM, seed, profile=profile)
        sides = [{got[i]["subject_id"] for i in x[k]} for k in ("train", "val", "test")]
        assert [len(s) for s in sides] == [6, 2, 2] and len(set.union(*sides)) == 10


def test_a_refusal_names_files_below_the_root_only(tree):
    for f in (tree / "b/low/t1").iterdir():
        d = pydicom.dcmread(f)
        del d.ImagePositionPatient
        d.save_as(f)
    (tree / "c/low/t1/broken.dcm").write_bytes(b"not a DICOM file")
    with pytest.raises(ValueError, match="b/low/t1: volume") as e:
        sio.manifest_build(str(tree), "dicom_folders")
    lines = str(e.value).splitlines()
    assert "c/low/t1/broken.dcm" in lines[2]
    assert not [x for x in lines[1:] if str(tree) in x]
    row = {"path": "b/low/t1", "subject_id": "b", "contrast": "x"}
    with pytest.raises(ValueError, match="^b/low/t1") as e:
        sio.manifest_from_files(str(tree), "dicom_folders", [row])
    assert str(tree) not in str(e.value)


def test_pairs_of_volumes(tree, tmp_path):
    scan = {r["id"]: r for r in rows(sio.manifest_build(str(tree), "dicom_folders"))}

    def pair(a, b):
        keep = ("id", "path", "subject_id", "contrast", "volume")
        return {
            **{k: scan[a][k] for k in keep},
            "target_path": scan[b]["path"],
            "target_volume": scan[b]["volume"],
            "target_contrast": scan[b]["contrast"],
            "pairing_status": "paired",
        }

    want = [pair(f"{s}/low/t1", f"{s}/high/t1") for s in "abc"] + [pair("a/maps#s2", "a/maps#s1")]
    out = tmp_path / "p.json"
    sio.manifest_from_pairs(str(tree), "dicom_folders", want, str(out))
    back = sio.manifest_read(str(out))
    got = rows(back)
    assert [{k: r[k] for k in w} for r, w in zip(got, want, strict=True)] == want
    r = got[-1]
    at = f"{back['root']}/{r['path']}"
    names = [("volume", r["volume"]), ("target_volume", r["target_volume"])]
    x = item("dicom_series", at, links=[("target", at)], derived=names)
    assert not np.array_equal(x["image"].data.numpy(), x["target"].data.numpy())
    with pytest.raises(ValueError, match="the input itself"):
        sio.manifest_from_pairs(str(tree), "dicom_folders", [pair("a/maps#s1", "a/maps#s1")])
    with pytest.raises(ValueError, match="also the target"):
        twice = [pair("a/low/t1", "a/high/t1"), pair("b/low/t1", "a/high/t1")]
        sio.manifest_from_pairs(str(tree), "dicom_folders", twice)


def test_listed_folders_take_their_volume_and_slices_from_the_headers(tree):
    def one(**row):
        given = [{"subject_id": "a", "contrast": "x", **row}]
        return rows(sio.manifest_from_files(str(tree), "dicom_folders", given))[0]

    scan = {r["id"]: r for r in rows(sio.manifest_build(str(tree), "dicom_folders"))}
    for r in (one(path="a/low/t1"), one(path="a/maps", volume="s2")):
        same = scan[r["id"]]
        assert {**r, "contrast": same["contrast"]} == same
    with pytest.raises(ValueError, match="2 volumes and the record names none"):
        one(path="a/maps")
    with pytest.raises(ValueError, match="n_slices"):
        one(path="a/low/t1", n_slices=9)
    with pytest.raises(ValueError, match="target_volume"):
        one(path="a/low/t1", target_volume="s1")


def test_no_subject_is_on_two_sides(tmp_path):
    for n in range(10):
        for f in ("low", "high"):
            write(tmp_path / f"s{n:02d}" / f / "t1", n)
    for seed in range(5):
        x = sio.load_index(str(tmp_path), RANDOM, seed, profile="dicom_folders")
        ids = x["records"]["subject_id"]
        sides = [{ids[i] for i in x[k]} for k in ("train", "val", "test")]
        assert [len(s) for s in sides] == [6, 2, 2]
        assert [len(x[k]) for k in ("train", "val", "test")] == [12, 4, 4]
        assert len(set.union(*sides)) == 10


def test_nothing_of_the_patient_is_in_a_manifest(tree, tmp_path):
    files = list(tree.rglob("*.dcm"))
    assert len(files) == 3 * 11 + 10
    for f in files:
        d = pydicom.dcmread(f)
        for k, v in IDENTITY.items():
            setattr(d, k, v)
        d.save_as(f)
    assert "planted" in str(list_dicom(str(tree / "a/low/t1"))), "the reader itself sees them"
    out = tmp_path / "m.json"
    sio.manifest_build(str(tree), "dicom_folders", str(out), relocatable=True)
    pair = {"subject_id": "a", "contrast": "x", "target_contrast": "y", "pairing_status": "paired"}
    pair |= {"path": "a/low/t1", "target_path": "a/high/t1"}
    listed = tmp_path / "p.json"
    sio.manifest_from_pairs(str(tree), "dicom_folders", [pair], str(listed), relocatable=True)
    for text in (out.read_text(), listed.read_text()):
        assert json.loads(text)["records"]
        found = [k for k, v in IDENTITY.items() if v.lower() in text.lower()]
        assert not found and "planted" not in text.lower()


def test_an_excluded_folder_is_left_out_and_stamped(tree):
    m = sio.manifest_build(str(tree), "dicom_folders", exclude_dirs=["a/maps"])
    assert len(rows(m)) == 6 and m["generated"]["exclude_dirs"] == ["a/maps"]
    with pytest.raises(ValueError, match=r"exclude_dirs names .a/scout."):
        sio.manifest_build(str(tree), "dicom_folders", exclude_dirs=["a/scout"])
