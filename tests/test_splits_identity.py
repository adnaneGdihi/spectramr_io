"""`record_identities` against `record_split_identity` and the M4Raw rung."""

import random

import pytest
from _identity_oracle import owner_identity

native = pytest.importorskip("spectramr_io", reason="build it first")

NAMES = [
    "sub-01/anat/sub-01_T1w.nii.gz",
    "sub-01_T2w.nii.gz",
    "resub-01_x.h5",
    "x/sub-ab_sub-cd.h5",
    "sub-.h5",
    "case7.h5",
    "/data/file1000000.h5",
    "file_brain_AXT1_201_6002717.h5",
    "/d/2022061001_T101.h5",
    "2022061001_FLAIR02",
    "2022061002_GRE01.h5",
    "2022061001_T101x.h5",
    "022061001_T101.h5",
    "2022061001_PD01.h5",
    "/d/sub-03/2022061001_T101.h5",
]
SUBJECTS = [None, "", "P1", "2022061001", "2022061002", "2022061001_T101", "sub-09"]


def native_identity(record):
    try:
        return native.record_identities([record])[0]
    except ValueError as e:
        return ("raises", str(e))


def agree(record):
    py, rs = owner_identity(record), native_identity(record)
    if py[0] == "raises" or rs[0] == "raises":
        assert py[0] == rs[0] == "raises", (record, py, rs)
    else:
        assert tuple(py) == tuple(rs), record


def test_grid_of_names_and_subject_fields_agrees_with_the_owner():
    keys = ["relative_path", "primary_path", "file_id", "path", "file", "input"]
    for name in [*NAMES, None, ""]:
        for key in keys:
            for subject in SUBJECTS:
                agree({key: name, "subject_id": subject})


@pytest.mark.parametrize("seed", range(20))
def test_random_records_agree_with_the_owner(seed):
    rng = random.Random(seed)
    keys = ["subject_id", "patient_id", "subject", "relative_path", "primary_path", "file_id"]
    subject_keys = {"subject_id", "patient_id", "subject"}
    pools = {k: SUBJECTS if k in subject_keys else [*NAMES, None, ""] for k in keys}
    for _ in range(60):
        agree({k: rng.choice(pools[k]) for k in keys if rng.random() < 0.4})


def test_m4raw_name_is_a_patient_where_python_split_by_file():
    a, b = (native_identity({"path": f"/d/2022061001_{c}.h5"}) for c in ("T101", "FLAIR02"))
    assert a == b == ("2022061001", "m4raw_name")
    assert native.record_identities([{"path": "/d/other.h5"}]) == [("/d/other.h5", "file")]


def test_table_errors():
    with pytest.raises(ValueError, match="record 1"):
        native.record_identities([{"path": "a"}, {}])
    with pytest.raises(ValueError, match="not an identity field"):
        native.record_identities([{"subjectid": "a", "path": "b"}])
    with pytest.raises(TypeError):
        native.record_identities([{"path": 3}])


# --- planted violations ---


def test_planted_a_file_before_label_order_is_caught():
    rec = {"path": "sub-01_T1w.nii.gz"}
    assert native_identity(rec) == ("sub-01", "subject_label")
    with pytest.raises(AssertionError):
        assert native_identity(rec) == (rec["path"], "file")


def test_planted_a_disagreeing_subject_field_raises():
    rec = {"subject_id": "2022061002", "path": "/d/2022061001_T101.h5"}
    assert native_identity(rec)[0] == "raises"
    assert "2022061001" in native_identity(rec)[1]


def test_planted_a_lookalike_name_is_not_read_as_m4raw():
    for name in ("2022061001_T101x.h5", "022061001_T101.h5", "2022061001_PD01.h5"):
        assert native_identity({"path": name})[1] == "file"


def test_planted_a_record_with_no_identity_raises():
    assert native_identity({"path": None, "subject_id": ""})[0] == "raises"
