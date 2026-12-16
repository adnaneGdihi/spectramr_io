"""`record_identities` against `record_split_identity` and the M4Raw rung."""

import random

import pytest
from _identity_oracle import FILE_KEYS, SUBJECT_KEYS, as_columns, owner_identity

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
    None,
    "",
]
SUBJECTS = [None, "", "P1", "2022061001", "2022061002", "2022061001_T101", "sub-09"]


def native_identity(record):
    try:
        return native.record_identities(as_columns([record]))[0]
    except ValueError as e:
        return ("raises", str(e))


def agree(record):
    py, rs = owner_identity(record), native_identity(record)
    if py[0] == "raises" or rs[0] == "raises":
        assert py[0] == rs[0] == "raises", (record, py, rs)
    else:
        assert tuple(py) == tuple(rs), record


def test_grid_of_names_and_subject_fields_agrees_with_the_owner():
    for name in NAMES:
        for key in FILE_KEYS:
            for subject in SUBJECTS:
                agree({key: name, "subject_id": subject})


@pytest.mark.parametrize("seed", range(20))
def test_random_records_agree_with_the_owner(seed):
    rng = random.Random(seed)
    keys = (*SUBJECT_KEYS, *FILE_KEYS[:3])
    pools = {k: SUBJECTS if k in SUBJECT_KEYS else NAMES for k in keys}
    for _ in range(60):
        agree({k: rng.choice(pools[k]) for k in keys if rng.random() < 0.4})


def test_columns_resolve_every_record_at_once():
    recs = [{"path": "sub-01_a.h5"}, {"path": "/d/2022061001_T101.h5"}, {"path": "x.h5"}]
    got = native.record_identities(as_columns(recs))
    assert got == [("sub-01", "subject_label"), ("2022061001", "m4raw_name"), ("x.h5", "file")]


def test_m4raw_name_is_a_patient_where_python_split_by_file():
    a, b = (native_identity({"path": f"/d/2022061001_{c}.h5"}) for c in ("T101", "FLAIR02"))
    assert a == b == ("2022061001", "m4raw_name")


def test_a_disagreeing_subject_field_raises_naming_both():
    rec = {"subject_id": "2022061002", "path": "/d/2022061001_T101.h5"}
    kind, message = native_identity(rec)
    assert kind == "raises" and "2022061001" in message and "2022061002" in message


def test_table_errors():
    with pytest.raises(ValueError, match="record 1"):
        native.record_identities({"path": ["a", None]})
    with pytest.raises(ValueError, match="not an identity field"):
        native.record_identities({"subjectid": ["a"], "path": ["b"]})
    with pytest.raises(ValueError, match="entries"):
        native.record_identities({"path": ["a", "b"], "subject_id": ["s"]})
    with pytest.raises(TypeError):
        native.record_identities({"path": [3]})
    assert native.record_identities({}) == []
