"""What `record_identities` and `split_records` return today where the Python owner differs
(`split_utils`, `declared_subjects`; gan_mri #5135). Pinned before the owner ruling is applied."""

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")

KEYS = ("subject_id", "patient_id", "subject", "relative_path", "primary_path", "file_id", "path")


def identity(record):
    try:
        return native.record_identities({k: [record.get(k)] for k in KEYS})[0]
    except ValueError as e:
        return ("raises", str(e))


CASES = [
    ({"subject_id": "Sub-01", "file_id": "a"}, ("Sub-01", "subject_field")),
    ({"subject_id": " p7 ", "file_id": "a"}, (" p7 ", "subject_field")),
    ({"subject_id": "   ", "file_id": "a"}, ("   ", "subject_field")),
    ({"file_id": "2022061001_PD01"}, ("2022061001_PD01", "file")),
    ({"file_id": "123_T101"}, ("123_T101", "file")),
    ({"file_id": "scan"}, ("scan", "file")),
    ({"primary_path": "/d/sub-02/anat/sub-02_T1w.nii.gz"}, ("sub-02", "subject_label")),
    ({"file_id": "2022061001_T101"}, ("2022061001", "m4raw_name")),
]


@pytest.mark.parametrize(("record", "want"), CASES, ids=[str(c[0]) for c in CASES])
def test_the_crate_today(record, want):
    assert identity(record) == want


def test_no_identity_field_raises():
    assert identity({})[0] == "raises"


def test_two_spellings_of_one_subject_land_on_two_sides():
    columns = {"subject_id": ["Sub-01", "sub-01", "c", "d"]}
    strategy = {"kind": "random", "val_fraction": 0.5, "test_fraction": 0.0}
    train, val = native.split_records(columns, {**strategy, "group_by_identity": True}, 0)[:2]
    assert (list(train), list(val)) == ([0, 2], [1, 3])
