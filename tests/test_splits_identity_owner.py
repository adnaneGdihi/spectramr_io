"""The owner ruling of gan_mri #5135 through the wheel: the identity is stripped and casefolded,
`naming` picks the rule that reads a patient off a file name, and a release-name patient is
tagged `m4raw_name`. The casefold and strip tables are held to CPython over every code point."""

import sys
import unicodedata

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")

KEYS = ("subject_id", "patient_id", "subject", "relative_path", "primary_path", "file_id", "path")


def identity(record, naming=None):
    columns = {k: [record.get(k)] for k in KEYS}
    try:
        return native.record_identities(columns, naming=naming)[0]
    except ValueError as e:
        return ("raises", str(e))


CASES = [
    ({"subject_id": "Sub-01", "file_id": "a"}, ("sub-01", "subject_field")),
    ({"subject_id": " p7 ", "file_id": "a"}, ("p7", "subject_field")),
    ({"subject_id": "   ", "file_id": "a"}, ("a", "file")),
    ({"file_id": "2022061001_PD01"}, ("2022061001_pd01", "file")),
    ({"file_id": "123_T101"}, ("123_t101", "file")),
    ({"file_id": "scan"}, ("scan", "file")),
    ({"primary_path": "/d/sub-02/anat/sub-02_T1w.nii.gz"}, ("sub-02", "subject_label")),
    ({"file_id": "2022061001_T101"}, ("2022061001", "m4raw_name")),
]


@pytest.mark.parametrize(("record", "want"), CASES, ids=[str(c[0]) for c in CASES])
def test_the_default_rule(record, want):
    assert identity(record) == want
    assert identity(record, "release") == want


M4RAW = [
    ({"file_id": "2022061001_PD01"}, ("2022061001", "m4raw_name")),
    ({"file_id": "123_T101"}, ("123", "m4raw_name")),
    ({"primary_path": "/x/2022061001_FLAIR02.h5"}, ("2022061001", "m4raw_name")),
    ({"file_id": "2022061001_T101", "subject_id": "2022061001"}, ("2022061001", "subject_field")),
    ({"file_id": "2022061001_T101", "subject_id": "2022061001_T101"}, ("2022061001", "m4raw_name")),
]


@pytest.mark.parametrize(("record", "want"), M4RAW, ids=[str(c[0]) for c in M4RAW])
def test_m4raw_reads_every_name_that_parses(record, want):
    assert identity(record, "m4raw") == want


@pytest.mark.parametrize(
    "record",
    [
        {"file_id": "scan"},
        {"file_id": "file1000"},
        {"primary_path": "/d/sub-02/anat/sub-02_T1w.nii.gz"},
        {"subject_id": "sub-01", "file_id": "a"},
        {"subject_id": "p7", "file_id": "2022061001_T101"},
        {},
    ],
    ids=str,
)
def test_m4raw_refuses_what_names_no_patient(record):
    assert identity(record, "m4raw")[0] == "raises"


def test_no_identity_field_raises_under_the_default_rule_too():
    assert identity({})[0] == "raises"


def test_an_unknown_naming_rule_raises_with_the_legal_ones():
    with pytest.raises(ValueError, match=r"'release', 'm4raw'"):
        native.record_identities({"path": ["a"]}, naming="fastmri")
    with pytest.raises(ValueError, match="unknown naming rule"):
        native.split_records({"path": ["a"]}, {"kind": "random"}, 0, naming="M4RAW")


def test_two_spellings_of_one_subject_land_on_one_side():
    columns = {"subject_id": ["Sub-01", "sub-01", "c", "d"]}
    strategy = {"kind": "random", "val_fraction": 0.5, "test_fraction": 0.0}
    for seed in range(8):
        train, val = native.split_records(columns, {**strategy, "group_by_identity": True}, seed)[
            :2
        ]
        sides = [set(train), set(val)]
        assert any({0, 1} <= s for s in sides), (seed, sides)


def test_subject_lists_match_the_folded_identities():
    columns = {"subject_id": ["Sub-01", "sub-01", "Sub-02", "sub-03"]}
    strategy = {"kind": "pre_split", "by": "subjects", "val": ["SUB-01"], "test": [" sub-03 "]}
    train, val, test = native.split_records(columns, strategy, 0)[:3]
    assert (list(train), list(val), list(test)) == ([2], [0, 1], [3])


def test_the_naming_rule_is_stamped_in_the_provenance():
    columns = {"file_id": ["123_T101", "123_T102", "456_T101"]}
    strategy = {
        "kind": "random",
        "val_fraction": 0.4,
        "test_fraction": 0.0,
        "group_by_identity": True,
    }
    out = native.split_records(columns, strategy, 0, naming="m4raw")
    assert out[4]["naming"] == "m4raw"
    assert native.split_records(columns, strategy, 0)[4]["naming"] == "release"


def test_m4raw_keeps_a_non_release_patient_on_one_side():
    names = [f"{p}_T10{r}" for p in ("123", "456", "789", "012") for r in (1, 2)]
    strategy = {"kind": "random", "val_fraction": 0.5, "test_fraction": 0.0}
    strategy["group_by_identity"] = True
    split = native.split_records
    straddles = []
    for seed in range(8):
        for naming in ("m4raw", None):
            train, val = split({"file_id": names}, strategy, seed, naming=naming)[:2]
            whole = all((i ^ 1) in side for side in (set(train), set(val)) for i in side)
            straddles.append((naming, not whole))
    assert not any(bad for naming, bad in straddles if naming == "m4raw")
    # The default rule reads none of these names as a patient, so the planted pair splits.
    assert any(bad for naming, bad in straddles if naming is None)


def _wide(chars):
    return {"subject_id": ["a" + c + "a" for c in chars]}


def test_casefold_agrees_with_cpython_for_every_code_point():
    chars = [chr(c) for c in range(sys.maxunicode + 1) if not 0xD800 <= c <= 0xDFFF]
    got = native.record_identities(_wide(chars))
    # A code point Unicode added after CPython 3.12's 15.0 has no casefold there to compare.
    off = [
        c
        for c, (k, _) in zip(chars, got, strict=True)
        if k != ("a" + c + "a").casefold() and unicodedata.category(c) != "Cn"
    ]
    assert off == []


def test_strip_agrees_with_cpython_for_every_code_point():
    chars = [chr(c) for c in range(sys.maxunicode + 1) if not 0xD800 <= c <= 0xDFFF]
    cols = {"subject_id": [c + "x" + c for c in chars]}
    got = native.record_identities(cols)
    off = [
        c
        for c, (k, _) in zip(chars, got, strict=True)
        if k != (c + "x" + c).strip().casefold() and unicodedata.category(c) != "Cn"
    ]
    assert off == []
