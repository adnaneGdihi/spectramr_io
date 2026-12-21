"""The crate's split identity, digest, `require_file_ids` and guard against the Python owners.

``goldens/split_identity_golden.json`` freezes what ``split_guard`` / ``split_utils`` /
``file_identity`` returned for the 19 cases of gan_mri's characterization test, real fastMRI and M4Raw
file names, case / whitespace / unicode variants and every record kind they accept
(``gen_split_identity_golden.py``). Published split hashes must stay bit-identical, so the digest
and the key are compared byte for byte; the identity and the guard differ from the Python only
where the crate resolves an M4Raw release name (``ELECTED``), the election of the 2026-12-20 ruling.
Not ported: a record with no identity (Python keys it ``record-<id()>``, a per-process number),
which raises here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath

import pytest
from _split_golden import build, d

native = pytest.importorskip("spectramr_io", reason="build it first")
if not hasattr(native, "guard_splits"):
    pytest.skip("installed spectramr_io predates guard_splits", allow_module_level=True)

GOLDEN = json.loads((Path(__file__).parent / "goldens" / "split_identity_golden.json").read_text())
FILE_KEYS = ("relative_path", "primary_path", "file_id", "path", "file", "input")
RELEASE = re.compile(r"\d{10}_(?:FLAIR|GRE|T1|T2)\d{2}", re.ASCII)
RECORDS = sorted(GOLDEN["records"].items())
GUARDS = sorted(GOLDEN["guards"].items())


def _field(record, key):
    return record.get(key) if hasattr(record, "get") else getattr(record, key, None)


def release_form(record) -> bool:
    """The crate's M4Raw rung applies: the file name is exactly an M4Raw release name."""
    name = (
        str(record)
        if isinstance(record, (str, PurePosixPath))
        else (
            _field(record, "file_id")
            or next((_field(record, k) for k in FILE_KEYS if _field(record, k)), None)
        )
    )
    return (
        name is not None
        and RELEASE.fullmatch(PurePosixPath(str(name)).name.split(".")[0]) is not None
    )


def refused(fn):
    try:
        return fn()
    except ValueError as exc:
        return {"raises": type(exc).__name__, "message": str(exc)}


@pytest.mark.parametrize(("name", "case"), RECORDS, ids=[n for n, _ in RECORDS])
def test_record_key_digest_and_file_ids_are_bit_identical(name, case):
    rec = build(case["spec"])
    if case["key"] is None:
        with pytest.raises(ValueError, match="no deterministic split key"):
            native.record_split_key(rec)
        return
    assert native.record_split_key(rec) == case["key"]
    assert native.records_digest([rec]) == case["digest"]
    got = refused(
        lambda: native.require_file_ids([build(case["spec"])], dataset="d'ata", where="the w")
    )
    want = case["file_ids"]
    if isinstance(want, dict):
        assert got == {"raises": "MissingFileIdError", "message": want["message"]}
    else:
        assert got == want


@pytest.mark.parametrize(("name", "case"), RECORDS, ids=[n for n, _ in RECORDS])
def test_record_identity_equals_python_except_for_release_names(name, case):
    rec = build(case["spec"])
    want = case["identity"]
    got = refused(lambda: native.record_split_identity(rec))
    got = list(got) if isinstance(got, tuple) else got
    if name in BLANK_SUBJECT_IDENTITY:
        assert want[1] == "subject_field" and got == BLANK_SUBJECT_IDENTITY[name]
        return
    if got == want:
        return
    assert release_form(rec), f"differs without a release-form name: python {want}, crate {got}"
    if isinstance(got, dict):  # a subject field that contradicts the name
        assert "its file name names patient" in got["message"]
    else:
        assert got[1] == "m4raw_name"
        assert re.fullmatch(r"\d{10}", got[0])


@pytest.mark.parametrize("name", sorted(GOLDEN["digests"]))
def test_digest_of_a_record_list(name):
    case = GOLDEN["digests"][name]
    recs = [build(r) for r in case["records"]]
    assert native.records_digest(recs) == case["sha256"]
    assert native.records_digest(iter(recs)) == case["sha256"]


def test_digest_is_order_independent_and_sees_every_record():
    recs = [build(r) for r in GOLDEN["digests"]["fastmri_40"]["records"]]
    assert native.records_digest(recs[::-1]) == GOLDEN["digests"]["fastmri_40"]["sha256"]
    assert native.records_digest(recs[:-1]) != GOLDEN["digests"]["fastmri_40"]["sha256"]
    assert native.records_digest(
        [*recs[:-1], build(d(subject_id="other", file_id="x"))]
    ) != native.records_digest(recs)


# gan_mri #5135 (spectramr_io #179): a subject field blank once stripped is no subject, so the file
# name decides; the Python owner read it as the identity "" and joined unrelated records.
BLANK_SUBJECT_IDENTITY = {"subject_only_spaces": ["f", "file"]}
BLANK_SUBJECT_GUARDS = {"whitespace_only_subject"}

# Cases where the crate answers differently on purpose (an unstamped M4Raw release name).
ELECTED = {
    "m4raw_unstamped_one_patient": {"raises": "SplitLeakError"},
    "m4raw_unstamped_disjoint": {"source": "m4raw_name"},
    "m4raw_stamped_contradicts_name": {"raises": "SplitIdentityError"},
}


def _guard(case):
    return refused(
        lambda: native.guard_splits(
            {k: [build(r) for r in v] for k, v in case["splits"].items()}, "ds"
        )
    )


@pytest.mark.parametrize(("name", "case"), GUARDS, ids=[n for n, _ in GUARDS])
def test_guard_equals_the_python_owner(name, case):
    got, want = _guard(case), case["result"]
    if name in BLANK_SUBJECT_GUARDS:
        assert want["raises"] == "SplitLeakError"
        assert set(got) == set(case["splits"])
        for split, recs in case["splits"].items():
            assert got[split] == {
                "identity_source": "file",
                "n_identities": len(recs),
                "n_records": len(recs),
                "records_sha256": native.records_digest([build(r) for r in recs]),
            }
        return
    if name in ELECTED:
        expect = ELECTED[name]
        if "raises" in expect:
            assert got["raises"] == expect["raises"]
        else:
            assert got == {k: {**v, "identity_source": expect["source"]} for k, v in want.items()}
        return
    assert got == want


def test_guard_is_a_leak_when_one_subject_sits_in_two_splits():
    splits = {
        "train": [{"subject_id": "a", "file_id": "f1"}],
        "val": [{"subject_id": "a", "file_id": "f2"}],
    }
    with pytest.raises(native.SplitLeakError, match="share 1 identities"):
        native.guard_splits(splits, "x")
    assert issubclass(native.SplitLeakError, ValueError)


def test_guard_refuses_a_record_without_identity_or_file_id():
    with pytest.raises(native.SplitIdentityError, match="record 0 carries no subject"):
        native.guard_splits({"train": [{}]}, "x")
    with pytest.raises(native.MissingFileIdError, match="has no file_id"):
        native.guard_splits({"train": [{"subject_id": "a"}]}, "x")


def test_the_source_table_ranks_every_label_the_crate_can_stamp():
    assert native.SPLIT_SOURCE_RANK == {
        "synthetic": 0, "subject_field": 1, "subject_label": 2, "m4raw_name": 3, "file": 4,
    }  # fmt: skip


@pytest.mark.parametrize(("value", "want"), sorted(GOLDEN["normalise"].items()))
def test_normalise_identity_is_strip_then_casefold(value, want):
    assert native.normalise_identity(value) == want


def test_casefold_table_matches_the_interpreter_over_every_code_point():
    assert GOLDEN["unidata"] == __import__("unicodedata").unidata_version, "regenerate casefold.txt"
    chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    got = native.normalise_identities(chars)
    bad = [(hex(ord(c)), g) for c, g in zip(chars, got, strict=True) if g != c.strip().casefold()]
    assert bad == []
    assert native.normalise_identities(["\x1cA\x1f", "Stra\u00dfe", "\u03a3"]) == [
        "a",
        "strasse",
        "\u03c3",
    ]
