"""`generated.filter` through the wheel: absent leaves a manifest unchanged, present is strict."""

import hashlib

import pytest

native = pytest.importorskip("spectramr_io")
if not hasattr(native, "manifest_from_files"):
    pytest.skip("the wheel predates the list builders", allow_module_level=True)

WHEN = "2026-12-20T00:00:00Z"
GENERATED = [
    "tool",
    "crate_version",
    "created_utc",
    "builder",
    "tree_digest",
    "exclude_dirs",
    "records_digest",
    "digest_algorithm",
]
FILTER = {
    "name": "min_reps",
    "min_reps": 2,
    "group_key": ["parent(path)", "subject_id", "contrast"],
    "scan_tree_digest": "t",
    "scan_records_digest": "r",
    "records_scanned": 3,
    "records_kept": 2,
    "groups_dropped": ["b/s3/T1w_64mT"],
}


@pytest.fixture
def listed(tmp_path):
    root = tmp_path / "listed"
    for f in ("a/in1.nii.gz", "a/in2.nii.gz"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(f.encode())
    return root


def rows():
    return [
        {"path": f"a/in{i}.nii.gz", "subject_id": f"s{i}", "contrast": "T1w_64mT"} for i in (1, 2)
    ]


def build(root, out=None, **kw):
    return native.manifest_from_files(
        str(root), "flat_nifti", rows(), out=out and str(out), created_utc=WHEN, **kw
    )


def test_absent_filter_leaves_the_manifest_and_its_digest_unchanged(listed, tmp_path):
    plain, explicit = tmp_path / "plain.json", tmp_path / "none.json"
    a, b = build(listed, plain), build(listed, explicit, filter=None)
    assert list(a["generated"]) == GENERATED == list(b["generated"])
    assert b'"filter"' not in plain.read_bytes()  # the root path, which holds the test name, is stamped
    assert (
        plain.read_bytes() == explicit.read_bytes() and a["manifest_digest"] == b["manifest_digest"]
    )


def test_a_filter_is_stamped_read_back_and_digested(listed, tmp_path):
    out, plain = tmp_path / "f.json", tmp_path / "plain.json"
    b = build(listed, out, filter=FILTER)
    assert b["generated"]["filter"] == FILTER and list(b["generated"]) == [*GENERATED, "filter"]
    r = native.manifest_read(str(out))
    assert r["generated"]["filter"] == FILTER
    assert r["manifest_digest"] == hashlib.blake2b(out.read_bytes(), digest_size=32).hexdigest()
    assert b["manifest_digest"] != build(listed, plain)["manifest_digest"]
    other = build(listed, tmp_path / "o.json", filter={**FILTER, "min_reps": 3})
    assert other["manifest_digest"] != b["manifest_digest"]


def drop(key):
    return {k: v for k, v in FILTER.items() if k != key}


@pytest.mark.parametrize(
    ("filter", "needle", "exc"),
    [
        ({**FILTER, "extra": 1}, 'unknown key "extra"', ValueError),
        (drop("min_reps"), "min_reps: required key is missing", ValueError),
        ({**FILTER, "min_reps": "2"}, "min_reps: expected a non-negative integer", ValueError),
        ({**FILTER, "min_reps": 1}, "1 is below 2", ValueError),
        ({**FILTER, "min_reps": 0}, "0 is below 2", ValueError),
        ({**FILTER, "name": "max_reps"}, "max_reps", ValueError),
        ({**FILTER, "groups_dropped": "b"}, "groups_dropped: expected an array", ValueError),
        ({**FILTER, "records_kept": 3}, "3 but the file has 2 records", ValueError),
        ({**FILTER, "group_key": []}, "must name the columns", ValueError),
        ({**FILTER, "scan_tree_digest": ""}, "must not be empty", ValueError),
        ({**FILTER, "min_reps": 2.5}, "min_reps", ValueError),
        ([FILTER], "filter: expected a dict", TypeError),
        ({1: 2}, "keys are str", TypeError),
    ],
)
def test_a_bad_filter_raises(listed, filter, needle, exc):
    with pytest.raises(exc, match=needle):
        build(listed, filter=filter)
