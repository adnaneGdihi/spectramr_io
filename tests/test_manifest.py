"""Manifest v1 through the wheel: build, read, load_index, and every refusal planted."""

import hashlib
import json

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
if not hasattr(native, "manifest_build"):
    pytest.skip("the wheel predates manifest v1", allow_module_level=True)

RANDOM = {"kind": "random", "val_fraction": 0.2, "test_fraction": 0.2, "group_by_identity": True}
ORDER = [
    "id",
    "subject_id",
    "path",
    "contrast",
    "session",
    "site",
    "repetition",
    "slice",
    "n_slices",
    "target_path",
    "target_contrast",
    "pairing_status",
    "split_hint",
    "field_strength",
    "coil_map_path",
    "qc",
    "size_bytes",
    "mtime_ns",
]


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "m4raw"
    for i in range(12):
        for name in (f"T1{1:02d}", f"T1{2:02d}", "FLAIR01"):
            d = root / ("multicoil_train" if i < 8 else "multicoil_val")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"20220610{i:02d}_{name}.h5").write_bytes(b"x" * (i + 1))
    return root


@pytest.fixture
def built(tree, tmp_path):
    out = tmp_path / "manifest.json"
    return native.manifest_build(str(tree), "m4raw_data_slicechunked", out=str(out)), out


def as_rows(cols):
    n = len(cols["id"])
    return [{k: cols[k][i] for k in cols} for i in range(n)]


def records_sha(records):
    if isinstance(records, dict):
        records = as_rows(records)
    """The independent oracle of `records_digest`: json.dumps of each row, one per line."""
    rows = [json.dumps({k: r[k] for k in ORDER if r.get(k) is not None}) for r in records]
    text = "[" + "".join(("\n" if i == 0 else ",\n") + row for i, row in enumerate(rows)) + "]"
    return hashlib.blake2b(text.encode(), digest_size=32).hexdigest()


def plant(out, tmp_path, edit, rehash=True):
    doc = json.loads(out.read_text())
    edit(doc)
    if rehash:
        doc["generated"]["records_digest"] = records_sha(doc["records"])
    bad = tmp_path / "planted.json"
    bad.write_text(json.dumps(doc))
    return bad


def refuses(path, needle):
    with pytest.raises(ValueError) as e:
        native.manifest_read(str(path))
    assert needle in str(e.value) and path.name in str(e.value), str(e.value)


def test_round_trip_build_read_is_identical(built):
    b, out = built
    r = native.manifest_read(str(out))
    for key in ("dataset", "layout", "data_root", "records", "generated"):
        assert r[key] == b[key], key
    assert (
        r["manifest_digest"] == b["manifest_digest"] == hashlib.blake2b(out.read_bytes(), digest_size=32).hexdigest()
    )
    assert len(r["records"]["id"]) == 36 and r["dataset"]["counts"]["subjects"] == 12


def test_records_digest_matches_an_independent_hash(built):
    b, _ = built
    assert b["generated"]["records_digest"] == records_sha(b["records"])
    assert b["generated"]["digest_algorithm"] == "blake2b-256"


def test_load_index_directory_equals_manifest_and_stamps_provenance(tree, built):
    _, out = built
    a = native.load_index(str(tree), RANDOM, 11, profile="m4raw_data_slicechunked")
    m = native.load_index(str(out), RANDOM, 11)
    for k in ("train", "val", "test"):
        assert np.array_equal(a[k], m[k])
    assert len(a["train"]) + len(a["val"]) + len(a["test"]) == 36
    p, d = m["provenance"], a["provenance"]
    assert (p["source"], d["source"], d["manifest_digest"]) == ("manifest", "directory", None)
    assert p["manifest_digest"] == hashlib.blake2b(out.read_bytes(), digest_size=32).hexdigest()
    assert p["records_digest"] == d["records_digest"] == records_sha(m["records"])
    assert (p["seed"], p["strategy"], p["manifest_version"]) == (11, RANDOM, "1")
    assert p["select"]["few_shot"] is None and p["select"]["caps"] == {"train": None, "val": None, "test": None}
    assert p["crate_version"] and p["dataset_kind"] == "m4raw_data_slicechunked"
    other = native.load_index(str(out), RANDOM, 12)
    assert not np.array_equal(other["test"], m["test"]), "the seed is the caller's"
    again = native.load_index(str(out), RANDOM, 11)
    assert np.array_equal(again["train"], m["train"])


def test_subjects_stay_whole_and_the_split_hint_strategy_reads_the_tree(built):
    _, out = built
    r = native.load_index(str(out), RANDOM, 3)
    subj = r["records"]["subject_id"]
    side = {tuple(sorted({subj[i] for i in r[k]})) for k in ("train", "val", "test")}
    assert sum(len(s) for s in side) == len(set(subj))
    hints = native.load_index(str(out), {"kind": "pre_split", "by": "hints"}, 0)
    assert len(hints["val"]) == 12 and len(hints["train"]) == 24


def test_select_and_unknown_strategy_keys(built):
    _, out = built
    r = native.load_index(str(out), RANDOM, 5, select={"few_shot": (2, 9)})
    assert len(r["few_shot_subjects"]) == 2
    assert r["provenance"]["select"]["few_shot"] == [2, 9]
    with pytest.raises(ValueError):
        native.load_index(str(out), {**RANDOM, "bogus": 1}, 5)


def test_unknown_key_is_refused(built, tmp_path):
    _, out = built
    refuses(plant(out, tmp_path, lambda d: d.update(surprise=1)), 'unknown key "surprise"')
    refuses(
        plant(out, tmp_path, lambda d: d["dataset"]["source"].update(bogus=1)),
        "dataset.source: unknown key",
    )
    refuses(
        plant(out, tmp_path, lambda d: d["records"][0].update(idx=1)), "records[0]: unknown key"
    )


@pytest.mark.parametrize("version", ["2", "3.0", 1, None, "v1"])
def test_other_versions_are_refused_by_name(built, tmp_path, version):
    _, out = built
    refuses(
        plant(out, tmp_path, lambda d: d.update(manifest_version=version), False),
        "unsupported manifest_version",
    )


def test_pickle_and_unextracted_zip_are_refused(tree, tmp_path):
    for name, word in (("old.pkl", "pickle"), ("old.zip", "zip")):
        with pytest.raises(ValueError, match=word):
            native.manifest_read(str(tmp_path / name))
    zdir = tmp_path / "z"
    zdir.mkdir()
    (zdir / "data.zip").write_bytes(b"PK")
    with pytest.raises(ValueError, match="unextracted zip"):
        native.manifest_build(str(zdir), "m4raw_data_slicechunked")
    with pytest.raises(ValueError, match="unextracted zip"):
        native.manifest_build(str(zdir / "data.zip"), "m4raw_data_slicechunked")


def test_record_pickle_and_zip_paths_are_refused(built, tmp_path):
    _, out = built
    refuses(plant(out, tmp_path, lambda d: d["records"][0].update(path="a/b.pkl")), "pickle")
    refuses(
        plant(out, tmp_path, lambda d: d["records"][0].update(target_path="a/b.zip")),
        "unextracted zip",
    )


@pytest.mark.parametrize("bad", ["../x.h5", "a/../../x.h5", "/etc/passwd", "a//b.h5", "a\\b.h5"])
def test_paths_cannot_escape_the_data_root(built, tmp_path, bad):
    _, out = built
    refuses(plant(out, tmp_path, lambda d: d["records"][0].update(path=bad)), "records[0].path")


def test_duplicate_ids_and_an_edited_record(built, tmp_path):
    _, out = built
    refuses(
        plant(out, tmp_path, lambda d: d["records"][1].update(id=d["records"][0]["id"])),
        "duplicate record id",
    )
    refuses(
        plant(out, tmp_path, lambda d: d["records"][0].update(contrast="other"), False),
        "generated.records_digest",
    )


def test_unknown_standard_and_kind(built, tmp_path):
    _, out = built
    refuses(
        plant(out, tmp_path, lambda d: d["dataset"]["standards"].append("dicomm")),
        'unknown standard "dicomm"',
    )
    refuses(
        plant(out, tmp_path, lambda d: d["dataset"]["data_kinds"].append("k-space")),
        "unknown data_kind",
    )
    refuses(
        plant(out, tmp_path, lambda d: d["dataset"].pop("domain")),
        "dataset.domain: required key is missing",
    )


def test_missing_data_root_and_missing_profile(built, tree, tmp_path):
    _, out = built
    refuses(
        plant(out, tmp_path, lambda d: d.update(data_root="/nonexistent/root")), "does not exist"
    )
    with pytest.raises(ValueError, match="needs a profile"):
        native.load_index(str(tree), RANDOM, 1)
    with pytest.raises(ValueError, match="no dataset profile"):
        native.manifest_build(str(tree), "fastmri")
    assert "ulf_paired_64mt_3t" in native.manifest_profiles()


def test_relocatable_manifest_moves_with_its_tree(tree, tmp_path):
    out = tree / "manifest.json"
    native.manifest_build(str(tree), "m4raw_data_slicechunked", out=str(out), relocatable=True)
    moved = tmp_path / "elsewhere"
    tree.rename(moved)
    r = native.manifest_read(str(moved / "manifest.json"))
    assert r["data_root"] == "" and r["root"] == str(moved)
    assert r["records"]["path"][0].startswith("multicoil_")
