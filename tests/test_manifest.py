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
    "volume",
    "target_path",
    "target_volume",
    "target_contrast",
    "pairing_status",
    "split_hint",
    "field_strength",
    "coil_map_path",
    "qc",
    "size_bytes",
    "mtime_ns",
]


M4RAW_EXCLUDED = ("gre_data", "motion")


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "m4raw"
    for i in range(12):
        for name in (f"T1{1:02d}", f"T1{2:02d}", "FLAIR01"):
            d = root / ("multicoil_train" if i < 8 else "multicoil_val")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"20220610{i:02d}_{name}.h5").write_bytes(b"x" * (i + 1))
    for d in M4RAW_EXCLUDED:
        (root / d).mkdir()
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
        r["manifest_digest"]
        == b["manifest_digest"]
        == hashlib.blake2b(out.read_bytes(), digest_size=32).hexdigest()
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
    assert p["select"]["few_shot"] is None and p["select"]["caps"] == {
        "train": None,
        "val": None,
        "test": None,
    }
    assert p["crate_version"] and p["dataset_kind"] == "m4raw_data_slicechunked"
    other = native.load_index(str(out), RANDOM, 12)
    assert not np.array_equal(other["test"], m["test"]), "the seed is the caller's"
    again = native.load_index(str(out), RANDOM, 11)
    assert np.array_equal(again["train"], m["train"])


def test_load_index_reads_and_stamps_the_naming_rule(built):
    _, out = built
    assert native.load_index(str(out), RANDOM, 3)["provenance"]["naming"] == "release"
    m4 = native.load_index(str(out), RANDOM, 3, naming="m4raw")
    assert m4["provenance"]["naming"] == "m4raw"
    with pytest.raises(ValueError, match="unknown naming rule"):
        native.load_index(str(out), RANDOM, 3, naming="fastmri")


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


needs_lists = pytest.mark.skipif(
    not hasattr(native, "manifest_from_files"), reason="the wheel predates the list builders"
)


@pytest.fixture
def listed(tmp_path):
    root = tmp_path / "listed"
    for f in ("a/in1.nii.gz", "a/in2.nii.gz", "b/t1.nii.gz", "b/t2.nii.gz"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(f.encode())
    return root


def file_rows():
    return [
        {"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "T1w_64mT", "split_hint": "train"},
        {
            "path": "a/in2.nii.gz",
            "subject_id": "s2",
            "contrast": "T1w_64mT",
            "id": "two",
            "field_strength": 0.064,
        },
    ]


def pair_rows():
    return [
        {
            "path": f"a/in{i}.nii.gz",
            "subject_id": f"s{i}",
            "contrast": f"T{i}w_64mT",
            "target_path": f"b/t{i}.nii.gz",
            "target_contrast": f"acq-highres_T{i}w_3T",
            "pairing_status": "paired",
        }
        for i in (1, 2)
    ]


@needs_lists
def test_file_list_matches_the_strict_table_and_its_digests(listed, tmp_path):
    out = tmp_path / "files.json"
    b = native.manifest_from_files(str(listed), "flat_nifti", file_rows(), out=str(out))
    r = native.manifest_read(str(out))
    assert r["records"] == b["records"] and r["manifest_digest"] == b["manifest_digest"]
    assert b["records"]["id"] == ["a/in1.nii.gz", "two"] and b["records"]["size_bytes"] == [12, 12]
    assert b["generated"]["records_digest"] == records_sha(b["records"])
    assert b["generated"]["digest_algorithm"] == "blake2b-256"
    again = native.manifest_from_files(
        str(listed), "flat_nifti", file_rows(), created_utc=b["generated"]["created_utc"]
    )
    assert again["generated"] == b["generated"]


@needs_lists
def test_pairs_carry_targets_and_split_by_subject(listed, tmp_path):
    b = native.manifest_from_pairs(
        str(listed), "ulf_paired_64mt_3t", pair_rows(), out=str(tmp_path / "p.json")
    )
    assert b["records"]["target_path"] == ["b/t1.nii.gz", "b/t2.nii.gz"]
    r = native.load_index(str(tmp_path / "p.json"), {**RANDOM, "test_fraction": 0.0}, 1)
    assert r["provenance"]["records_digest"] == records_sha(r["records"])


@needs_lists
@pytest.mark.parametrize(
    ("make", "needle"),
    [
        (lambda r: r[0].update(colour="red"), "colour"),
        (lambda r: r[0].update(size_bytes=3), "measured"),
        (lambda r: r[0].update(target_path="b/t1.nii.gz"), "no targets"),
        (
            lambda r: r[1].update(id="a/in1.nii.gz") or r[0].update(id="a/in1.nii.gz"),
            "duplicate record id",
        ),
        (lambda r: r[0].update(path="a/none.nii.gz"), "none.nii.gz"),
    ],
)
def test_file_list_refusals(listed, make, needle):
    rows = file_rows()
    make(rows)
    with pytest.raises(ValueError, match=needle):
        native.manifest_from_files(str(listed), "flat_nifti", rows)


@needs_lists
def test_pairs_may_share_a_target_as_the_scan_does(listed, tmp_path):
    rows = pair_rows()
    rows[1].update(target_path="b/t1.nii.gz")
    out = str(tmp_path / "p.json")
    b = native.manifest_from_pairs(str(listed), "ulf_paired_64mt_3t", rows, out=out)
    assert b["records"]["target_path"] == ["b/t1.nii.gz", "b/t1.nii.gz"]


@needs_lists
@pytest.mark.parametrize(
    ("make", "needle"),
    [
        (lambda r: r[0].update(target_path="a/in1.nii.gz"), "the input itself"),
        (lambda r: r[0].pop("pairing_status"), "a pair names it"),
        (lambda r: r[0].update(colour=1), "colour"),
        (lambda r: r[0].update(pairing_status="maybe"), "is not one of"),
        (lambda r: r[1].update(id="k") or r[0].update(id="k"), "duplicate record id"),
    ],
)
def test_pair_refusals(listed, make, needle):
    rows = pair_rows()
    make(rows)
    with pytest.raises(ValueError, match=needle):
        native.manifest_from_pairs(str(listed), "ulf_paired_64mt_3t", rows)


@needs_lists
def test_a_list_refuses_an_extension_outside_the_profiles_set(listed):
    (listed / "a/in3.h5").write_bytes(b"x")
    rows = [{"path": "a/in3.h5", "subject_id": "s", "contrast": "c"}]
    with pytest.raises(ValueError, match=r"records\[0\].path.*no extension of"):
        native.manifest_from_files(str(listed), "ulf_paired_64mt_3t", rows)
    pairs = pair_rows()
    (listed / "b/t3.h5").write_bytes(b"x")
    pairs[0]["target_path"] = "b/t3.h5"
    with pytest.raises(ValueError, match=r"records\[0\].target_path.*no extension of"):
        native.manifest_from_pairs(str(listed), "ulf_paired_64mt_3t", pairs)


@needs_lists
def test_pairs_refuse_an_unnamed_input_contrast_and_a_wrong_target(listed):
    rows = pair_rows()
    rows[0]["contrast"] = "PDw_64mT"
    with pytest.raises(ValueError, match="not an input contrast"):
        native.manifest_from_pairs(str(listed), "ulf_paired_64mt_3t", rows)
    rows = pair_rows()
    rows[0]["target_contrast"] = "acq-highres_T2w_3T"
    with pytest.raises(ValueError, match="pairs it with"):
        native.manifest_from_pairs(str(listed), "ulf_paired_64mt_3t", rows)


def test_m4raw_excludes_the_hintless_trees(tree, tmp_path):
    for d in M4RAW_EXCLUDED:
        (tree / d / d).mkdir(parents=True)
        (tree / d / d / "2022061001_GRE01.h5").write_bytes(b"g")
    b = native.manifest_build(str(tree), "m4raw_data_slicechunked", out=str(tmp_path / "m.json"))
    assert b["n_records"] == 36
    r = native.manifest_read(str(tmp_path / "m.json"))["records"]
    assert all(h in ("train", "val", "test") for h in r["split_hint"])
    assert not any(p.startswith(M4RAW_EXCLUDED) for p in r["path"])
    g = native.manifest_read(str(tmp_path / "m.json"))["generated"]
    assert g["exclude_dirs"] == list(M4RAW_EXCLUDED) and g["builder"] == "scan"


def test_an_exclude_entry_that_names_no_directory_is_refused(tree, tmp_path):
    (tree / "motion").rmdir()
    with pytest.raises(ValueError, match=r"exclude_dirs names .motion."):
        native.manifest_build(str(tree), "m4raw_data_slicechunked", out=str(tmp_path / "m.json"))


def test_brain_fastmri_excludes_the_hintless_sim2rank_tree(tmp_path):
    root = tmp_path / "brain"
    for rel in ("multicoil_train/file_brain_AXT1_100_6000001.h5", "sim2rank_data/file_brain_AXT2_100_6000003.h5"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    b = native.manifest_build(str(root), "brain_fastmri", out=str(tmp_path / "m.json"))
    assert b["n_records"] == 1
    r = native.manifest_read(str(tmp_path / "m.json"))["records"]
    assert list(r["split_hint"]) == ["train"]
    assert not any(p.startswith("sim2rank_data") for p in r["path"])


@needs_lists
def test_row_cells_must_be_json_scalars(listed):
    with pytest.raises(TypeError, match=r"records\[0\].path"):
        native.manifest_from_files(str(listed), "flat_nifti", [{"path": b"a/in1.nii.gz"}])
    with pytest.raises(TypeError, match="expected a dict"):
        native.manifest_from_files(str(listed), "flat_nifti", ["a/in1.nii.gz"])


def cli(*args):
    import subprocess
    import sys

    p = subprocess.run(
        [sys.executable, "-m", "spectramr_io.manifest", *args], capture_output=True, text=True
    )
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_cli_prints_the_record_count_and_the_crate_digests(tree, built, tmp_path):
    b, _ = built
    out = tmp_path / "cli.json"
    made = cli("build", str(tree), "m4raw_data_slicechunked", "--out", str(out))
    again = cli("read", str(out))
    assert made["records"] == again["records"] == b["n_records"] == 36
    for k in ("manifest_digest", "tree_digest", "records_digest"):
        assert made[k] == again[k] and len(made[k]) == 64, k
    assert made["records_digest"] == records_sha(native.manifest_read(str(out))["records"])
