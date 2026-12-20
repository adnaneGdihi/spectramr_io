"""Freeze the Python split owners' outputs (``split_guard`` / ``split_utils`` / ``file_identity``).

Run with the gan_mri tree that holds the owners on ``PYTHONPATH``::

    SPECTRAMR_SRC=<gan_mri>/src python tests/goldens/gen_split_identity_golden.py

Writes ``split_identity_golden.json``: the record specs, and per spec ``record_split_key``,
``record_split_identity``, the digest of the record alone and ``require_file_ids``; the digest of
whole lists; and ``assert_disjoint_subjects`` over split mappings (stamps, or the refusal).
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
# The owners are loaded from their files with the package ``__init__``s skipped: importing
# ``spectramr.data`` needs the wheel this golden is a precondition of.
import enum
import types

from _split_golden import build, d, s

SRC = Path(os.environ["SPECTRAMR_SRC"]) / "spectramr"
for name, rel in {
    "spectramr": "",
    "spectramr.data": "data",
    "spectramr.data.splits": "data/splits",
}.items():
    mod = types.ModuleType(name)
    mod.__path__ = [str(SRC / rel)]
    sys.modules[name] = mod
for name in ("spectramr.config", "spectramr.config.schemas"):
    sys.modules[name] = types.ModuleType(name)
enums = types.ModuleType("spectramr.config.schemas.enums")
enums.SplitRole = enum.Enum("SplitRole", {"TRAIN": "train", "EVALUATION": "evaluation"})
sys.modules[enums.__name__] = enums

from spectramr.data.file_identity import MissingFileIdError, require_file_ids
from spectramr.data.splits.split_guard import (
    SplitIdentityError,
    SplitLeakError,
    assert_disjoint_subjects,
    records_digest,
)
from spectramr.data.splits.split_utils import record_split_identity, record_split_key

DB = Path("/project/johnsson/agdihi/gan_mri/databases")


def real(sub: str, n: int, seed: int) -> list[str]:
    names = sorted(p for p in os.listdir(DB / sub) if p.endswith(".h5"))
    return random.Random(seed).sample(names, min(n, len(names)))


FASTMRI = real("brain/fastmri/multicoil_train", 40, 1)
M4RAW = real("m4raw/data/multicoil_test/multicoil_test", 30, 2) + real(
    "m4raw/data/gre_data/gre_data", 30, 3
)


def fastmri(name: str) -> dict:
    stem = name[:-3]
    return d(
        file_id=stem, relative_path=f"multicoil_train/{name}", primary_path=f"/data/fastmri/{name}"
    )


def m4raw_raw(name: str) -> dict:
    return d(file_id=name[:-3], relative_path=f"data/{name}")


def m4raw_stamped(name: str) -> dict:
    return d(subject_id=name[:10], file_id=name[:-3], relative_path=f"data/{name}")


def ident_cases() -> dict[str, dict]:
    c: dict[str, dict] = {}
    # The 19 cases of test_split_identity_characterization.py.
    f = lambda **k: d(**{"file_id": "f0", **k})  # noqa: E731
    c.update(
        {
            "fastmri_subject_field": f(
                subject_id="Pat-7", relative_path="mc/file_brain_AXT1_202_6000620.h5"
            ),
            "fastmri_file_only": f(
                file_id="file_brain_AXT1_202_6000620",
                relative_path="mc/file_brain_AXT1_202_6000620.h5",
            ),
            "m4raw_unstamped": f(file_id="2022061003_T102", relative_path="x/2022061003_T102.h5"),
            "m4raw_stamped": f(subject_id="2022061003", file_id="2022061003_T102"),
            "m4raw_subject_equals_stem": f(subject_id="2022061003_T102", file_id="2022061003_T102"),
            "m4raw_subject_contradicts_name": f(subject_id="9999999999", file_id="2022061003_T102"),
            "m4raw_with_bids_label": f(
                file_id="2022061003_T102", path="/d/sub-03/2022061003_T102.h5"
            ),
            "bids_directory": f(relative_path="sub-01/anat/sub-01_T1w.nii.gz"),
            "bids_uppercase_label_is_no_label": f(relative_path="Sub-01_T1w.nii.gz"),
            "bids_preceded_by_alnum": f(relative_path="resub-01_T1w.nii.gz"),
            "bids_empty_label": f(relative_path="sub-_T1w.nii.gz"),
            "bids_second_token_wins": f(relative_path="xsub-01_sub-02.nii"),
            "bids_non_ascii_after_dash": f(relative_path="sub-\u00e91_T1w.nii"),
            "bids_label_in_later_file_key_only": f(file_id="abc", relative_path="d/sub-09/x.nii"),
            "whitespace_and_case_subject": f(subject_id="  Sub-01 "),
            "empty_subject_falls_to_file": f(subject_id="", relative_path="a/b.h5"),
            "patient_id_when_subject_id_empty": f(subject_id="", patient_id="p1"),
            "subject_beats_bids_label": f(subject_id="S9", relative_path="sub-01_T1w.nii"),
            "no_identity_at_all": d(),
        }
    )
    # Real names: a fastMRI and an M4Raw sample, raw and stamped.
    for i, n in enumerate(FASTMRI[:12]):
        c[f"real_fastmri_{i}"] = fastmri(n)
    for i, n in enumerate(M4RAW[:12]):
        c[f"real_m4raw_raw_{i}"] = m4raw_raw(n)
        c[f"real_m4raw_stamped_{i}"] = m4raw_stamped(n)
    # Case, whitespace and unicode (str.strip / str.casefold are not Rust's trim / to_lowercase).
    for name, v in {
        "upper": "SUB-01",
        "mixed": "Pat-7",
        "tabs": "\t Sub-01\n",
        "nbsp": "\u00a0x\u00a0",
        "fs_separator": "\x1cX\x1c",
        "line_sep": "\u2028a\u2029",
        "ideographic": "\u3000z\u3000",
        "sharp_s": "Stra\u00dfe",
        "dotted_i": "\u0130stanbul",
        "final_sigma": "\u03a3\u0391\u03a3",
        "titlecase": "\u01c5",
        "greek_ypogegrammeni": "\u1fb3",
        "ligature": "\ufb03",
        "turkish_dotless": "\u0131",
        "cherokee": "\u13a0",
        "non_bmp": "\U0001f600x",
        "deseret": "\U00010400",
        "only_spaces": "   ",
        "zero_width": "\u200bx",
        "quote_backslash": 'a"b\\c',
        "newline": "a\nb",
        "ctrl": "a\x01\x7fb",
        "fullwidth_digit_label": "sub-\uff11\uff12",
    }.items():
        c[f"subject_{name}"] = d(subject_id=v, file_id="f")
        c[f"file_{name}"] = d(relative_path=f"d/{v}.h5")
    c["int_subject"] = d(subject_id=7, file_id="f")
    c["zero_subject_falls_through"] = d(subject_id=0, file_id="f")
    c["false_subject_falls_through"] = d(subject_id=False, patient_id="p", file_id="f")
    c["float_subject"] = d(subject_id=1.5, file_id="f")
    c["list_subject"] = d(subject_id=["a"], file_id="f")
    c["int_file_id"] = d(file_id=0)
    c["int_file_id_nonzero"] = d(file_id=12)
    c["none_file_id"] = d(file_id=None, path="a/b.h5")
    c["empty_file_id"] = d(file_id="", path="a/b.h5")
    c["missing_file_id_with_hints"] = d(path="a/b.h5", subject_id="s", synthetic_seed=3)
    c["missing_file_id_long_record"] = d(note="x" * 300)
    # file-name rule of the digest: relative_path is kept whole, the others are Path(...).name.
    for name, v in {
        "trailing_slash": "a/b/",
        "dot_segment": "a/./b",
        "dot_only": ".",
        "dotdot": "a/..",
        "root": "/",
        "empty": "",
        "double_slash": "//x//y",
        "backslash": "a\\b",
        "dot_leading": "./a",
        "dotfile": "d/.hidden",
        "no_dir": "plain",
    }.items():
        c[f"relative_{name}"] = d(relative_path=v, file_id="f")
        c[f"primary_{name}"] = d(primary_path=v, file_id="f")
        c[f"path_{name}"] = d(path=v)
    c["file_id_with_dir"] = d(file_id="x/y/z")
    c["file_key_order_primary_before_path"] = d(primary_path="p/a", path="q/b", file_id="f")
    c["file_key_file_only"] = d(file="only/this.h5")
    c["file_key_input_only"] = d(input="in/put.h5")
    # Synthetic records: ``synthetic_seed`` is read with ``is not None``.
    for name, v in {
        "zero": 0,
        "five": 5,
        "empty": "",
        "text": "x y",
        "float": 0.5,
        "false": False,
    }.items():
        c[f"synthetic_{name}"] = d(synthetic_seed=v, file_id=f"syn{name}")
    c["synthetic_no_other_field"] = d(synthetic_seed=4)
    c["synthetic_none_seed"] = d(synthetic_seed=None, file_id="x")
    # Other record kinds.
    c["bare_str_label"] = s("sub-07/x.nii")
    c["bare_str_file"] = s("some/dir/volume.h5")
    c["bare_str_m4raw"] = s("2022061001_T101.h5")
    c["bare_str_empty"] = s("")
    c["bare_str_trailing_slash"] = s("a/b/")
    c["path_object"] = {"k": "path", "v": "d/sub-02/a.nii"}
    c["path_object_file"] = {"k": "path", "v": "d/volume.h5"}
    c["mapping_proxy"] = {"k": "map", "f": {"subject_id": "m1", "file_id": "mp"}}
    c["obj_attributes"] = {"k": "obj", "f": {"subject_id": "o1", "file_id": "of"}}
    c["obj_file_only"] = {"k": "obj", "f": {"file_id": "of2", "relative_path": "q/r.h5"}}
    c["obj_empty"] = {"k": "obj", "f": {}}
    return c


def run(fn):
    try:
        return fn()
    except (MissingFileIdError, SplitIdentityError, SplitLeakError) as exc:
        return {"raises": type(exc).__name__, "message": str(exc)}


def one(spec: dict) -> dict:
    rec = build(spec)
    key = record_split_key(rec)
    noid = key.startswith("record-")
    ident = record_split_identity(rec)
    return {
        "key": None if noid else key,
        "identity": None if ident is None else list(ident),
        "digest": None if noid else records_digest([rec]),
        "file_ids": run(lambda: require_file_ids([build(spec)], dataset="d'ata", where="the w")),
    }


def digest_cases(cases: dict[str, dict]) -> dict[str, dict]:
    fm = [fastmri(n) for n in FASTMRI]
    mr = [m4raw_stamped(n) for n in M4RAW]
    lists = {
        "empty": [],
        "fastmri_40": fm,
        "fastmri_40_reversed": fm[::-1],
        "m4raw_stamped_60": mr,
        "m4raw_raw_60": [m4raw_raw(n) for n in M4RAW],
        "mixed": fm[:10] + mr[:10] + [s("sub-01/a.nii"), s("plain.h5")],
        "duplicates": [fm[0], fm[0], fm[1]],
        "synthetic": [d(synthetic_seed=i, file_id=f"s{i}") for i in range(5)],
        "unicode_names": [
            d(subject_id="\u00e9\U0001f600", file_id="x"),
            d(subject_id='q"\\', file_id="y\n"),
        ],
        "same_key_two_names": [d(subject_id="a", file_id="f2"), d(subject_id="a", file_id="f1")],
        "path_objects": [{"k": "path", "v": "x/sub-1/a.nii"}, {"k": "path", "v": "y/b.h5"}],
        "case_cases": [
            d(subject_id="B", file_id="f"),
            d(subject_id="a", file_id="f"),
            d(subject_id="\u00c0", file_id="f"),
        ],
    }
    return {
        name: {"records": recs, "sha256": records_digest([build(r) for r in recs])}
        for name, recs in lists.items()
    }


def guard(splits: dict[str, list[dict]], dataset: str = "ds") -> object:
    return run(
        lambda: assert_disjoint_subjects(
            {k: [build(r) for r in v] for k, v in splits.items()}, dataset=dataset
        )
    )


def guard_cases() -> dict[str, dict]:
    fm = [fastmri(n) for n in FASTMRI]
    mr = [m4raw_stamped(n) for n in M4RAW]
    sub = lambda n, **k: d(subject_id=n, file_id=f"{n}_{k.pop('v', 0)}", **k)  # noqa: E731
    sets = {
        "disjoint_fastmri": {"train": fm[:30], "val": fm[30:]},
        "disjoint_three_splits": {"train": fm[:20], "val": fm[20:30], "test": fm[30:]},
        "shared_subject": {"train": [sub("a")], "val": [sub("a", v=1)]},
        "shared_file_distinct_subjects": {
            "train": [d(subject_id="a", relative_path="p/x.h5", file_id="f1")],
            "val": [d(subject_id="b", relative_path="p/x.h5", file_id="f2")],
        },
        "shared_file_two_sources": {
            "train": [d(relative_path="sub-01/x.h5", file_id="f1")],
            "val": [d(subject_id="zzz", relative_path="sub-01/x.h5", file_id="f2")],
        },
        "shared_bids_label": {
            "train": [d(relative_path="sub-01/a.nii", file_id="f1")],
            "val": [d(relative_path="sub-01/b.nii", file_id="f2")],
        },
        "subject_case_differs": {"train": [sub("Sub-01")], "val": [sub("sub-01", v=1)]},
        "subject_whitespace_differs": {"train": [sub("S1")], "val": [sub(" s1 ", v=1)]},
        "subject_casefold_sharp_s": {"train": [sub("Stra\u00dfe")], "val": [sub("STRASSE", v=1)]},
        "m4raw_stamped_disjoint": {"train": mr[:30], "val": mr[30:]},
        "m4raw_stamped_leak": {
            "train": [m4raw_stamped("2022061003_T102.h5")],
            "val": [m4raw_stamped("2022061003_FLAIR02.h5")],
        },
        "m4raw_unstamped_one_patient": {
            "train": [m4raw_raw("2022061003_T102.h5")],
            "val": [m4raw_raw("2022061003_FLAIR02.h5")],
        },
        "m4raw_unstamped_disjoint": {
            "train": [m4raw_raw("2022061003_T102.h5")],
            "val": [m4raw_raw("2022061004_T102.h5")],
        },
        "m4raw_stamped_contradicts_name": {
            "train": [d(subject_id="9999999999", file_id="2022061003_T102")],
            "val": [sub("q")],
        },
        "synthetic_disjoint": {
            "train": [d(synthetic_seed=1, file_id="a")],
            "val": [d(synthetic_seed=2, file_id="b")],
        },
        "synthetic_shared_seed": {
            "train": [d(synthetic_seed=1, file_id="a")],
            "val": [d(synthetic_seed=1, file_id="b")],
        },
        "synthetic_zero_seed_leak": {
            "train": [d(synthetic_seed=0, file_id="a")],
            "val": [d(synthetic_seed=0, file_id="b")],
        },
        "synthetic_key_not_normalised": {
            "train": [d(synthetic_seed="A", file_id="a")],
            "val": [d(synthetic_seed="a", file_id="b")],
        },
        "synthetic_vs_subject_named_alike": {
            "train": [d(synthetic_seed=1, file_id="a")],
            "val": [sub("synthetic-1")],
        },
        "first_seen_source_wins": {
            "train": [d(subject_id="x", file_id="a"), d(relative_path="sub-x/q.h5", file_id="b")],
            "val": [sub("y")],
        },
        "first_seen_source_wins_reversed": {
            "train": [d(relative_path="x", file_id="a"), d(subject_id="x", file_id="b")],
            "val": [sub("y")],
        },
        "weakest_is_file": {"train": [sub("a"), d(file_id="only_file")], "val": [sub("z")]},
        "weakest_is_label": {
            "train": [sub("a"), d(file_id="f", relative_path="sub-3/x")],
            "val": [sub("z")],
        },
        "weakest_is_synthetic_only": {"train": [d(synthetic_seed=9, file_id="s")], "val": []},
        "empty_val": {"train": [sub("a")], "val": []},
        "both_empty": {"train": [], "val": []},
        "single_split": {"val": fm[:5]},
        "no_splits": {},
        "no_identity": {"train": [d()], "val": [sub("a")]},
        "no_identity_second_record": {"train": [sub("a"), d()], "val": []},
        "missing_file_id": {"train": [d(subject_id="a")], "val": [sub("b")]},
        "missing_file_id_zero_is_present": {
            "train": [d(subject_id="a", file_id=0)],
            "val": [sub("b")],
        },
        "identity_error_before_file_id_error": {"train": [d(subject_id="a")], "val": [d()]},
        "overlap_over_twenty": {
            "train": [sub(f"s{i:02d}") for i in range(25)],
            "val": [sub(f"s{i:02d}", v=1) for i in range(25)],
        },
        "overlap_unicode_listed": {
            "train": [sub("\u00e9\U0001f600'\"")],
            "val": [sub("\u00e9\U0001f600'\"", v=1)],
        },
        "overlap_quote_styles": {
            "train": [sub("it's"), sub('say "x"'), sub("both ' and \"")],
            "val": [sub("it's", v=1), sub('say "x"', v=1), sub("both ' and \"", v=1)],
        },
        "overlap_control_chars": {"train": [sub("a\nb")], "val": [sub("a\nb", v=1)]},
        "third_split_leaks": {"train": [sub("a")], "val": [sub("b")], "test": [sub("a", v=1)]},
        "val_test_leak_first_pair_clean": {
            "train": [sub("t")],
            "val": [sub("v")],
            "test": [sub("v", v=1)],
        },
        "pair_order_follows_insertion": {"val": [sub("a")], "train": [sub("a", v=1)]},
        "bare_strings": {"train": [s("sub-01/a.nii")], "val": [s("sub-02/a.nii")]},
        "bare_string_leak": {"train": [s("sub-01/a.nii")], "val": [s("sub-01/b.nii")]},
        "bare_strings_have_no_file_id": {"train": [s("plain.h5")], "val": [s("other.h5")]},
        "attribute_objects": {
            "train": [{"k": "obj", "f": {"subject_id": "o1", "file_id": "f1"}}],
            "val": [{"k": "obj", "f": {"subject_id": "o2", "file_id": "f2"}}],
        },
        "attribute_object_leak": {
            "train": [{"k": "obj", "f": {"subject_id": "o1", "file_id": "f1"}}],
            "val": [{"k": "obj", "f": {"subject_id": "o1", "file_id": "f2"}}],
        },
        "whitespace_only_subject": {
            "train": [d(subject_id="  ", file_id="a")],
            "val": [d(subject_id="\t", file_id="b")],
        },
    }
    return {name: {"splits": sp, "result": guard(sp)} for name, sp in sets.items()}


def main() -> None:
    cases = ident_cases()
    out = {
        "python": sys.version.split()[0],
        "unidata": __import__("unicodedata").unidata_version,
        "records": {name: {"spec": spec, **one(spec)} for name, spec in cases.items()},
        "digests": digest_cases(cases),
        "guards": guard_cases(),
        "normalise": {
            v: v.strip().casefold()
            for v in [
                "  Sub-01 ",
                "\x1cX\x1d",
                "\u00a0\u2003z\u3000",
                "Stra\u00dfe",
                "\u0130",
                "\u03a3\u0391\u03a3",
                "\u1fb3",
                "\ufb03",
                "\U0001f600A",
                "",
                "   ",
                "a\u0307",
                "\u01c5\u01c8",
                "\u13a0\uab70",
            ]
        },
    }
    # unsorted: a record's repr and the split pair order depend on insertion order
    (HERE / "split_identity_golden.json").write_text(
        json.dumps(out, separators=(",", ":"), ensure_ascii=True) + "\n"
    )
    print({k: len(v) for k, v in out.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
