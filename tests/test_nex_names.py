"""The Rust M4Raw file-name parser and split walker against the Python they replace.

``OLD_*`` are the functions as ``spectramr_io.nex`` held them before the move (the owner's
``parse_m4raw_file_id`` and ``nex_averaging.group_split``); every comparison is exact. Repetitions
are ordered by parsed number: staging reorders files by size, so the trees below run size, creation
order and listing order against the repetition, and each planted ordering must differ from the
answer or the test could not fail.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import _native, nex  # noqa: E402

ROOT = Path(os.environ.get("M4RAW_ROOT", "/project/johnsson/agdihi/gan_mri/databases/m4raw"))
needs_data = pytest.mark.skipif(not (ROOT / "data").is_dir(), reason="needs the M4Raw tree")
DIGITS = 2


def OLD_parse(file_id: str) -> tuple[str, str, str]:
    group = file_id if len(file_id) < DIGITS + 1 else file_id[:-DIGITS]
    repetition = file_id[-DIGITS:] if group != file_id else ""
    if not repetition.isdigit():
        return file_id, "", ""
    subject, _, contrast = group.rpartition("_")
    if not subject:
        return group, "", repetition
    return subject, contrast, repetition


def OLD_group_split(src_dir, key=sorted):
    src_dir = Path(src_dir)
    files = key(src_dir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No .h5 files directly in {src_dir}")
    groups = defaultdict(list)
    for path in files:
        subject, contrast, repetition = OLD_parse(path.stem)
        if not contrast:
            raise ValueError(f"{path.name} is not <subject>_<contrast><NN>.h5")
        if repetition == "00":
            raise ValueError(f"{path.name} is already an average; pass the acquired split")
        groups[(subject, contrast)].append(path)
    return dict(groups)


def outcome(fn, *a):
    try:
        got = fn(*a)
    except Exception as e:  # noqa: BLE001 - the type and message are what is compared
        return ("raises", type(e), str(e))
    return ("ok", [(k, [p.name for p in v]) for k, v in got.items()])


def touch(d: Path, name: str, size: int = 1) -> None:
    (d / name).write_bytes(b"x" * size)


def tree(d: Path, names: list[tuple[str, int]]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for name, size in names:
        touch(d, name, size)
    return d


NAMES = [
    "2022061001_T101", "2022061001_FLAIR02", "a_b_T203", "a_01", "_T101", "T101", "odd", "ab", "a",
    "", "2022061001_T1x1", "2022061001_T1_1", "é_T101", "é_T1éé", "x_T1²³", "x_T1٣٤", "x_T1 1",
    "2022061001_T100", "2022061001_T1", "__01", "a__T101", "x_t101", "2022061001_T10001",
]  # fmt: skip


@pytest.mark.parametrize("name", NAMES)
def test_parser_matches_the_old_python(name):
    got = nex.parse_m4raw_file_id(name)
    want = OLD_parse(name)
    if name in ("x_T1²³", "x_T1٣٤"):
        # Pinned: Python's str.isdigit accepts other Unicode digits, the Rust parser only ASCII.
        assert got == (name, "", "") and want != got
        return
    assert got == want and isinstance(got, tuple)


def test_parser_planted_variants_are_caught():
    def wrong_width(f):
        return OLD_parse(f[:-1])

    assert any(nex.parse_m4raw_file_id(n) != wrong_width(n) for n in NAMES)
    assert nex.parse_m4raw_file_id("a_T101") != ("a_T1", "", "01")


def test_walker_matches_on_a_synthetic_tree(tmp_path):
    d = tree(
        tmp_path / "t",
        [
            ("2022010102_T103.h5", 5), ("2022010102_T101.h5", 900), ("2022010101_FLAIR02.h5", 40),
            ("2022010101_T102.h5", 7), ("2022010101_FLAIR01.h5", 800), ("2022010101_T101.h5", 3),
            ("2022010102_T102.h5", 70), ("2022010101_T2_01.h5", 1), ("notes.txt", 9), ("a_T101.h5.bak", 2),
            ("2022010101_T101.h5.tmp", 2), ("x_T101.H5", 2), (".hidden_T101.h5", 2), ("é_T101.h5", 2),
        ],
    )  # fmt: skip
    (d / "dir_T101.h5").mkdir()
    assert outcome(nex.group_split, d) == outcome(OLD_group_split, d)
    # the same tree minus the names the owner refuses
    (d / "dir_T101.h5").rmdir()
    for n in ("2022010101_T2_01.h5",):
        (d / n).unlink()
    got, want = nex.group_split(d), OLD_group_split(d)
    assert list(got) == list(want) and got == want
    assert all(isinstance(k, tuple) and all(isinstance(p, Path) for p in v) for k, v in got.items())


@pytest.mark.parametrize(
    "bad",
    [
        "odd.h5",
        "2022010101_T100.h5",
        "a_01.h5",
        "_.h5",
        ".h5",
        "x_T1xx.h5",
        "é_T1éé.h5",
        "a.b.h5",
        "2022010101_T1.h5",
    ],
)
def test_malformed_names_raise_the_old_errors(tmp_path, bad):
    d = tree(tmp_path / "t", [("2022010101_T101.h5", 1), ("2022010101_T102.h5", 1), (bad, 1)])
    want = outcome(OLD_group_split, d)
    assert want[0] == "raises"
    assert outcome(nex.group_split, d) == want


def test_directory_without_h5_matches(tmp_path):
    d = tree(tmp_path / "e", [("x.txt", 1)])
    for target in (d, tmp_path / "missing", d / "x.txt"):
        assert outcome(nex.group_split, target) == outcome(OLD_group_split, target)
        assert outcome(nex.group_split, target)[1] is FileNotFoundError
    assert outcome(nex.group_split, str(d) + "/") == outcome(OLD_group_split, str(d) + "/")


def test_repetitions_are_ordered_by_number_not_size_or_listing(tmp_path):
    # Size runs against the repetition: 01 largest, 03 smallest; 03 is created first.
    sizes = [
        ("s_T103.h5", 10),
        ("s_T102.h5", 500),
        ("s_FLAIR02.h5", 90),
        ("s_T101.h5", 9000),
        ("s_FLAIR01.h5", 5),
    ]
    d = tree(tmp_path / "t", sizes)
    got = {k: [p.name for p in v] for k, v in nex.group_split(d).items()}
    assert got == {
        ("s", "T1"): ["s_T101.h5", "s_T102.h5", "s_T103.h5"],
        ("s", "FLAIR"): ["s_FLAIR01.h5", "s_FLAIR02.h5"],
    }
    assert list(got) == [("s", "FLAIR"), ("s", "T1")]

    def by_size(paths):
        return sorted(paths, key=lambda p: (p.stat().st_size, p.name))

    planted = {k: [p.name for p in v] for k, v in OLD_group_split(d, key=by_size).items()}
    assert planted != got, "a size order must not pass as the repetition order"
    assert {k: [p.name for p in v] for k, v in OLD_group_split(d).items()} == got
    # created in the reverse order, the answer is the same
    d2 = tree(tmp_path / "t2", [(n, 1) for n in reversed(sorted(os.listdir(d)))])
    assert {k: [p.name for p in v] for k, v in nex.group_split(d2).items()} == got


def test_the_native_walker_returns_names_only(tmp_path):
    d = tree(tmp_path / "t", [("s_T102.h5", 1), ("s_T101.h5", 1)])
    assert _native.m4raw_group_split(str(d)) == [("s", "T1", ["s_T101.h5", "s_T102.h5"])]
    assert _native.m4raw_parse_file_id("s_T101") == ("s", "T1", "01")


def test_average_split_uses_the_walker(tmp_path, monkeypatch):
    d = tree(tmp_path / "t", [("s_T101.h5", 1), ("s_T102.h5", 1)])
    seen = []
    monkeypatch.setattr(nex, "group_split", lambda p: seen.append(p) or {})
    nex.average_split(d, tmp_path / "o", device="cpu")
    assert seen == [d]


@needs_data
@pytest.mark.parametrize("sub", ["multicoil_train", "multicoil_val", "multicoil_test"])
def test_real_tree_matches(sub):
    src = ROOT / "data" / sub / sub
    if not src.is_dir():
        pytest.skip(f"{src} is not in the tree")
    want = outcome(OLD_group_split, src)
    got = outcome(nex.group_split, src)
    print(f"REAL {sub} groups={len(got[1]) if got[0] == 'ok' else got[0]}")
    assert got == want
    for p in src.glob("*.h5"):
        assert nex.parse_m4raw_file_id(p.stem) == OLD_parse(p.stem)
