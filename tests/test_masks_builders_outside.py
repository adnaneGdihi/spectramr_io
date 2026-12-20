"""The ratchet on mask builders outside ``masks/`` (M1 of the masks SSOT): the scan of the Rust
source (``_masks_scan.py``) against the allowlist ``masks_builders_outside.txt``.

A builder the allowlist does not name fails, a name the scan no longer finds fails, and the number
of ``builder`` and ``file`` lines may not grow. The planted tests run the same check on a synthetic
source tree, one per rule and per way the check can fail, so the gate is known to turn red.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _masks_scan import scan

HERE = Path(__file__).parent
SRC = HERE.parent / "crates" / "spectramr_io" / "src"
ALLOWLIST = HERE / "masks_builders_outside.txt"
#: ``builder`` plus ``file`` lines today; lower it when M2 deletes lines, never raise it.
MAX_ENTRIES = 1
KINDS = {"builder", "file", "kept"}


def parse(text: str) -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {k: [] for k in KINDS}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        kind, _, rest = line.partition(" ")
        assert kind in KINDS, f"line {n}: unknown kind {kind!r}"
        assert rest.strip(), f"line {n}: {kind} names nothing"
        assert kind != "kept" or "#" in raw, f"line {n}: say why in a trailing comment"
        entries[kind].append(rest.strip())
    return entries


def violations(src: Path, allowlist: str, ceiling: int = MAX_ENTRIES) -> list[str]:
    """Everything wrong between the tree under ``src`` and ``allowlist``; empty when green."""
    entries = parse(allowlist)
    found = set(scan(src))
    fns = set(entries["builder"]) | set(entries["kept"])
    files = set(entries["file"])
    out = [
        f"new builder outside masks/: {f}"
        for f in sorted(found)
        if f not in fns and f.split("::")[0] not in files
    ]
    out += [
        f"stale {kind} entry: {e}"
        for kind in ("builder", "kept")
        for e in entries[kind]
        if e not in found
    ]
    out += [f"stale file entry: {f}" for f in sorted(files) if not (src / f).is_file()]
    listed = [*entries["builder"], *entries["kept"], *entries["file"]]
    out += [f"entry inside masks/: {e}" for e in listed if e.startswith("masks/")]
    out += [f"duplicate entry: {e}" for e in sorted({e for e in listed if listed.count(e) > 1})]
    if len(entries["builder"]) + len(entries["file"]) > ceiling:
        out.append(f"more than {ceiling} builder and file entries")
    return out


def test_the_tree_matches_the_allowlist():
    assert violations(SRC, ALLOWLIST.read_text()) == []


def test_the_tree_is_scanned():
    found = scan(SRC)
    assert "transforms/project/meta_task.rs::mask" in found and len(found) >= 9


# ---- planted violations: a synthetic tree, one defect each --------------------------------------

CLEAN = "pub fn apply(x: &mut [f32]) { x[0] = 2.0; }\n"
ALLOW = "file  gen/known.rs\nbuilder  gen/known.rs::known_mask\n"
#: The synthetic trees carry two entries, so they run under their own ceiling, not the real one.
FIXTURE_CEILING = 3
KNOWN = (
    "pub fn known_mask(h: usize) -> Vec<u8> { let mut mask = vec![0u8; h]; mask[0] = 1; mask }\n"
)


def tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_a_synthetic_tree_that_matches_is_green(tmp_path):
    src = tree(tmp_path, {"gen/known.rs": KNOWN, "other/apply.rs": CLEAN})
    assert violations(src, ALLOW, ceiling=FIXTURE_CEILING) == []


PLANTED = {
    "local buffer, indexed store": "pub fn pick(h: usize) -> Vec<u8> { let mut mask = vec![0u8; h]; mask[h / 2] = 1; mask }",
    "local buffer, fill": "pub fn pick(h: usize) { let mut keep = vec![false; h]; keep[2..4].fill(true); }",
    "local buffer, fallible alloc": "fn pick(h: usize) { let mut mask = alloc::try_vec(h, false, A, B)?; mask[0] = true; }",
    "local buffer, whole fill": "fn pick(h: usize) { let mut lines = vec![0u8; h]; lines.fill(1); }",
    "parameter buffer": "pub fn pick(mask: &mut [bool], i: usize) { mask[i] = true; }",
    "alias store": "fn pick(h: usize) { let mut mask = vec![0f32; h]; let m = &mut mask[1]; *m = 1.0; }",
    "named producer, Vec": "pub fn spoke_cover(h: usize) -> Vec<f32> { vec![1.0; h] }",
    "named producer, Range": "fn acs_band(h: usize) -> std::ops::Range<usize> { h / 2..h / 2 + 4 }",
    "named producer, Built": "pub fn loader_mask(h: usize) -> Result<Built> { todo!() }",
}


@pytest.mark.parametrize("shape", PLANTED)
def test_a_planted_builder_turns_the_gate_red(tmp_path, shape):
    src = tree(tmp_path, {"gen/known.rs": KNOWN, "degrade/new_op.rs": PLANTED[shape]})
    assert violations(src, ALLOW, ceiling=FIXTURE_CEILING) == [
        "new builder outside masks/: degrade/new_op.rs::"
        + PLANTED[shape].split("fn ")[1].split("(")[0]
    ]


def test_a_planted_builder_in_a_listed_file_is_covered(tmp_path):
    src = tree(tmp_path, {"gen/known.rs": KNOWN + PLANTED["parameter buffer"]})
    assert violations(src, ALLOW, ceiling=FIXTURE_CEILING) == []


def test_a_planted_stale_builder_entry_turns_the_gate_red(tmp_path):
    src = tree(tmp_path, {"gen/known.rs": CLEAN})
    assert violations(src, ALLOW, ceiling=FIXTURE_CEILING) == [
        "stale builder entry: gen/known.rs::known_mask"
    ]


def test_a_planted_stale_file_entry_turns_the_gate_red(tmp_path):
    src = tree(tmp_path, {"other/apply.rs": CLEAN})
    assert "stale file entry: gen/known.rs" in violations(
        src, "file  gen/known.rs\n", ceiling=FIXTURE_CEILING
    )


def test_a_planted_stale_kept_entry_turns_the_gate_red(tmp_path):
    src = tree(tmp_path, {"other/apply.rs": CLEAN})
    assert violations(src, "kept  other/apply.rs::gone  # reason\n", ceiling=FIXTURE_CEILING) == [
        "stale kept entry: other/apply.rs::gone"
    ]


def test_a_planted_entry_inside_masks_turns_the_gate_red(tmp_path):
    src = tree(tmp_path, {"masks/rank.rs": KNOWN})
    assert "entry inside masks/: masks/rank.rs" in violations(
        src, "file  masks/rank.rs\n", ceiling=FIXTURE_CEILING
    )


def test_a_planted_duplicate_entry_turns_the_gate_red(tmp_path):
    src = tree(tmp_path, {"gen/known.rs": KNOWN})
    assert "duplicate entry: gen/known.rs" in violations(
        src, ALLOW + "file  gen/known.rs\n", ceiling=FIXTURE_CEILING
    )


def test_a_planted_growth_past_the_ceiling_turns_the_gate_red(tmp_path):
    names = [f"gen/f{i}.rs" for i in range(FIXTURE_CEILING + 1)]
    src = tree(tmp_path, dict.fromkeys(names, CLEAN))
    assert any(
        "more than" in v
        for v in violations(src, "".join(f"file  {n}\n" for n in names), ceiling=FIXTURE_CEILING)
    )


@pytest.mark.parametrize(
    "files",
    [
        {"masks/new.rs": PLANTED["parameter buffer"]},
        {"degrade/op_tests.rs": PLANTED["parameter buffer"]},
        {"degrade/tests_op.rs": PLANTED["parameter buffer"]},
        {
            "degrade/op.rs": "#[cfg(test)]\nmod tests { fn pick(mask: &mut [bool]) { mask[0] = true; } }\n"
        },
        {
            "degrade/op.rs": '// fn pick(mask: &mut [bool]) { mask[0] = true; }\nfn f() { let s = "fn mask_x() -> Vec<u8>"; }\n'
        },
        {"degrade/op.rs": "fn apply(x: &mut [f32], keep: usize) { x[keep] = 1.0; }\n"},
    ],
    ids=[
        "masks-dir",
        "tests-file",
        "tests-prefixed-file",
        "cfg-test-module",
        "comment-and-string",
        "unrelated-store",
    ],
)
def test_what_is_not_a_builder_stays_green(tmp_path, files):
    assert violations(tree(tmp_path, files), "", ceiling=FIXTURE_CEILING) == []


def test_a_kept_entry_without_a_reason_is_rejected():
    with pytest.raises(AssertionError, match="say why"):
        parse("kept  a/b.rs::c\n")


def test_an_unknown_kind_is_rejected():
    with pytest.raises(AssertionError, match="unknown kind"):
        parse("allow  a/b.rs::c\n")
