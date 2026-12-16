"""`split_records` strategies against the paired-partition owner, with planted violations."""

import types

import pytest
from _strategy_oracle import columns, loo, native, raises, run, table

paired = pytest.importorskip(
    "spectramr.data.index.paired_partition", reason="needs the owner tree"
)

SUBJECTS = ["a", "a", "b", "c", "c", "c", "d", "e", "e"]
RECS = table(SUBJECTS)


def owner(fn, **split):
    """(train, val, test) indices from the owner's `_split_*`, or ('raises', message)."""
    recs = [dict(r) for r in RECS]
    pos = {r["primary_path"]: i for i, r in enumerate(recs)}
    data = types.SimpleNamespace(split=types.SimpleNamespace(**split))
    test_ids = set(split.get("test_subjects") or [])
    try:
        parts = fn(recs, data, test_ids)
    except ValueError as e:
        return ("raises", str(e))
    return tuple([pos[r["primary_path"]] for r in side] for side in parts)


def by_fold(fold):
    return {"kind": "leave_one_out", "axis": "subject", "role": "val", "fold": fold}


def rust(strategy):
    out = run(RECS, strategy)
    return out if out[0] == "raises" else out[:3]


@pytest.mark.parametrize("holdout", ["a", "c", "e"])
@pytest.mark.parametrize("test", [[], ["b"], ["b", "d"]])
def test_loso_subject_is_leave_one_out_on_subjects(holdout, test):
    want = owner(
        paired._split_loso_subject, holdout_subject=holdout, loso_fold=None, test_subjects=test
    )
    got = rust(loo("subject", [holdout], test_values=test))
    assert got == want


@pytest.mark.parametrize("fold", [0, 2, 4])
def test_loso_fold_picks_the_sorted_subject(fold):
    want = owner(paired._split_loso_subject, holdout_subject=None, loso_fold=fold, test_subjects=[])
    got = rust(by_fold(fold))
    assert got == want


@pytest.mark.parametrize(
    ("val", "test"), [(["a"], ["b"]), (["a", "d"], []), ([], ["c", "e"]), (["e"], ["a", "b"])]
)
def test_subject_lists_are_a_pre_split(val, test):
    want = owner(paired._split_subjects, val_subjects=val, test_subjects=test)
    got = rust({"kind": "pre_split", "by": "subjects", "val": val, "test": test})
    assert got == want


def test_the_owner_refusals_are_refusals_here_too():
    for holdout, test in [("zz", []), ("a", ["a"]), ("a", ["zz"])]:
        assert owner(
            paired._split_loso_subject, holdout_subject=holdout, loso_fold=None, test_subjects=test
        )[0] == "raises"
        assert rust(loo("subject", [holdout], test_values=test))[0] == "raises"
    assert owner(paired._split_subjects, val_subjects=["zz"], test_subjects=[])[0] == "raises"
    assert rust({"kind": "pre_split", "by": "subjects", "val": ["zz"], "test": []})[0] == "raises"
    assert rust(by_fold(99))[0] == "raises"


# --- role "test": held out is the test side, the rest is split by the seeded unit shuffle ---


def test_a_held_out_subject_is_the_test_side_and_the_rest_is_partitioned():
    got = run(RECS, loo("subject", ["c"], role="test", val_fraction=0.34), seed=5)
    train, val, test, _ = got
    assert test == [3, 4, 5]
    rest = [i for i in range(len(RECS)) if i not in test]
    groups = [SUBJECTS[i] for i in rest]
    want = native.partition_records(len(rest), groups, 0.34, 0.0, 5)
    assert val == [rest[j] for j in want[1].tolist()]
    assert train == [rest[j] for j in want[0].tolist()]
    assert not {SUBJECTS[i] for i in train} & {SUBJECTS[i] for i in val}


def test_the_site_axis_with_role_test_keeps_the_site_whole():
    sites = ["x", "y", "x", "z", "y", "x", "z", "y", "x"]
    recs = table(SUBJECTS, sites=sites)
    train, val, test, _ = run(recs, loo("site", ["z"], role="test", val_fraction=0.3), seed=1)
    assert test == [3, 6]
    assert sorted(train + val) == [0, 1, 2, 4, 5, 7, 8]
    assert not {SUBJECTS[i] for i in train} & {SUBJECTS[i] for i in val}


def test_the_seed_changes_the_carve_of_the_rest():
    a = run(RECS, loo("subject", ["c"], role="test", val_fraction=0.34), seed=1)
    seeds = {tuple(run(RECS, loo("subject", ["c"], role="test", val_fraction=0.34), seed=s)[1])
             for s in range(20)}
    assert len(seeds) > 1 and a[2] == [3, 4, 5]


# --- contrast axis ---

C_IN = ["t1", "t1", "t2", "t2", "flair", "t1", "t2", "flair", "t1"]
C_TG = ["t2", "flair", "t1", "flair", "t1", "t2", "t1", "t2", "flair"]


def test_a_pair_is_held_out_when_input_or_target_is_the_contrast():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    out = run(recs, loo("contrast", ["flair"], role="test", val_fraction=0.0))
    assert out[2] == [i for i in range(9) if "flair" in (C_IN[i], C_TG[i])]
    assert not set(out[0]) & set(out[2])


def test_contrast_val_role_puts_the_held_out_pairs_in_val():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    out = run(recs, loo("contrast", ["t2"]))
    assert out[1] == [i for i in range(9) if "t2" in (C_IN[i], C_TG[i])]


def test_unpaired_records_are_held_out_by_input_only_when_declared():
    recs = table(SUBJECTS, inputs=C_IN, targets=[None, *C_TG[1:]])
    raises(run(recs, loo("contrast", ["flair"], role="test", val_fraction=0.0)), "target contrast")
    ok = run(
        recs, loo("contrast", ["flair"], role="test", val_fraction=0.0, allow_unpaired=True)
    )
    assert 0 not in ok[2] and ok[2] == [i for i in range(9) if "flair" in (C_IN[i], (C_TG[i] if i else ""))]


# --- pre-split by id, index and hint ---


def test_pre_split_by_id_index_and_hint_agree():
    by_id = run(RECS, {"kind": "pre_split", "by": "ids", "val": ["r2.h5"], "test": ["r6.h5"]})
    by_ix = run(RECS, {"kind": "pre_split", "by": "indices", "val": [2], "test": [6]})
    hints = ["train"] * 9
    hints[2], hints[6] = "val", "test"
    by_hint = run(table(SUBJECTS, hints=hints), {"kind": "pre_split", "by": "hints"})
    assert by_id[:3] == by_ix[:3] == by_hint[:3]
    assert by_id[1] == [2] and by_id[2] == [6] and by_id[0] == [0, 1, 3, 4, 5, 7, 8]


def test_pre_split_computes_nothing_so_the_seed_is_irrelevant():
    st = {"kind": "pre_split", "by": "indices", "val": [2], "test": [6]}
    assert run(RECS, st, seed=1) == run(RECS, st, seed=2**64 - 1)


# --- planted violations: each turns a refusal red ---


def test_planted_a_leaking_pre_split_is_refused():
    raises(run(RECS, {"kind": "pre_split", "by": "indices", "val": [1], "test": []}), "leak", '"a"')
    raises(run(RECS, {"kind": "pre_split", "by": "indices", "val": [3], "test": [5]}), "leak")


def test_planted_a_manifest_overlapping_val_and_test_is_refused():
    raises(run(RECS, {"kind": "pre_split", "by": "indices", "val": [2], "test": [2]}), "more than once")
    raises(run(RECS, {"kind": "pre_split", "by": "ids", "val": ["r2.h5"], "test": ["r2.h5"]}))
    raises(run(RECS, {"kind": "pre_split", "by": "subjects", "val": ["a"], "test": ["a"]}), "both")


def test_planted_an_unlisted_id_or_index_is_refused():
    raises(run(RECS, {"kind": "pre_split", "by": "ids", "val": ["nope.h5"], "test": []}), "nope.h5")
    raises(run(RECS, {"kind": "pre_split", "by": "indices", "val": [99], "test": []}), "99")
    bad = table(SUBJECTS, hints=["train", "dev"] + ["train"] * 7)
    raises(run(bad, {"kind": "pre_split", "by": "hints"}), "split_hint")


def test_planted_a_missing_held_out_value_is_refused():
    sites = ["x", "y"] * 4 + ["x"]
    recs = table(SUBJECTS, sites=sites)
    raises(run(recs, loo("site", ["q"], role="test", val_fraction=0.2)), '"q"')
    raises(run(recs, loo("site", ["q"])), '"q"')
    raises(run(RECS, loo("subject", ["q"], role="test", val_fraction=0.2)), '"q"')


def test_planted_an_absent_held_out_contrast_is_refused():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    raises(run(recs, loo("contrast", ["pd"], role="test", val_fraction=0.0)), '"pd"')
    raises(run(table(SUBJECTS), loo("contrast", ["t1"], role="test", val_fraction=0.0)), "input_contrast")


def test_planted_ragged_columns_are_refused():
    with pytest.raises(ValueError, match="entries"):
        native.split_records(
            {"subject_id": ["a", "b"], "site": ["x"]},
            loo("site", ["x"]),
            0,
            None,
            (None, None, None),
        )


def test_planted_strategy_keys_are_closed():
    for bad in [
        {"kind": "bogus"},
        {"kind": "random", "val_fraction": 0.1, "test_fraction": 0.1, "group_by_identity": True, "x": 1},
        loo("subject", ["a"], axis_typo=1),
        {**loo("subject", ["a"]), "axis": "year"},
    ]:
        with pytest.raises(ValueError):
            native.split_records(columns(RECS), bad, 0, None, (None, None, None))
    with pytest.raises(TypeError):
        native.split_records(columns(RECS), {"kind": "random"}, None, None, (None, None, None))


# --- the random shape, few-shot and caps ---


def test_random_is_partition_records_over_the_identities():
    st = {"kind": "random", "val_fraction": 0.2, "test_fraction": 0.2, "group_by_identity": True}
    got = run(RECS, st, seed=9)[:3]
    want = native.partition_records(9, SUBJECTS, 0.2, 0.2, 9)
    assert got == tuple(a.tolist() for a in want)
    flat = {"kind": "random", "val_fraction": 0.2, "test_fraction": 0.2, "group_by_identity": False}
    assert run(RECS, flat, seed=9)[:3] == tuple(
        a.tolist() for a in native.partition_records(9, None, 0.2, 0.2, 9)
    )


def first_subjects(side, limit):
    seen = []
    for i in side:
        if SUBJECTS[i] not in seen:
            seen.append(SUBJECTS[i])
    keep = set(seen[:limit])
    return [i for i in side if SUBJECTS[i] in keep]


def test_caps_keep_the_first_n_subjects_of_each_side_in_index_order():
    st = {"kind": "pre_split", "by": "indices", "val": [3, 4, 5, 6], "test": [7, 8]}
    base = run(RECS, st)
    capped = run(RECS, st, caps=(1, 1, 1))
    assert capped[0] == first_subjects(base[0], 1) == [0, 1]
    assert capped[1] == first_subjects(base[1], 1) == [3, 4, 5]
    assert capped[2] == first_subjects(base[2], 1) == [7, 8]
    assert run(RECS, st, caps=(2, None, None))[0] == [0, 1, 2]


def test_few_shot_keeps_all_records_of_the_drawn_subjects_and_returns_them():
    st = {"kind": "random", "val_fraction": 0.0, "test_fraction": 0.0, "group_by_identity": True}
    train, _, _, drawn = run(RECS, st, seed=0, few_shot=(2, 17))
    assert drawn == native.few_shot_subjects(SUBJECTS, 2, 17)
    assert train == [i for i, s in enumerate(SUBJECTS) if s in drawn]


def test_planted_few_shot_with_a_train_cap_is_refused_and_n_is_range_checked():
    st = {"kind": "random", "val_fraction": 0.0, "test_fraction": 0.0, "group_by_identity": True}
    raises(run(RECS, st, few_shot=(2, 1), caps=(1, None, None)), "few_shot")
    raises(run(RECS, st, few_shot=(0, 1)), "num_subjects")
    raises(run(RECS, st, few_shot=(6, 1)), "num_subjects")
