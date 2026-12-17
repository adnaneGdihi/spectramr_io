"""`split_records` strategies, with planted violations."""

import pytest
from _strategy_oracle import columns, loo, native, raises, run, table

SUBJECTS = ["a", "a", "b", "c", "c", "c", "d", "e", "e"]
RECS = table(SUBJECTS)
RANDOM = {"kind": "random", "val_fraction": 0.0, "test_fraction": 0.0, "group_by_identity": True}


def pre(by, val=(), test=()):
    return {"kind": "pre_split", "by": by, "val": list(val), "test": list(test)}


def rust(strategy):
    out = run(RECS, strategy)
    return out if out[0] == "raises" else out[:3]


def by_fold(fold):
    return {"kind": "leave_one_out", "axis": "subject", "fold": fold, "val": "held"}


# SUBJECTS a=[0,1] b=[2] c=[3,4,5] d=[6] e=[7,8]
@pytest.mark.parametrize(
    ("held", "test", "want"),
    [
        ("a", [], ([2, 3, 4, 5, 6, 7, 8], [0, 1], [])),
        ("c", ["b"], ([0, 1, 6, 7, 8], [3, 4, 5], [2])),
        ("e", ["b", "d"], ([0, 1, 3, 4, 5], [7, 8], [2, 6])),
    ],
)
def test_leave_one_subject_out_holds_the_subject_as_val_and_the_listed_ones_as_test(held, test, want):
    assert rust(loo("subject", [held], test=test)) == want


@pytest.mark.parametrize(
    ("fold", "val"), [(0, [0, 1]), (2, [3, 4, 5]), (4, [7, 8])]
)
def test_a_fold_picks_the_sorted_subject(fold, val):
    train, got, test = rust(by_fold(fold))
    assert got == val and test == [] and sorted(train + got) == list(range(9))


@pytest.mark.parametrize(
    ("val", "test", "want"),
    [
        (["a"], ["b"], ([3, 4, 5, 6, 7, 8], [0, 1], [2])),
        (["a", "d"], [], ([2, 3, 4, 5, 7, 8], [0, 1, 6], [])),
        ([], ["c", "e"], ([0, 1, 2, 6], [], [3, 4, 5, 7, 8])),
        (["e"], ["a", "b"], ([3, 4, 5, 6], [7, 8], [0, 1, 2])),
    ],
)
def test_subject_lists_are_a_pre_split(val, test, want):
    assert rust(pre("subjects", val, test)) == want


def test_leave_one_out_and_subject_lists_refuse_unknown_or_overlapping_subjects():
    for holdout, test in [("zz", []), ("a", ["a"]), ("a", ["zz"])]:
        assert rust(loo("subject", [holdout], test=test))[0] == "raises"
    assert rust(pre("subjects", ["zz"]))[0] == "raises"
    assert rust(by_fold(99))[0] == "raises"


# --- the held-out value as the test side; the rest is split by the seeded unit shuffle ---


def test_a_held_out_subject_is_the_test_side_and_the_rest_is_partitioned():
    train, val, test, _ = run(RECS, loo("subject", ["c"], val=0.34), seed=5)
    assert test == [3, 4, 5]
    rest = [i for i in range(len(RECS)) if i not in test]
    want = native.partition_records(len(rest), [SUBJECTS[i] for i in rest], 0.34, 0.0, 5)
    assert val == [rest[j] for j in want[1].tolist()]
    assert train == [rest[j] for j in want[0].tolist()]


def test_the_site_axis_keeps_the_site_whole_and_the_seed_matters():
    sites = ["x", "y", "x", "z", "y", "x", "z", "y", "x"]
    recs = table(SUBJECTS, sites=sites)
    train, val, test, _ = run(recs, loo("site", ["z"], val=0.3, group_by_identity=False), seed=1)
    assert test == [3, 6] and sorted(train + val) == [0, 1, 2, 4, 5, 7, 8]
    vals = {tuple(run(recs, loo("site", ["z"], val=0.3, group_by_identity=False), seed=s)[1])
            for s in range(20)}
    assert len(vals) > 1


# --- contrast axis: a record carries a set of values; held = ANY, keep = ALL ---

C_IN = ["t1", "t1", "t2", "t2", "flair", "t1", "t2", "flair", "t1"]
C_TG = ["t2", "flair", "t1", "flair", "t1", "t2", "t1", "t2", "flair"]


def test_a_pair_is_held_out_when_input_or_target_is_the_contrast():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    out = run(recs, loo("contrast", ["flair"], val=0.0))
    assert out[2] == [i for i in range(9) if "flair" in (C_IN[i], C_TG[i])]
    assert not set(out[0]) & set(out[2])


def test_a_pair_trains_only_when_every_value_is_a_train_value():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    raises(run(recs, loo("contrast", ["flair"], val=0.0, train_values=["t1"])), "training split empty")
    out = run(recs, loo("contrast", ["flair"], val=0.0, train_values=["t1", "t2"]))
    assert out[0] == [i for i in range(9) if "flair" not in (C_IN[i], C_TG[i])]


def test_an_unpaired_record_carries_only_its_input_value():
    recs = table(SUBJECTS, inputs=C_IN, targets=[None, *C_TG[1:]])
    out = run(recs, loo("contrast", ["t2"], val=0.0))
    assert out[2] == [i for i in range(9) if "t2" in (C_IN[i], (C_TG[i] if i else ""))]


def test_planted_a_contrast_as_the_validation_side_is_refused():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    raises(run(recs, loo("contrast", ["t2"])), "test side only")


def test_planted_a_contrast_with_test_values_is_refused():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    st = loo("contrast", ["t1"], val=0.0) | {"test": ["flair"]}
    raises(run(recs, st), "test side")


# --- pre-split by id, index and hint ---


def test_pre_split_by_id_index_and_hint_agree():
    by_id = run(RECS, pre("ids", ["r2.h5"], ["r6.h5"]))
    by_ix = run(RECS, pre("indices", [2], [6]))
    hints = ["train"] * 9
    hints[2], hints[6] = "val", "test"
    by_hint = run(table(SUBJECTS, hints=hints), {"kind": "pre_split", "by": "hints"})
    assert by_id[:3] == by_ix[:3] == by_hint[:3]
    assert by_id[1] == [2] and by_id[2] == [6] and by_id[0] == [0, 1, 3, 4, 5, 7, 8]


def test_pre_split_computes_nothing_so_the_seed_is_irrelevant():
    st = pre("indices", [2], [6])
    assert run(RECS, st, seed=1) == run(RECS, st, seed=2**64 - 1)


# --- planted violations: each turns a refusal red ---


def test_planted_a_leaking_pre_split_is_refused():
    raises(run(RECS, pre("indices", [1])), "leak", '"a"')
    raises(run(RECS, pre("indices", [3], [5])), "leak")


def test_planted_a_site_split_sharing_a_subject_across_sides_is_refused():
    recs = table(["a", "b", "a", "c"], sites=["x", "x", "y", "y"])
    raises(run(recs, loo("site", ["y"])), "leak", '"a"')
    ok = table(["a", "b", "c", "d"], sites=["x", "x", "y", "y"])
    assert run(ok, loo("site", ["y"]))[1] == [2, 3]


def test_planted_a_file_in_two_sides_is_refused():
    recs = table(["a", "b", "c"], sites=["x", "y", "y"])
    recs[2]["primary_path"] = recs[0]["primary_path"]
    raises(run(recs, loo("site", ["y"])), "file path")


def test_planted_a_manifest_overlapping_val_and_test_is_refused():
    raises(run(RECS, pre("indices", [2], [2])), "more than once")
    raises(run(RECS, pre("ids", ["r2.h5"], ["r2.h5"])), "both")
    raises(run(RECS, pre("subjects", ["a"], ["a"])), "both")


def test_planted_an_unlisted_id_or_index_is_refused():
    raises(run(RECS, pre("ids", ["nope.h5"])), "nope.h5")
    raises(run(RECS, pre("indices", [99])), "99")
    bad = table(SUBJECTS, hints=["train", "dev"] + ["train"] * 7)
    raises(run(bad, {"kind": "pre_split", "by": "hints"}), "split_hint")


def test_planted_a_missing_held_out_value_is_refused():
    recs = table(SUBJECTS, sites=["x", "y"] * 4 + ["x"])
    raises(run(recs, loo("site", ["q"], val=0.2, group_by_identity=False)), '"q"')
    raises(run(recs, loo("site", ["q"])), '"q"')
    raises(run(RECS, loo("subject", ["q"], val=0.2)), '"q"')


def test_planted_a_site_split_without_a_held_out_site_is_refused():
    recs = table(SUBJECTS, sites=["x", "y"] * 4 + ["x"])
    raises(run(recs, loo("site", [], train_values=["x"])), "held-out site", "train_sites")


def test_planted_an_absent_held_out_contrast_is_refused():
    recs = table(SUBJECTS, inputs=C_IN, targets=C_TG)
    raises(run(recs, loo("contrast", ["pd"], val=0.0)), '"pd"')
    raises(run(table(SUBJECTS), loo("contrast", ["t1"], val=0.0)), "input_contrast")


def test_planted_ragged_columns_are_refused():
    with pytest.raises(ValueError, match="entries"):
        native.split_records(
            {"subject_id": ["a", "b"], "site": ["x"]}, loo("site", ["x"]), 0
        )


def test_planted_strategy_keys_are_closed_and_listed():
    for bad in [
        {"kind": "bogus"},
        RANDOM | {"x": 1},
        loo("subject", ["a"], axis_typo=1),
        {**loo("subject", ["a"]), "axis": "year"},
        {**loo("subject", ["a"]), "val": "held", "test": "held"},
        {**loo("subject", ["a"]), "fold": 1},
        loo("subject", ["a"], val=0.2) | {"test": ["b"]},
    ]:
        with pytest.raises(ValueError):
            native.split_records(columns(RECS), bad, 0)
    with pytest.raises(ValueError, match="legal keys"):
        native.split_records(columns(RECS), RANDOM | {"x": 1}, 0)
    with pytest.raises((TypeError, ValueError, KeyError)):
        native.split_records(columns(RECS), {"kind": "random"}, None)


def test_planted_a_grouping_is_never_implied():
    st = loo("subject", ["c"], val=0.3)
    del st["group_by_identity"]
    with pytest.raises(KeyError, match="group_by_identity"):
        native.split_records(columns(RECS), st, 0)


# --- the random shape, few-shot and caps ---


def test_random_is_partition_records_over_the_identities():
    st = RANDOM | {"val_fraction": 0.2, "test_fraction": 0.2}
    want = native.partition_records(9, SUBJECTS, 0.2, 0.2, 9)
    assert run(RECS, st, seed=9)[:3] == tuple(a.tolist() for a in want)
    flat = st | {"group_by_identity": False}
    want = native.partition_records(9, None, 0.2, 0.2, 9)
    assert run(RECS, flat, seed=9)[:3] == tuple(a.tolist() for a in want)


def first_subjects(side, limit):
    seen = []
    for i in side:
        if SUBJECTS[i] not in seen:
            seen.append(SUBJECTS[i])
    return [i for i in side if SUBJECTS[i] in set(seen[:limit])]


def test_caps_keep_the_first_n_subjects_of_each_side_in_index_order():
    st = pre("indices", [3, 4, 5, 6], [7, 8])
    base = run(RECS, st)
    capped = run(RECS, st, caps=(1, 1, 1))
    assert capped[0] == first_subjects(base[0], 1) == [0, 1]
    assert capped[1] == first_subjects(base[1], 1) == [3, 4, 5]
    assert capped[2] == first_subjects(base[2], 1) == [7, 8]
    assert run(RECS, st, caps=(2, None, None))[0] == [0, 1, 2]


def test_few_shot_keeps_all_records_of_the_drawn_subjects_and_returns_them():
    train, _, _, drawn = run(RECS, RANDOM, seed=0, few_shot=(2, 17))
    assert drawn == native.few_shot_subjects(SUBJECTS, 2, 17)
    assert train == [i for i, s in enumerate(SUBJECTS) if s in drawn]


def test_planted_few_shot_with_a_train_cap_is_refused_and_n_is_range_checked():
    raises(run(RECS, RANDOM, few_shot=(2, 1), caps=(1, None, None)), "few_shot")
    raises(run(RECS, RANDOM, few_shot=(0, 1)), "num_subjects")
    raises(run(RECS, RANDOM, few_shot=(6, 1)), "num_subjects")
