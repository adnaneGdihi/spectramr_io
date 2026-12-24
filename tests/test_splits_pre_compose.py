"""`pre_split` with `allow_overlap`, and with a site hold-out and select in the same call."""

import pytest
from _strategy_oracle import columns, native, raises, run, run_prov, table

SUBJECTS = ["a", "a", "b", "c", "c", "d"]
SITES = ["x", "x", "y", "z", "z", "z"]
RECS = table(SUBJECTS, sites=SITES)


def idx(val=(), test=(), **kw):
    return {"kind": "pre_split", "by": "indices", "val": list(val), "test": list(test)} | kw


def test_overlap_is_refused_by_default_and_reported_when_allowed():
    raises(run(RECS, idx([1])), "leak", '"a"')
    raises(run(RECS, idx([1], allow_overlap=False)), "leak")
    train, val, test, _, prov = run_prov(RECS, idx([1], allow_overlap=True))
    assert (train, val, test) == ([0, 2, 3, 4, 5], [1], [])
    assert prov["overlap"] == {"subjects": 1, "files": 0}


def test_the_echo_names_what_the_call_declared():
    prov = run_prov(RECS, idx([2], allow_overlap=True, test_sites=["z"]))[4]
    assert prov == {
        "kind": "pre_split",
        "by": "indices",
        "allow_overlap": True,
        "test_sites": ["z"],
        "train_sites": [],
        "overlap": {"subjects": 0, "files": 0},
        "naming": "release",
    }
    assert run_prov(RECS, idx([2]))[4]["overlap"] is None
    assert run_prov(RECS, idx([2]))[4]["allow_overlap"] is False
    random = {"kind": "random", "val_fraction": 0.0, "test_fraction": 0.0, "group_by_identity": True}
    assert run_prov(RECS, random)[4] == {"kind": "random", "overlap": None, "naming": "release"}


def test_planted_allow_overlap_misuse_is_refused():
    for bad in [
        {"kind": "pre_split", "by": "ids", "val": ["r2.h5"], "test": [], "allow_overlap": True},
        {"kind": "pre_split", "by": "hints", "allow_overlap": True},
        {"kind": "pre_split", "by": "subjects", "val": ["a"], "test": [], "allow_overlap": True},
        {"kind": "leave_one_out", "axis": "site", "held_out": ["z"], "val": "held", "allow_overlap": True},
    ]:
        with pytest.raises(ValueError, match="legal keys"):
            native.split_records(columns(RECS), bad, 0)
    with pytest.raises((TypeError, ValueError)):
        native.split_records(columns(RECS), idx([1], allow_overlap="yes"), 0)


def test_allowing_overlap_still_refuses_a_repeated_index():
    raises(run(RECS, idx([2], [2], allow_overlap=True)), "more than once")


def test_test_sites_compose_with_the_pre_split_in_one_call():
    assert run(RECS, idx([2], test_sites=["z"]))[:3] == ([0, 1], [2], [3, 4, 5])


def test_planted_a_test_site_holding_a_val_record_is_refused():
    raises(run(RECS, idx([4], test_sites=["z"])), "record 4", "test site")


def test_planted_train_sites_with_test_sites_is_refused():
    raises(run(RECS, idx(test_sites=["z"], train_sites=["x"])), "train_sites and test_sites")


def test_train_sites_alone_drops_the_other_train_records():
    assert run(RECS, idx([2], [5], train_sites=["x", "y"]))[:3] == ([0, 1], [2], [5])


def test_planted_site_values_must_exist_be_folded_and_have_a_column():
    raises(run(RECS, idx(test_sites=["q"])), '"q"')
    raises(run(RECS, idx(test_sites=["Z"])), "case-folded")
    raises(run(table(SUBJECTS), idx(test_sites=["z"])), "site")


def test_a_pre_split_by_hints_takes_a_site_hold_out_too():
    hints = ["train", "train", "val", "train", "train", "train"]
    recs = table(SUBJECTS, sites=SITES, hints=hints)
    st = {"kind": "pre_split", "by": "hints", "test_sites": ["z"]}
    assert run(recs, st)[:3] == ([0, 1], [2], [3, 4, 5])


def test_select_runs_after_the_site_hold_out_in_the_same_call():
    out = run(RECS, idx(test_sites=["z"]), caps=(1, None, 1))
    assert out[:3] == ([0, 1], [], [3, 4])


def test_planted_few_shot_with_a_train_cap_is_refused_after_a_pre_split():
    raises(run(RECS, idx(test_sites=["z"]), few_shot=(1, 1), caps=(1, None, None)), "few_shot")
