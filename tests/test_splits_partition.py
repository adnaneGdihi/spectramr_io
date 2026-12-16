"""`partition_records` against a Python reference of the unit-shuffle rule, and `npy_slice`.

The rule: the units are the identities in first-seen record order, shuffled by
`random.Random(seed).shuffle`, then split from the tail. It equals the `npy_slice` route
(shuffle the files, then `resolve_split`) when each identity has one record, and differs on
purpose otherwise: shuffling records and then grouping is size-biased.
"""

import random

import pytest
from _identity_oracle import split_utils

native = pytest.importorskip("spectramr_io", reason="build it first")
resolve = pytest.importorskip("spectramr.data.splits.resolve", reason="needs the owner tree")


def labels(n, per=3):
    return [f"p{i // per}" for i in range(n)]


def reference(groups, val, test, seed):
    """Sorted indices per side, by the unit-shuffle rule written out in plain Python."""
    units = list(dict.fromkeys(groups))
    random.Random(seed).shuffle(units)
    side = {
        u: k
        for k, part in enumerate(split_utils.split_index_three_way(units, val, test))
        for u in part
    }
    return tuple([i for i, g in enumerate(groups) if side[g] == k] for k in range(3))


def rust(n, groups, val, test, seed):
    return tuple(a.tolist() for a in native.partition_records(n, groups, val, test, seed))


def both(n, groups, val, test, seed):
    """The reference's split, with the native one asserted equal; None when both refuse."""
    try:
        want = reference(groups or [f"r{i}" for i in range(n)], val, test, seed)
    except ValueError:
        with pytest.raises(ValueError):
            rust(n, groups, val, test, seed)
        return None
    assert rust(n, groups, val, test, seed) == want
    return want


@pytest.mark.parametrize("seed", [42, 7, 2**40 + 3, 2**64 - 1])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 13, 40, 101])
@pytest.mark.parametrize("val,test", [(0.0, 0.0), (0.1, 0.0), (0.25, 0.0), (0.2, 0.1), (0.0, 0.3)])
@pytest.mark.parametrize("grouped", [True, False])
def test_matches_the_unit_shuffle_reference(n, val, test, seed, grouped):
    both(n, labels(n) if grouped else None, val, test, seed)


def test_one_record_per_identity_is_the_npy_slice_route():
    names = [f"sub-{i:02d}_run.npy" for i in range(40)]
    pos = {f: i for i, f in enumerate(names)}
    for seed in (42, 7):
        shuffled = list(names)
        random.Random(seed).shuffle(shuffled)
        plan = resolve.resolve_split(shuffled, 0.2, 0.1, key=split_utils.record_split_key)
        npy = tuple(sorted(pos[f] for f in side) for side in plan.train_val_test())
        assert rust(40, names, 0.2, 0.1, seed) == npy == rust(40, None, 0.2, 0.1, seed)


def test_several_records_per_identity_differ_from_npy_slice_by_design():
    names = [f"sub-{i % 6:02d}_run{i}.npy" for i in range(60)]
    key = split_utils.record_split_key
    pos = {f: i for i, f in enumerate(names)}
    differs = 0
    for seed in range(30):
        shuffled = list(names)
        random.Random(seed).shuffle(shuffled)
        plan = resolve.resolve_split(shuffled, 0.34, 0.0, key=key)
        npy = tuple(sorted(pos[f] for f in side) for side in plan.train_val_test())
        differs += rust(60, [key(f) for f in names], 0.34, 0.0, seed) != npy
    assert differs


def test_refusals_are_shared():
    assert both(1, None, 0.2, 0.0, 42) is None
    assert both(2, None, 0.5, 0.5, 42) is None
    assert both(1, None, 0.0, 0.0, 42) is not None
    with pytest.raises(ValueError, match="finite"):
        rust(6, None, float("nan"), 0.0, 1)
    with pytest.raises(ValueError, match="labels"):
        rust(6, ["a"], 0.2, 0.0, 1)


def test_the_seed_is_required_and_in_range():
    with pytest.raises(TypeError):
        native.partition_records(6, None, 0.2, 0.0)
    with pytest.raises(TypeError):
        native.partition_records(6, None, 0.2, 0.0, None)
    for seed in (-1, 2**64):
        with pytest.raises(OverflowError):
            native.partition_records(6, None, 0.2, 0.0, seed)


def test_sides_ascend_and_cover_the_table():
    sides = rust(97, labels(97), 0.2, 0.1, 42)
    assert all(side == sorted(side) for side in sides)
    assert sorted(i for side in sides for i in side) == list(range(97))


def test_m4raw_contrasts_of_one_patient_stay_together():
    paths = [f"/d/20220610{p:02d}_{c}.h5" for p in range(10) for c in ("T101", "T201")]
    groups = [g for g, _ in native.record_identities({"path": paths})]
    for side in rust(len(paths), groups, 0.3, 0.2, 42):
        assert all((i ^ 1) in side for i in side)


# --- planted violations ---


def test_planted_an_unshuffled_tail_split_is_caught():
    tail = split_utils.split_index_three_way(list(range(40)), 0.175, 0.075)
    assert rust(40, None, 0.175, 0.075, 42) != tuple(map(list, tail))


def test_planted_a_wrong_seed_is_caught():
    assert rust(40, labels(40), 0.25, 0.0, 42) != rust(40, labels(40), 0.25, 0.0, 43)


def test_planted_ungrouped_splitting_leaks_an_identity():
    groups = [f"sub-{i % 4:02d}" for i in range(24)]
    tr, va, _ = rust(24, None, 0.25, 0.0, 5)
    assert {groups[i] for i in tr} & {groups[i] for i in va}
    tr, va, _ = rust(24, groups, 0.25, 0.0, 5)
    assert not {groups[i] for i in tr} & {groups[i] for i in va}
