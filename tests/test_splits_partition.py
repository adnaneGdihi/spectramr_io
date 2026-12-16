"""`partition_records` against the `npy_slice` route: shuffle, then `resolve_split`."""

import random

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")
resolve = pytest.importorskip("spectramr.data.splits.resolve", reason="needs the owner tree")
split_utils = pytest.importorskip("spectramr.data.splits.split_utils")


def files(n):
    return [f"sub-{i % 7:02d}_run{i}.npy" if i % 3 else f"case{i}.npy" for i in range(n)]


def owner(names, val, test, seed, grouped=True):
    """(train, val, test) as sorted indices into `names`, as the npy_slice route computes them."""
    pos = {f: i for i, f in enumerate(names)}
    shuffled = list(names)
    random.Random(seed).shuffle(shuffled)
    key = split_utils.record_split_key if grouped else (lambda f: f)
    plan = resolve.resolve_split(shuffled, val, test, key=key)
    return tuple(sorted(pos[f] for f in side) for side in plan.train_val_test())


def rust(names, val, test, seed, grouped=True):
    recs = [{"path": f} for f in names]
    out = native.partition_records(recs, val, test, grouped, seed)
    return tuple(a.tolist() for a in out[:3])


def both(names, val, test, seed, grouped=True):
    try:
        py = owner(names, val, test, seed, grouped)
    except ValueError:
        with pytest.raises(ValueError):
            rust(names, val, test, seed, grouped)
        return None
    assert rust(names, val, test, seed, grouped) == py
    return py


@pytest.mark.parametrize("seed", [42, 7, 2**40 + 3, 2**64 - 1])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 13, 40, 101])
@pytest.mark.parametrize("val,test", [(0.0, 0.0), (0.1, 0.0), (0.25, 0.0), (0.2, 0.1), (0.0, 0.3)])
@pytest.mark.parametrize("grouped", [True, False])
def test_matches_the_npy_slice_route(n, val, test, seed, grouped):
    both(files(n), val, test, seed, grouped)


def test_the_documented_rounding_cases_agree():
    for n, frac in [(5, 0.5), (5, 0.1), (7, 0.5), (10, 0.25), (3, 0.5)]:
        assert both([f"f{i}.npy" for i in range(n)], frac, 0.0, 42, False) is not None


def test_refusals_are_shared():
    assert both(["a.npy"], 0.2, 0.0, 42) is None
    assert both(["a.npy", "b.npy"], 0.5, 0.5, 42) is None
    with pytest.raises(ValueError, match="finite"):
        rust(files(6), float("nan"), 0.0, 1)


def test_the_seed_is_required_and_in_range():
    recs = [{"path": f} for f in files(6)]
    with pytest.raises(TypeError):
        native.partition_records(recs, 0.2, 0.0, True)
    with pytest.raises(TypeError):
        native.partition_records(recs, 0.2, 0.0, True, None)
    for seed in (-1, 2**64):
        with pytest.raises(OverflowError):
            native.partition_records(recs, 0.2, 0.0, True, seed)


def test_sources_are_reported_per_record_when_grouped():
    recs = [{"path": "sub-01_a.h5"}, {"path": "/d/2022061001_T101.h5"}, {"path": "x.h5"}]
    *_, sources = native.partition_records(recs, 0.0, 0.0, True, 1)
    assert sources == ["subject_label", "m4raw_name", "file"]
    *_, none = native.partition_records(recs, 0.0, 0.0, False, 1)
    assert none == []


def test_m4raw_contrasts_of_one_patient_stay_together():
    recs = [{"path": f"/d/20220610{p:02d}_{c}.h5"} for p in range(10) for c in ("T101", "T201")]
    tr, va, te, _ = native.partition_records(recs, 0.3, 0.2, True, 42)
    for side in (tr, va, te):
        assert len(side) % 2 == 0 and all(side.tolist().count(i ^ 1) for i in side)


# --- planted violations ---


def test_planted_an_unshuffled_tail_split_is_caught():
    names = files(40)
    plain = tuple(
        sorted(names.index(f) for f in side)
        for side in resolve.resolve_split(names, 0.25, 0.0, key=lambda f: f).train_val_test()
    )
    assert rust(names, 0.25, 0.0, 42, False) != plain


def test_planted_a_wrong_seed_is_caught():
    assert rust(files(40), 0.25, 0.0, 42) != rust(files(40), 0.25, 0.0, 43)


def test_planted_ungrouped_splitting_leaks_a_subject():
    names = [f"sub-{i % 4:02d}_run{i}.npy" for i in range(24)]
    subject = lambda i: names[i][:6]  # noqa: E731
    leaky = rust(names, 0.25, 0.0, 5, grouped=False)
    tr, va, _ = leaky
    assert {subject(i) for i in tr} & {subject(i) for i in va}
    tr, va, _ = rust(names, 0.25, 0.0, 5, grouped=True)
    assert not {subject(i) for i in tr} & {subject(i) for i in va}


def test_planted_an_unordered_side_is_caught():
    def ascending(side):
        return side == sorted(side)

    assert all(ascending(side) for side in rust(files(40), 0.2, 0.1, 42))
    assert not ascending([3, 1, 2])
