"""The Python owners of the site split, run as the loader runs them, against the site arm of `split_records`."""

import pytest
from _strategy_oracle import native

site_split = pytest.importorskip("spectramr.data.splits.site_split", reason="needs the owner tree")

NO_VAL = object()


def fold(value):
    return sorted(site_split.normalise_sites(value))


def records(sites):
    return [
        {"primary_path": f"r{i}.h5", "subject_id": f"s{i}", "metadata": {"site": s}}
        for i, s in enumerate(sites)
    ]


def python_split(sites, holdout=None, train_sites=None, test_sites=None, **flags):
    """(train, val, test) indices, or ('raises', message); validate, partition, drop in order."""
    recs = records(sites)
    pos = {r["primary_path"]: i for i, r in enumerate(recs)}
    try:
        declared = site_split.validate_test_sites(
            test_sites,
            holdout_site=holdout,
            train_sites=train_sites,
            dataset_type="kspace",
            paired_route=False,
        )
        train, val = site_split.partition_by_site(
            recs,
            holdout_site=holdout,
            train_sites=train_sites,
            file_name_pattern=None,
            consumer="t",
            **flags,
        )
        train, val, dropped = site_split.drop_test_sites(train, val, declared)
    except site_split.SiteSplitError as e:
        return ("raises", str(e))
    idx = lambda rs: [pos[r["primary_path"]] for r in rs]  # noqa: E731
    return idx(train), idx(val), idx(dropped)


def raw_split(sites, held=(), train=(), test=()):
    """`split_records` on the site axis with the held-out site as val, as the arrays it returns."""
    strategy = {"kind": "leave_one_out", "axis": "site", "held_out": list(held), "val": "held"}
    strategy |= {"train_values": list(train), "test": list(test)}
    cols = {
        "site": list(sites),
        "subject_id": [f"s{i}" for i in range(len(sites))],
        "primary_path": [f"r{i}.h5" for i in range(len(sites))],
    }
    return native.split_records(cols, strategy, 0)[:3]


def rust_split(sites, holdout=None, train_sites=None, test_sites=None):
    folded = [s.strip().casefold() for s in sites]
    try:
        out = raw_split(folded, fold(holdout), fold(train_sites), fold(test_sites))
    except ValueError as e:
        return ("raises", str(e))
    return tuple(a.tolist() for a in out)


def assert_parity(sites, holdout=None, train_sites=None, test_sites=None, *, rust_holdout=NO_VAL):
    """Same indices, or both raise and the Rust message names every site the Python one names.

    A split without a held-out site is refused here (the owner would validate on train).
    """
    if not fold(holdout if rust_holdout is NO_VAL else rust_holdout):
        rs = rust_split(sites, None, train_sites, test_sites)
        assert rs[0] == "raises" and "held-out site" in rs[1], rs
        return
    py = python_split(sites, holdout, train_sites, test_sites, require_holdout_match=True, require_train_sites_match=True)
    rs = rust_split(sites, holdout if rust_holdout is NO_VAL else rust_holdout, train_sites, test_sites)
    if py[0] == "raises" or rs[0] == "raises":
        assert py[0] == rs[0] == "raises", (py, rs)
        named = [
            s
            for s in fold(holdout) + fold(train_sites) + fold(test_sites)
            if repr(s) in py[1] or s in py[1]
        ]
        assert all(s in rs[1] for s in named), (py, rs)
    else:
        assert py == rs
