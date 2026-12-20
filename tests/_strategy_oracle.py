"""Shared helpers of the `split_records` oracle files: a record table and the call."""

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")

CAPS = ("train", "val", "test")


def table(subjects, sites=None, inputs=None, targets=None, hints=None):
    """Records `r<i>.h5`, one per subject entry."""
    extra = {"site": sites, "input_contrast": inputs, "target_contrast": targets, "split_hint": hints}
    return [
        {"subject_id": s, "primary_path": f"r{i}.h5"}
        | {k: v[i] for k, v in extra.items() if v}
        for i, s in enumerate(subjects)
    ]


def columns(recs):
    return {k: [r.get(k) for r in recs] for k in sorted({k for r in recs for k in r})}


def run_prov(recs, strategy, seed=0, few_shot=None, caps=None):
    """(train, val, test, few_shot_subjects, provenance) as lists and a dict, or ('raises', message)."""
    select = {}
    if few_shot:
        select["few_shot"] = few_shot
    if caps:
        select["caps"] = {k: v for k, v in zip(CAPS, caps, strict=False) if v is not None}
    try:
        out = native.split_records(columns(recs), strategy, seed, select or None)
    except (ValueError, KeyError) as e:
        return ("raises", str(e))
    return tuple(a.tolist() if hasattr(a, "tolist") else a for a in out)


def run(recs, strategy, seed=0, few_shot=None, caps=None):
    """(train, val, test, few_shot_subjects) as lists, or ('raises', message)."""
    out = run_prov(recs, strategy, seed, few_shot, caps)
    return out if out[0] == "raises" else out[:4]


def loo(axis, held, val="held", test=None, **kw):
    """A leave-one-out dict: `val` is 'held' or a fraction (then the held value is the test side)."""
    base = {"kind": "leave_one_out", "axis": axis, "held_out": held, "val": val}
    if test is not None:
        base["test"] = test
    if not isinstance(val, str):
        base["test"] = "held"
        base["group_by_identity"] = kw.pop("group_by_identity", True)
    return base | kw


def raises(out, *words):
    assert out[0] == "raises", out
    for w in words:
        assert w in out[1], (w, out[1])
