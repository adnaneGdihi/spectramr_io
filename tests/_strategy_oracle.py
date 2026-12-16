"""Shared helpers of the `split_records` oracle files: a record table and the call."""

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")


def table(subjects, sites=None, inputs=None, targets=None, hints=None):
    """Records `r<i>.h5`, one per subject entry, as the dict list and the native columns."""
    recs = []
    for i, s in enumerate(subjects):
        rec = {"subject_id": s, "primary_path": f"r{i}.h5"}
        if sites:
            rec["site"] = sites[i]
        if inputs:
            rec["input_contrast"] = inputs[i]
        if targets:
            rec["target_contrast"] = targets[i]
        if hints:
            rec["split_hint"] = hints[i]
        recs.append(rec)
    return recs


def columns(recs):
    keys = {k for r in recs for k in r}
    return {k: [r.get(k) for r in recs] for k in sorted(keys)}


def run(recs, strategy, seed=0, few_shot=None, caps=(None, None, None)):
    """(train, val, test, few_shot_subjects) as lists, or ('raises', message)."""
    try:
        out = native.split_records(columns(recs), strategy, seed, few_shot, caps)
    except ValueError as e:
        return ("raises", str(e))
    return tuple(a.tolist() if hasattr(a, "tolist") else a for a in out)


def loo(axis, held, role="val", **kw):
    base = {"kind": "leave_one_out", "axis": axis, "role": role, "held_out": held}
    if axis == "site" and role == "val":
        base |= {"require_holdout_match": True, "require_train_sites_match": True}
    if role == "test":
        base["val_fraction"] = kw.pop("val_fraction")
    if axis == "contrast":
        base["allow_unpaired"] = kw.pop("allow_unpaired", False)
    return base | kw


def raises(out, *words):
    assert out[0] == "raises", out
    for w in words:
        assert w in out[1], (w, out[1])
