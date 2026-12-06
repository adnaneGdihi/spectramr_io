"""Rust's PlaneSpec check against the Python producer: same digest, same bytes, one decision."""

from __future__ import annotations

import json

import pytest

native = pytest.importorskip("spectramr_native")
from spectramr.data.plane_spec.canonical import dumps  # noqa: E402
from spectramr.data.plane_spec.errors import PlaneRefused  # noqa: E402
from spectramr.data.plane_spec.spec import PlaneSpec, build_plane_spec  # noqa: E402
from spectramr.data.plane_spec.validate import validate_plane_spec  # noqa: E402
from tests.unit.data.plane_spec._settings import make_settings  # noqa: E402

SERVED_STAGE = {
    "kind": "CoilDropout",
    "slot": "declared",
    "placement": "coil_select",
    "options": {"probability": 0.5},
    "stages": (),
}


@pytest.fixture(scope="module")
def spec():
    return build_plane_spec(make_settings())


def _with(spec: PlaneSpec, **sections) -> PlaneSpec:
    fields = {n: getattr(spec, n) for n in spec.__dataclass_fields__}
    return PlaneSpec(**{**fields, **sections})


@pytest.fixture(scope="module")
def served(spec):
    """The minimal spec with every kind and rule replaced by one the table serves."""
    table = native.plane_table()
    rules = {k: v for k, v in spec.rules.items() if k in table["rule"]}
    chain = {role: {**plan, "stages": (SERVED_STAGE,)} for role, plan in spec.chain.items()}
    datasets = (
        {"kind": "universal_fastmri_h5", "route": "kspace", "options": {}, "roles": ("train",)},
    )
    collate = {**spec.collate, "strategy": "image"}
    return _with(spec, rules=rules, chain=chain, datasets=datasets, collate=collate)


def test_rust_digest_equals_python_digest(spec, served):
    for s in (spec, served):
        assert native.plane_spec_digest(s.to_bytes()) == s.digest()
    assert native.plane_spec_check(served.to_bytes()) == served.digest()


def test_the_minimal_spec_is_refused_at_its_first_unserved_entry(spec):
    with pytest.raises(PlaneRefused) as err:
        native.plane_spec_check(spec.to_bytes())
    first = min(spec.datasets[0]["options"])  # the family reads DatasetIndex options, not these
    assert (err.value.area, err.value.kind, err.value.option) == (
        "dataset",
        "universal_fastmri_h5",
        first,
    )


def test_byte_flips_and_key_order_are_refused(served):
    data = served.to_bytes()
    for i in (0, 1, len(data) // 2, len(data) - 1):
        flipped = bytearray(data)
        flipped[i] ^= 0x20
        try:
            digest = native.plane_spec_digest(bytes(flipped))
        except PlaneRefused:
            continue
        assert digest != served.digest()
    body = json.loads(data)
    reordered = json.dumps(dict(reversed(body.items())), separators=(",", ":")).encode()
    spaced = json.dumps(body, sort_keys=True).encode()
    for bad in (reordered, spaced, data + b" ", data[:-1]):
        with pytest.raises(PlaneRefused) as err:
            native.plane_spec_digest(bad)
        assert (err.value.area, err.value.kind) == ("spec", "canonical")


def _planted(served):
    body = json.loads(served.to_bytes())
    stage = dict(SERVED_STAGE)
    yield "stage kind", {**stage, "kind": "Made"}, None, ("stage", "Made", None)
    yield "option", {**stage, "options": {"bogus": 1}}, None, ("stage", "CoilDropout", "bogus")
    yield "rule id", None, {**served.rules, "made.up": 1}, ("rule", "made.up", None)
    yield "version", None, body | {"plane_spec": 2}, ("spec", "version", None)
    yield "extra key", None, body | {"zzz": 1}, ("spec", "zzz", None)


@pytest.mark.parametrize("name", ["stage kind", "option", "rule id", "version", "extra key"])
def test_planted_violations_raise_naming_the_offender(served, name):
    case = {n: (stage, other, want) for n, stage, other, want in _planted(served)}
    stage, other, want = case[name]
    if stage is not None:
        chain = {role: {**plan, "stages": (stage,)} for role, plan in served.chain.items()}
        bad = _with(served, chain=chain)
        data = bad.to_bytes()
    elif name == "rule id":
        bad = _with(served, rules=other)
        data = bad.to_bytes()
    else:
        bad, data = None, dumps(other)
    with pytest.raises(PlaneRefused) as rust:
        native.plane_spec_check(data)
    assert (rust.value.area, rust.value.kind, rust.value.option) == want
    if bad is not None:
        with pytest.raises(PlaneRefused) as py:
            validate_plane_spec(bad)
        assert (py.value.area, py.value.kind, py.value.option, py.value.reason) == (
            rust.value.area,
            rust.value.kind,
            rust.value.option,
            rust.value.reason,
        )


def test_the_table_lists_every_degrade_row_and_the_rule_choices():
    table = native.plane_table()
    rows = {(s, n) for s, n, _ in native.degrade_table()}
    assert {tuple(k.split("/", 1)) for k in table["degrade"]} == rows
    refused = [k for k, r in table["degrade"].items() if r["status"] == "refused"]
    assert len(refused) == 5 and all(table["degrade"][k]["reason"] for k in refused)
    assert table["rule"]["undersample.mask_seed"]["options"] == ["42"]
    assert set(table["writer"]) == {"h5", "nifti", "nifti_gz", "npy", "npz", "png", "png_grid"}


def test_a_spec_past_the_size_limit_raises_before_parsing():
    huge = b" " * (4 * 1024 * 1024 + 1)
    for call in (native.plane_spec_check, native.plane_spec_digest):
        with pytest.raises(ValueError, match="exceeds the 4194304-byte limit"):
            call(huge)
