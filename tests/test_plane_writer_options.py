"""The writer rows of Rust's ``plane_table()`` against spectraMR's ``data.modes.infer.output``: a
declared writer is served, and an option the table does not list is refused by name."""

from __future__ import annotations

import typing

import pytest

native = pytest.importorskip("spectramr_io")
from spectramr.config.schemas.data.outputs import WriterFormat
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.runtime_sections import writers_section
from spectramr.data.plane_spec.spec import PlaneSpec, build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

OUTPUT_FORMATS = typing.get_args(WriterFormat)


def _declaring(fmt: str):
    return make_settings(data__modes__infer__output__format=fmt)


def _with_writers(spec: PlaneSpec, writers: tuple) -> PlaneSpec:
    fields = {n: getattr(spec, n) for n in spec.__dataclass_fields__}
    return PlaneSpec(**{**fields, "writers": writers})


def test_every_writer_lists_options_and_the_output_ones_list_what_python_sends():
    rows = native.plane_table()["writer"]
    assert all(r["options"] is not None for r in rows.values()), rows
    assert {k for k, r in rows.items() if r["options"]} == set(OUTPUT_FORMATS)
    for fmt in OUTPUT_FORMATS:
        (sent,) = writers_section(_declaring(fmt))
        assert sent["kind"] == fmt
        assert sorted(rows[fmt]["options"]) == sorted(sent["options"])


@pytest.mark.parametrize("fmt", OUTPUT_FORMATS)
def test_a_declared_infer_writer_round_trips_through_plane_spec_validation(fmt):
    spec = build_plane_spec(_declaring(fmt))
    assert [w["kind"] for w in spec.writers] == [fmt]
    assert validate_plane_spec(spec) == spec.digest()
    assert native.plane_spec_check(spec.to_bytes()) == spec.digest()


def _planted(declared: dict):
    options = declared["options"]
    yield "unknown", {**declared, "options": {**options, "bogus": 1}}, "bogus"
    misspelt = {("temporals" if k == "temporal" else k): v for k, v in options.items()}
    yield "misspelt", {**declared, "options": misspelt}, "temporals"
    yield "encoder only", {**declared, "kind": "png"}, "filename_template"


@pytest.mark.parametrize("name", ["unknown", "misspelt", "encoder only"])
def test_a_planted_writer_option_is_refused_naming_it(name):
    spec = build_plane_spec(_declaring("npy"))
    (declared,) = spec.writers
    case = {n: (w, bad) for n, w, bad in _planted(declared)}
    writer, bad = case[name]
    with pytest.raises(PlaneRefused) as err:
        validate_plane_spec(_with_writers(spec, (writer,)))
    assert (err.value.area, err.value.kind, err.value.option) == ("writer", writer["kind"], bad)
