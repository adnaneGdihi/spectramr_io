"""Every name of the stage table resolves, from the package and from its own module."""

from __future__ import annotations

import importlib

import pytest
import spectramr_io as sio
from spectramr_io._stage_names import STAGES
from spectramr_io.subjects.transform import Transform

_ROWS = [(module, name) for module, names in STAGES.items() for name in names]


def test_a_name_is_listed_once():
    names = [name for _, name in _ROWS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(("module", "name"), _ROWS)
def test_the_package_serves_the_class_of_the_module(module, name):
    owner = importlib.import_module(f"spectramr_io.subjects.mri.{module}")
    cls = getattr(sio, name)
    assert cls is getattr(owner, name)
    assert issubclass(cls, Transform)


def test_an_unknown_stage_is_refused():
    mri = importlib.import_module("spectramr_io.subjects.mri")
    with pytest.raises(AttributeError, match="NoSuchStage"):
        mri.NoSuchStage  # noqa: B018
