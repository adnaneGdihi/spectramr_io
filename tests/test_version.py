"""``spectramr_io.__version__`` is the installed package version, and the two files that declare it agree."""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
io = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")

DECLARED = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
CRATE = tomllib.loads((ROOT / "crates/spectramr_io/Cargo.toml").read_text())["package"]["version"]


def test_version_is_the_pyproject_version():
    assert io.__version__ == DECLARED


def test_pyproject_and_crate_versions_agree():
    assert CRATE == DECLARED


def test_a_missing_distribution_is_an_attribute_error(monkeypatch):
    import importlib.metadata as md

    def absent(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", absent)
    monkeypatch.delitem(vars(io), "__version__", raising=False)
    assert not hasattr(io, "__version__")
    assert getattr(io, "__version__", None) is None
