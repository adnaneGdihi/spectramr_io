"""``spectramr_io.__version__`` is the installed package version, and the two files that declare it agree."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
io = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")


def _crate_version():
    text = (ROOT / "crates/spectramr_io/Cargo.toml").read_text()
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def test_version_is_the_pyproject_version():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert io.__version__ == declared


def test_pyproject_and_crate_versions_agree():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert _crate_version() == declared
