"""Every device kernel file (`.cu`, `.cuh`) has one valid row in docs/responsibility/files.csv.

Only kernel files are held here: `python docs/responsibility/check_map.py` reports every source
file, and older `.rs` files still lack rows.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MAP = Path(__file__).resolve().parents[1] / "docs" / "responsibility"
KERNEL = (".cu", ".cuh")


@pytest.fixture(scope="module")
def world():
    if not (MAP.parents[1] / ".git").exists():
        pytest.skip("needs a git checkout: the check reads the tracked files")
    spec = importlib.util.spec_from_file_location("check_map", MAP / "check_map.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def problems(files, tracked=None):
        errs = m.problems(resp, files, m.tracked() if tracked is None else tracked)
        return [e for e in errs if e.split(": ")[0].endswith(KERNEL)]

    resp = m.read(MAP / "responsibilities.csv")
    return m, problems


@pytest.mark.parametrize("source", ["files.csv", "parts"])
def test_every_kernel_file_has_a_row(world, source) -> None:
    m, problems = world
    paths = [MAP / source] if source == "files.csv" else sorted((MAP / source).glob("*.files.csv"))
    files = [r for p in paths for r in m.read(p)]
    assert any(r["path"].endswith(".cu") for r in files)
    assert problems(files) == []


@pytest.mark.parametrize("suffix", KERNEL)
def test_planted_faults_go_red(world, suffix) -> None:
    m, problems = world
    files = m.read(MAP / "files.csv")
    row = next(r for r in files if r["path"].endswith(suffix))
    path = row["path"]
    assert problems([r for r in files if r is not row]) == [f"{path}: tracked but unmapped"]
    assert problems([*files, row]) == [f"{path}: two rows"]
    assert problems(files, m.tracked() - {path}) == [f"{path}: mapped but not tracked"]
    bad = {**row, "ids": "R-NONE-001"}
    assert problems([bad if r is row else r for r in files]) == [f"{path}: unknown id R-NONE-001"]
