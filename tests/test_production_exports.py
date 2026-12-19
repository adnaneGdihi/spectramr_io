"""Every name gan_mri src calls exists in the production wheel (built without `parity`)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "crates" / "spectramr_io" / "src" / "py"
LISTED = [
    ln.strip()
    for ln in (Path(__file__).parent / "production_exports.txt").read_text().splitlines()
    if ln.strip() and not ln.startswith("#")
]
FN = re.compile(r"wrap_pyfunction!\((\w+)")


def _module_text(py: Path, mod: str) -> str:
    f = py / f"{mod}.rs"
    if f.exists():
        return f.read_text()
    return "\n".join(p.read_text() for p in sorted((py / mod).rglob("*.rs")))


def parity_only_names(py: Path) -> set[str]:
    """Bindings registered only under `parity`: `register_parity` modules plus gated lines."""
    mod_rs = (py / "mod.rs").read_text()
    body = re.search(r"fn register_parity\(.*?\n\}", mod_rs, re.S).group(0)
    names: set[str] = set()
    for mod in re.findall(r"(\w+)::register\(m\)", body):
        names |= set(FN.findall(_module_text(py, mod)))
    for f in py.rglob("*.rs"):
        gated = False
        for line in f.read_text().splitlines():
            s = line.strip()
            if s == '#[cfg(feature = "parity")]':
                gated = True
                continue
            if gated and "wrap_pyfunction!" in s:
                names |= set(FN.findall(s))
            gated = False
    return names


def violations(listed: list[str], py: Path) -> list[str]:
    return sorted(set(listed) & parity_only_names(py))


def test_no_listed_name_is_parity_only() -> None:
    assert violations(LISTED, PY) == []


def test_a_parity_only_listed_name_is_caught(tmp_path: Path) -> None:
    (tmp_path / "mod.rs").write_text("fn register_parity(m: &M) -> R {\n    planted::register(m)\n}\n")
    (tmp_path / "planted.rs").write_text("m.add_function(wrap_pyfunction!(planted_into, m)?)?;")
    assert violations(["planted_into", "other"], tmp_path) == ["planted_into"]


def test_a_cfg_gated_registration_is_caught(tmp_path: Path) -> None:
    (tmp_path / "mod.rs").write_text("fn register_parity(m: &M) -> R {\n    Ok(())\n}\n")
    (tmp_path / "x.rs").write_text(
        '    #[cfg(feature = "parity")]\n    m.add_function(wrap_pyfunction!(gated_into, m)?)?;\n'
    )
    assert violations(["gated_into"], tmp_path) == ["gated_into"]


def test_the_installed_wheel_exports_every_listed_name() -> None:
    pytest.importorskip("spectramr_io")
    from spectramr_io import _native

    assert [n for n in LISTED if not hasattr(_native, n)] == []
