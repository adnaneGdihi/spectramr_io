"""Skip the tests that call a binding only a `parity` build has, when the wheel under test lacks it.

A test's references are its own names and attributes plus those of every function it reaches in
this directory (module-level defs, `from helper import f`, `helper.f`, and the fixtures it takes).
A reference to a parity-only name that the installed `_native` lacks puts a `skipif` marker on it.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PY_SRC = HERE.parent / "crates" / "spectramr_io" / "src" / "py"


@cache
def _parity_only() -> frozenset[str]:
    from _parity_scan import parity_only_names

    return frozenset(parity_only_names(PY_SRC)) if PY_SRC.is_dir() else frozenset()


@cache
def _module(name: str) -> dict:
    """`defs`: function name -> (direct refs, called local names); `imports`: alias -> module."""
    f = HERE / f"{name}.py"
    out = {"defs": {}, "from": {}, "mods": {}}
    if not f.exists():
        return out
    tree = ast.parse(f.read_text())
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module and (HERE / f"{n.module}.py").exists():
            out["from"].update({a.asname or a.name: (n.module, a.name) for a in n.names})
        elif isinstance(n, ast.Import):
            out["mods"].update({a.asname or a.name: a.name for a in n.names if (HERE / f"{a.name}.py").exists()})
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            ids = {x.id for x in ast.walk(n) if isinstance(x, ast.Name)} | {a.arg for a in n.args.args}
            attrs = {x.attr for x in ast.walk(n) if isinstance(x, ast.Attribute)}
            strs = {
                x.args[1].value
                for x in ast.walk(n)
                if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "getattr"
                and len(x.args) == 2 and isinstance(x.args[1], ast.Constant) and isinstance(x.args[1].value, str)
            }  # fmt: skip
            out["defs"][n.name] = (ids | attrs | strs, ids | attrs)
    return out


def refs(module: str, func: str, seen: set | None = None) -> set[str]:
    """Every name `func` of tests/`module`.py reaches, through helpers in this directory."""
    seen = set() if seen is None else seen
    if (module, func) in seen:
        return set()
    seen.add((module, func))
    m = _module(module)
    if func not in m["defs"]:
        return set()
    direct, called = m["defs"][func]
    found = set(direct)
    for c in called:
        if c in m["defs"] and c != func:
            found |= refs(module, c, seen)
        elif c in m["from"]:
            found |= refs(*m["from"][c], seen)
        elif c in m["mods"]:
            found |= {x for f in _module(m["mods"][c])["defs"] for x in refs(m["mods"][c], f, seen)}
    return found


def pytest_collection_modifyitems(config, items) -> None:
    parity = _parity_only()
    if not parity:
        return
    try:
        from spectramr_io import _native
    except ImportError:
        return
    absent = {n for n in parity if not hasattr(_native, n) and not hasattr(getattr(_native, "_masks", None), n)}
    for item in items:
        func = getattr(item, "originalname", None) or item.name
        miss = sorted(refs(Path(str(item.fspath)).stem, func) & absent)
        if miss:
            reason = f"needs a `--features parity` build ({', '.join(miss)})"
            item.add_marker(pytest.mark.skipif(True, reason=reason))
