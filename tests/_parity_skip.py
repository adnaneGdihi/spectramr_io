"""Skip the tests that call a binding only a `parity` build has, when the wheel under test lacks it.

A test's references are its own names and attributes plus those of every function it reaches in
this directory (module-level defs, `from helper import f`, `helper.f`, and the fixtures it takes).
A reference to a parity-only name that the installed `_native` lacks puts a `skipif` marker on it.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

import pytest

HERE = Path(__file__).parent
WORD = re.compile(r"[A-Za-z_]\w+")
PY_SRC = HERE.parent / "crates" / "spectramr_io" / "src" / "py"


@cache
def _parity_only() -> frozenset[str]:
    from _parity_scan import parity_only_names

    return frozenset(parity_only_names(PY_SRC)) if PY_SRC.is_dir() else frozenset()


def _strings(fn: ast.AST) -> set[str]:
    """Names a function spells in a string it executes: getattr, parametrize values, embedded code."""
    found: set[str] = set()
    for x in ast.walk(fn):
        if not isinstance(x, ast.Call):
            continue
        if isinstance(x.func, ast.Name) and x.func.id == "getattr" and len(x.args) == 2:
            found |= {
                w
                for c in ast.walk(x.args[1])
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
                for w in WORD.findall(c.value)
            }
        elif isinstance(x.func, ast.Attribute) and x.func.attr == "parametrize":
            found |= {
                w
                for c in ast.walk(x)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
                for w in WORD.findall(c.value)
            }
    for c in ast.walk(fn):
        if (
            isinstance(c, ast.Constant)
            and isinstance(c.value, str)
            and ("\n" in c.value or "import " in c.value)
        ):
            found |= set(WORD.findall(c.value))  # source handed to a subprocess
    return found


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
            out["mods"].update(
                {a.asname or a.name: a.name for a in n.names if (HERE / f"{a.name}.py").exists()}
            )
    # Functions, methods and module-level values (tables of lambdas, parametrize lists) alike.
    nodes = [(n.name, n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    for n in tree.body:
        targets = (
            n.targets
            if isinstance(n, ast.Assign)
            else [n.target]
            if isinstance(n, ast.AnnAssign)
            else []
        )
        nodes += [(t.id, n) for t in targets if isinstance(t, ast.Name)]
    for name, n in nodes:
        ids = {x.id for x in ast.walk(n) if isinstance(x, ast.Name)} | {
            a.arg for a in ast.walk(n) if isinstance(a, ast.arg)
        }
        attrs = {x.attr for x in ast.walk(n) if isinstance(x, ast.Attribute)}
        out_strs = _strings(n)
        d, c = out["defs"].get(name, (set(), set()))
        out["defs"][name] = (d | ids | attrs | out_strs, c | ids | attrs)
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


def _absent() -> set[str]:
    parity = _parity_only()
    if not parity:
        return set()
    try:
        from spectramr_io import _native
    except ImportError:
        return set()
    return {
        n
        for n in parity
        if not hasattr(_native, n) and not hasattr(getattr(_native, "_masks", None), n)
    }


def _reason(names) -> str:
    return f"needs a `--features parity` build ({', '.join(sorted(names))})"


def pytest_collection_modifyitems(config, items) -> None:
    absent = _absent()
    for item in items:
        func = getattr(item, "originalname", None) or item.name
        miss = refs(Path(str(item.fspath)).stem, func) & absent
        if miss:
            item.add_marker(pytest.mark.skipif(True, reason=_reason(miss)))


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """A module that touches an absent parity name at import cannot be marked per test: skip it."""
    outcome = yield
    report = outcome.get_result()
    if report.outcome != "failed" or not isinstance(collector, pytest.Module):
        return
    lines = [x for x in str(report.longrepr).splitlines() if re.match(r"E\s+AttributeError", x)]
    miss = {n for n in _absent() if any(re.search(rf"\b{n}\b", x) for x in lines)}
    if miss:
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, f"Skipped: {_reason(miss)}")
