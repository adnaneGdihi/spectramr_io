"""Which `_native` bindings only a `parity` build registers, and which shipped Python calls them.

The Rust side is read from the sources (a registration under `#[cfg(feature = "parity")]`, a
`register_parity` module, a parity-gated `mod`); the Python side from the AST, so a call spelled
`_native.X`, `_masks().X`, `getattr(_native, "X")`, `_require("X")` or `from ..._native import X` is
found wherever it sits. `hasattr` / three-argument `getattr` probe and are not calls.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

FN = re.compile(r"wrap_pyfunction!\((\w+)")
CLS = re.compile(r"add_class::<(\w+)>")
REG = re.compile(r"(\w+)::register\(")
PYNAME = re.compile(r'name\s*=\s*"(\w+)"')
ITEM = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct)\s+(\w+)")
PARITY = '#[cfg(feature = "parity")]'
NATIVE_ROOTS = {"_native", "native", "_masks"}


def _text(py: Path, mod: str) -> str:
    f = py / f"{mod}.rs"
    if f.exists():
        return f.read_text()
    return "\n".join(p.read_text() for p in sorted((py / mod).rglob("*.rs")))


def _aliases(text: str) -> dict[str, str]:
    """Rust item name -> Python name, from `#[pyo3(name = "...")]` / `#[pyclass(name = "...")]`."""
    out: dict[str, str] = {}
    pending = None
    for line in text.splitlines():
        s = line.strip()
        m = PYNAME.search(s) if s.startswith("#[py") else None
        if m:
            pending = m.group(1)
        d = ITEM.match(s)
        if d:
            if pending:
                out[d.group(1)] = pending
            pending = None
    return out


def _names(text: str, aliases: dict[str, str] | None = None) -> set[str]:
    alias = _aliases(text) if aliases is None else aliases
    return {alias.get(n, n) for n in FN.findall(text) + CLS.findall(text)}


def _gated_text(text: str) -> str:
    """The lines a `#[cfg(feature = "parity")]` covers: the next line, or the `{ ... }` block after it."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if lines[i].strip() != PARITY:
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith("#["):
            out.append(lines[j])
            j += 1
        if j < len(lines) and lines[j].strip() == "{":
            depth = 0
            while j < len(lines):
                depth += lines[j].count("{") - lines[j].count("}")
                out.append(lines[j])
                j += 1
                if depth == 0:
                    break
        elif j < len(lines):
            out.append(lines[j])
            j += 1
        i = j
    return "\n".join(out)


def _gated_registers(mod_rs: str) -> set[str]:
    """Modules whose `::register(` call a mod file makes only under `parity`."""
    lines = mod_rs.splitlines()
    gated: set[str] = set()
    parity_fn = re.search(r"fn register_parity\(.*?\n\}", mod_rs, re.S)
    if parity_fn:
        gated |= set(REG.findall(parity_fn.group(0)))
    i = 0
    while i < len(lines):
        if lines[i].strip() == PARITY:
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if nxt == "{":
                depth, j = 0, i + 1
                while j < len(lines):
                    depth += lines[j].count("{") - lines[j].count("}")
                    gated |= set(REG.findall(lines[j]))
                    if depth == 0:
                        break
                    j += 1
            else:
                gated |= set(REG.findall(nxt))
        i += 1
    return gated


def parity_only_names(py: Path) -> set[str]:
    """Bindings only a `parity` build registers: gated registrations, gated lines, gated modules."""
    names: set[str] = set()
    for mod_rs in py.rglob("mod.rs"):
        base = mod_rs.parent
        for mod in _gated_registers(mod_rs.read_text()):
            text = _text(base, mod)
            names |= _names(text, _aliases(text))
    for f in py.rglob("*.rs"):
        text = f.read_text()
        names |= _names(_gated_text(text), _aliases(text))
    return names


def _root(node: ast.AST) -> bool:
    """Whether `node` is the `_native` module, its `_masks` namespace or a `_masks()` call."""
    if isinstance(node, ast.Name):
        return node.id in NATIVE_ROOTS
    if isinstance(node, ast.Attribute):
        return node.attr == "_masks" and _root(node.value)
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Name) and node.func.id == "_masks"
    return False


def _const(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def native_calls(source: str) -> set[str]:
    """Names `source` resolves on `_native` / `_masks` without a probe or a default."""
    found: set[str] = set()
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Attribute) and _root(n.value):
            found.add(n.attr)
        elif isinstance(n, ast.ImportFrom) and (n.module or "").endswith("_native"):
            found |= {a.name for a in n.names}
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "getattr" and len(n.args) == 2 and _root(n.args[0]):
                found |= {c for c in [_const(n.args[1])] if c}
            elif n.func.id == "_require" and n.args:
                found |= {c for c in [_const(n.args[0])] if c}
    return found


def violations(root: Path, parity_only: set[str]) -> list[str]:
    """`file: name` for each parity-only binding a Python file under `root` calls."""
    out = []
    for f in sorted(root.rglob("*.py")):
        out += [
            f"{f.relative_to(root)}: {n}" for n in sorted(native_calls(f.read_text()) & parity_only)
        ]
    return out
