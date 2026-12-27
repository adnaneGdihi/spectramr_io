"""Every matrix product of a module that uses torch runs under ``dispatch.exact_products``.

A training may set ``torch.backends.cuda.matmul.allow_tf32``; from Ampere on, a float32 or
complex64 product then keeps about three digits, without a word. A product outside of a
``with exact_products(...)`` block, or of what ``exactly(...)`` is given, is listed in ``exact_products_allowlist.txt`` with how many the
function has and why: they are in double precision or NumPy, or the module still has to be judged.
The dtype is not visible in the source, so ``test_exact_products.py`` looks at the running code.
What a later backward pass multiplies runs outside of the block, but for the products of ``exactly``.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
import spectramr_io

PKG = Path(spectramr_io.__file__).parent
ALLOWLIST = Path(__file__).parent / "exact_products_allowlist.txt"
PRODUCTS = {
    "einsum",
    "matmul",
    "mm",
    "bmm",
    "addmm",
    "addbmm",
    "baddbmm",
    "tensordot",
    "chain_matmul",
}


def _name(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


def _guards(node: ast.With) -> bool:
    calls = [i.context_expr for i in node.items if isinstance(i.context_expr, ast.Call)]
    return "exact_products" in map(_name, calls)


def _numpy(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and getattr(call.func.value, "id", "") in (
        "np",
        "numpy",
    )


def _is_product(node: ast.AST) -> bool:
    if isinstance(node, (ast.BinOp, ast.AugAssign)):
        return isinstance(node.op, ast.MatMult)
    if not isinstance(node, ast.Call) or _numpy(node):
        return False
    return _name(node).rstrip("_") in PRODUCTS


def products(source: str) -> list[tuple[str, int, int, bool]]:
    """``(function, first line, last line, guarded)`` of the products in ``source``."""
    out: list[tuple[str, int, int, bool]] = []

    def walk(node: ast.AST, where: str, guarded: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            where, guarded = f"{where}.{node.name}".lstrip("."), False  # the body runs later
        elif isinstance(node, ast.Lambda):
            guarded = False
        elif isinstance(node, ast.With) and _guards(node):
            guarded = True
        if _is_product(node):
            out.append((where or "<module>", node.lineno, node.end_lineno or node.lineno, guarded))
        if (
            isinstance(node, ast.Call)
            and _name(node) == "exactly"
            and isinstance(node.args[0], ast.Lambda)
        ):
            walk(node.args[0].body, where, True)
            node = ast.Tuple(node.args[1:], ast.Load())
        for child in ast.iter_child_nodes(node):
            walk(child, where, guarded)

    walk(ast.parse(source), "", False)
    return out


def unguarded(root: Path) -> dict[str, list[int]]:
    """The lines of the products without a guard, by ``module.py::function``."""
    out: dict[str, list[int]] = {}
    for path in sorted(root.rglob("*.py")):
        source = path.read_text()
        if "import torch" not in source:
            continue
        for where, line, _, guarded in products(source):
            if not guarded:
                out.setdefault(f"{path.relative_to(root).as_posix()}::{where}", []).append(line)
    return out


def read_allowlist(text: str) -> dict[str, tuple[int, str]]:
    out = {}
    for row in text.splitlines():
        if row.strip() and not row.startswith("#"):
            name, count, why = row.split(None, 2)
            out[name] = (int(count), why.strip())
    return out


def problems(root: Path, allow: dict[str, tuple[int, str]]) -> list[str]:
    found, bad = unguarded(root), []
    for name in sorted(found.keys() | allow.keys()):
        lines, (count, _) = found.get(name, []), allow.get(name, (0, ""))
        if len(lines) > count:
            bad.append(
                f"{name}: {len(lines)} products without exact_products, {count} listed (lines {lines})"
            )
        elif len(lines) < count:
            bad.append(
                f"{name}: {count} products listed, {len(lines)} left; lower or delete the entry"
            )
    return bad


def test_every_product_is_guarded_or_listed():
    allow = read_allowlist(ALLOWLIST.read_text())
    assert not problems(PKG, allow)
    assert len({k.split("::")[0] for k in allow}) > 10  # the scan sees the package


HEAD = "import torch\nfrom spectramr_io.dispatch import exact_products\n"


@pytest.mark.parametrize(
    "line",
    [
        "a @ b",
        "torch.einsum('ij,jk->ik', a, b)",
        "torch.bmm(a, b)",
        "a.matmul(b)",
        "torch.addmm(a, a, b)",
        "torch.stack([x @ b for x in a])",
    ],
)
def test_a_planted_product_is_found(tmp_path, line):
    guarded = f"{HEAD}def f(a, b):\n    with exact_products(a):\n        return {line}\n"
    (tmp_path / "planted.py").write_text(guarded)
    assert not problems(tmp_path, {})
    (tmp_path / "planted.py").write_text(f"{HEAD}def f(a, b):\n    return {line}\n")
    assert len(problems(tmp_path, {})) == 1
    assert not problems(tmp_path, {"planted.py::f": (1, "float64")})


def test_a_second_product_a_late_body_and_a_stale_entry_are_found(tmp_path):
    more = f"{HEAD}def f(a, b):\n    c = a @ b\n    c @= b\n    return c\n"
    (tmp_path / "planted.py").write_text(more)
    assert "2 products" in problems(tmp_path, {"planted.py::f": (1, "float64")})[0]
    late = f"{HEAD}def f(a, b):\n    with exact_products(a):\n        return lambda: a @ b\n"
    (tmp_path / "planted.py").write_text(late)
    assert len(problems(tmp_path, {})) == 1
    given = f"{HEAD}def f(a, b):\n    return exactly(lambda x: x @ b, a @ b)\n"
    (tmp_path / "planted.py").write_text(
        given
    )  # its own product is guarded, that of its argument not
    assert "1 products" in problems(tmp_path, {})[0]
    (tmp_path / "planted.py").write_text(HEAD)
    assert "lower or delete" in problems(tmp_path, {"planted.py::f": (1, "float64")})[0]


def test_numpy_and_double_guards_are_not_counted_twice():
    source = (
        "import torch\nnp.einsum('i,i', a, b)\nwith dispatch.exact_products(a):\n    a @ b @ c\n"
    )
    assert Counter(p[3] for p in products(source)) == {True: 2}
