"""Print the test files that import `spectramr`, directly or through another tests/ module.

spectramr_io depends on no other repository; CI runs only the tests this script does not list.
"""

import ast
import sys
from pathlib import Path


def imported(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    return names


def dependents(tests: Path) -> list[Path]:
    files = sorted(tests.rglob("*.py"))
    imports = {f: imported(f) for f in files}
    by_stem = {f.stem: f for f in files if f.parent == tests}
    bad = {f for f, names in imports.items() if any(n.split(".")[0] == "spectramr" for n in names)}
    listed = Path(__file__).with_name("spectramr_runtime_dependents.txt")
    bad |= {
        Path(line.strip())
        for line in listed.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    while True:
        grown = {
            f
            for f, names in imports.items()
            if f not in bad and any(by_stem.get(n.split(".")[0]) in bad for n in names)
        }
        if not grown:
            return sorted(bad)
        bad |= grown


if __name__ == "__main__":
    print(
        "\n".join(str(p) for p in dependents(Path(sys.argv[1] if len(sys.argv) > 1 else "tests")))
    )
