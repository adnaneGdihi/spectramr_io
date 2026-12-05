"""Coverage matrix of the data layer: which offered feature runs on which implementation.

A static scan of the source tree (no ``spectramr`` import, so it runs in seconds on any node).
It answers, per feature: does a Rust kernel exist, does production reach it, and what still
runs through torchio, SimpleITK, NumPy or a Python loop. The "host signals" column counts
``.numpy()``, ``deepcopy``, ``.item()`` and SimpleITK/scipy uses per file: evidence for where
to time first, not a measurement. Run: ``make -C native coverage``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "spectramr"
DATA = SRC / "data"
SAMPLING = SRC / "infrastructure" / "physics" / "sampling"
DEGRADATIONS = SRC / "infrastructure" / "physics" / "degradations"
NATIVE_PY = ROOT / "native" / "crates" / "spectramr_native" / "src" / "py"
FUNNEL = ROOT / "tests" / "architecture" / "_data_io_funnel_baseline.json"
OUT = Path(__file__).resolve().parent / "results" / "coverage.md"

HOST_SIGNALS = {
    "numpy()": r"\.numpy\(",
    "deepcopy": r"\bdeepcopy\(",
    "item()": r"\.item\(",
    "sitk": r"\bsitk\b|SimpleITK",
    "scipy": r"\bscipy\b",
    "np.": r"\bnp\.(pad|percentile|stack|concatenate|cumsum)\(",
}


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def rel(path: Path) -> str:
    return str(path.relative_to(SRC))


def table(header: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    head = list(header)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def host_signals(source: str) -> str:
    hits = {name: len(re.findall(rx, source)) for name, rx in HOST_SIGNALS.items()}
    return ", ".join(f"{k} {v}" for k, v in hits.items() if v) or "-"


def class_names(path: Path, suffix: str = "") -> list[tuple[str, ast.ClassDef]]:
    tree = ast.parse(text(path))
    return [
        (n.name, n)
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name.endswith(suffix)
    ]


def segment(path: Path, node: ast.AST) -> str:
    return ast.get_source_segment(text(path), node) or ""


def readers() -> str:
    native = dict(
        re.findall(r'"(\w+)": NativeFormat\(\w+, "([\w-]+)"', text(DATA / "readers" / "native.py"))
    )
    native_only = set(
        re.findall(r'_native_only\("(\w+)"\)', text(DATA / "readers" / "native_only.py"))
    )
    registered = set()
    for path in py_files(DATA / "readers"):
        registered |= set(re.findall(r'register_reader\(\s*"(\w+)"', text(path)))
    routed: Counter[str] = Counter()
    for path in py_files(SRC):
        for marks in re.findall(r"@routes_through_read\(([^)]*)\)", text(path)):
            routed.update(re.findall(r'"(\w+)"', marks))
    rows = []
    for name in sorted(registered | set(native)):
        python = "raises (native only)" if name in native_only else "library"
        reach = f"{routed[name]} route mark(s)" if routed[name] else "**no production caller**"
        rows.append((name, python, native.get(name, "**no Rust reader**"), reach))
    return table(
        ("format", "python backend", "Rust reader (equivalence)", "production reach"), rows
    )


def direct_opens() -> str:
    baseline: dict[str, dict[str, int]] = json.loads(text(FUNNEL))
    calls: Counter[str] = Counter()
    files: Counter[str] = Counter()
    for counts in baseline.values():
        for call, n in counts.items():
            calls[call] += n
            files[call] += 1
    rows = [(call, n, files[call]) for call, n in calls.most_common()]
    rows.append(("**total**", sum(calls.values()), len(baseline)))
    return table(("direct open (bypasses readers.read)", "sites", "files"), rows)


def io_strategies() -> str:
    path = DATA / "io_strategies.py"
    rows = []
    for name, node in class_names(path, "Strategy"):
        body = segment(path, node)
        marks = re.findall(r"@routes_through_read\(([^)]*)\)", body)
        routed = ", ".join(re.findall(r'"(\w+)"', " ".join(marks))) or "**direct library call**"
        libs = sorted(set(re.findall(r"\b(h5py|nib|pydicom|sitk|loadmat|struct)\b", body)))
        rows.append((name, f"{path.name}:{node.lineno}", routed, ", ".join(libs) or "-"))
    return table(("IO strategy", "where", "routed through readers.read", "libraries named"), rows)


def torchio_surface() -> str:
    refs: Counter[str] = Counter()
    files: Counter[str] = Counter()
    for path in py_files(SRC):
        if DATA / "volumes" in path.parents:
            continue
        found = re.findall(r"\btio\.([A-Za-z_]+)", text(path))
        refs.update(found)
        files.update(set(found))
    exported = set(re.findall(r'"(\w+)"', text(DATA / "volumes" / "__init__.py")))
    modules = {p.stem for p in (DATA / "volumes").glob("*.py")}
    rows = []
    for name, n in refs.most_common():
        if name.startswith("__"):
            continue
        here = "yes" if name in exported or name in modules else "**missing**"
        rows.append((f"tio.{name}", n, files[name], here))
    return table(("torchio name", "refs", "files", "in data/volumes"), rows)


def volumes_kernels() -> str:
    rows = []
    for path in sorted((DATA / "volumes").glob("*.py")):
        source = text(path)
        names = [n for n, _ in class_names(path)]
        if names:
            rows.append((path.name, ", ".join(names), host_signals(source)))
    return table(("data/volumes module", "classes", "host signals"), rows)


def transforms() -> str:
    rows = []
    for path in py_files(DATA / "transforms") + py_files(DATA / "builders"):
        source = text(path)
        bases = re.findall(
            r"class (\w+)\((?:tio\.(?:transforms\.)?\w*Transform|\w*Transform\w*)\)", source
        )
        registered = re.findall(r'@register_transform\(\s*"(\w+)"', source)
        if bases or registered:
            rows.append((rel(path), len(bases), ", ".join(registered) or "-", host_signals(source)))
    rows.sort(key=lambda r: (r[3] == "-", r[0]))
    return table(("file", "transform classes", "registered names", "host signals"), rows)


def normalization() -> str:
    """Every site that normalizes outside the chain owner (a second decider is a defect, rule 17)."""
    calls = r"\b(normalize_tensor|normalize_percentile|normalize_zscore|normalize_minmax|_normalize_to_unit)\("
    owner = DATA / "transforms" / "normalization.py"
    rows = []
    for path in py_files(SRC):
        n = len(re.findall(calls, text(path)))
        if n and path != owner:
            rows.append((rel(path), n))
    kinds = re.findall(
        r'^\s+(\w+) = "(\w+)"',
        segment(owner, dict(class_names(owner))["NormalizationStrategy"]),
        re.M,
    )
    head = "Normalization types offered: " + ", ".join(v for _, v in kinds) + "\n\n"
    return head + table(("normalize call outside normalization.py", "calls"), sorted(rows))


def masks() -> str:
    rows = []
    for path in py_files(SAMPLING):
        source = text(path)
        if path.name == "__init__.py":
            continue
        native = "yes" if "poisson_backend" in source or "native_extension" in source else "-"
        loops = len(re.findall(r"^\s+(for|while) ", source, re.M))
        rows.append((str(path.relative_to(SAMPLING)), loops, native, host_signals(source)))
    return table(("mask / sampling module", "python loops", "native path", "host signals"), rows)


def degradations() -> str:
    """The Sim2Rank axes: registered names per family, and the host-side signals of each kernel package."""
    order = text(DEGRADATIONS / "registry.py").split("_ORDER: tuple[str, ...] = (")[1]
    names = re.findall(r'"(\w+)"', order.split("\n)")[0])
    rows = []
    for package in ("slice2d", "volume", "catalogue", "blocks"):
        source = "\n".join(text(p) for p in py_files(DEGRADATIONS / package))
        loops = len(re.findall(r"^\s+(for|while) ", source, re.M))
        files = len(py_files(DEGRADATIONS / package))
        rows.append((f"degradations/{package}", files, loops, host_signals(source)))
    bridges = sorted(rel(p) for p in py_files(DATA) if "physics.degradations" in text(p))
    return (
        f"{len(names)} registered degradation names; no Rust kernel; one entry point "
        f"`apply_degradation`. Loader transforms that call the package: {', '.join(bridges)}.\n"
        "Per-axis times: `make -C native profile-degradation_sweep`.\n\n"
        + table(("kernel package", "files", "python loops", "host signals"), rows)
    )


def collate_and_samplers() -> str:
    path = DATA / "collation" / "strategies.py"
    rows = []
    for name, node in class_names(path, "CollateStrategy"):
        body = segment(path, node)
        rows.append(
            (name, f"strategies.py:{node.lineno}", body.count("torch.stack"), body.count("for "))
        )
    out = table(("collate strategy", "where", "torch.stack sites", "python loops"), rows)
    modes = text(SRC / "config" / "schemas" / "data" / "modes.py")
    sampler_types = re.findall(r'"(\w+)"', modes.split("SamplerType = Literal[")[1].split("]")[0])
    return out + "\n\nSampler types the schema offers: " + ", ".join(sampler_types)


def native_exports() -> str:
    """Every Python-visible Rust function and whether ``src/`` or the readers facade names it."""
    exported: dict[str, str] = {}
    for path in sorted(NATIVE_PY.glob("*.rs")):
        for name in re.findall(r"wrap_pyfunction!\((\w+),", text(path)):
            exported[name] = path.name
    # Only files that hold the extension can call it; `torch.set_num_threads` is not a caller.
    holders = [s for s in map(text, py_files(SRC)) if re.search(r"native_extension|native\(\)", s)]
    corpus = "\n".join(holders)
    rows = []
    for name, home in sorted(exported.items()):
        used = bool(re.search(rf"(?<!torch)\.{name}\b", corpus))
        rows.append((name, f"py/{home}", "yes" if used else "**unwired**"))
    wired = sum(1 for r in rows if r[2] == "yes")
    return f"{wired} of {len(rows)} exported functions are named under src/.\n\n" + table(
        ("Rust export", "binding", "named in src/"), rows
    )


def selectors() -> str:
    names = text(SRC / "core" / "env_names.py")
    rows = []
    for var in sorted(set(re.findall(r"\b(SPECTRAMR_\w*BACKEND)\b", names))):
        default = "?"
        for path in py_files(SRC):
            source = text(path)
            if var in source and (
                m := re.search(r'^_?DEFAULT\w* *(?::[^=]+)?= *"(\w+)"', source, re.M)
            ):
                default = m.group(1)
                break
        rows.append((var, default))
    kernels = text(SRC / "data" / "kernels.py")
    for op, first in re.findall(r'^    "(\w+)": \{\n        "(\w+)":', kernels, re.M):
        rows.append((f"SPECTRAMR_KERNELS {op}", first))
    return table(("selector", "default"), rows)


SECTIONS = {
    "Readers": readers,
    "Direct file opens still outside the facade": direct_opens,
    "IO strategies": io_strategies,
    "torchio surface in use": torchio_surface,
    "torchio replacements (data/volumes)": volumes_kernels,
    "Transforms": transforms,
    "Normalization deciders": normalization,
    "Masks and sampling patterns": masks,
    "Degradations (Sim2Rank axes)": degradations,
    "Collation and samplers": collate_and_samplers,
    "Rust exports": native_exports,
    "Backend selectors": selectors,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=sorted(SECTIONS), help="print one section only")
    args = parser.parse_args()
    chosen = {args.section: SECTIONS[args.section]} if args.section else SECTIONS
    report = "\n\n".join(f"## {title}\n\n{build()}" for title, build in chosen.items())
    print(report)
    if not args.section:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
