"""Print per-file facts (LOC, module doc, public items) for the responsibility map.

Usage: python extract_facts.py <repo-root> <path-prefix> [<path-prefix> ...]
Output is TSV: path, loc, module_doc, public_items. Read-only; used to draft files.csv rows.
"""
import re
import subprocess
import sys

PUB = re.compile(r"^\s*pub(?:\([a-z]+\))?\s+(?:async\s+|unsafe\s+|const\s+)*(fn|struct|enum|trait|type|const|static|mod)\s+(\w+)")
KERNEL = re.compile(r"__global__\s+(void)\s+(\w+)")
PYDEF = re.compile(r"^(?:async\s+)?(def|class)\s+(\w+)")
PYF = re.compile(r"^\s*#\[(pyfunction|pyclass)")
MAX_ITEMS = 14


def facts(root, path):
    text = open(f"{root}/{path}", encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    doc, items, pynext = [], [], False
    for n, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("//!"):
            doc.append(s[3:].strip())
        elif path.endswith(".py") and not doc and s.startswith('"""'):
            doc.append(s.strip('"').strip())
        if PYF.match(ln):
            pynext = True
        elif path.endswith((".cu", ".cuh")) and len(doc) == n and s.startswith("//"):
            doc.append(s[2:].strip())
        m = PUB.match(ln) if path.endswith(".rs") else PYDEF.match(ln)
        m = m or (KERNEL.search(ln) if path.endswith((".cu", ".cuh")) else None)
        if (m and not ln.startswith(" ")) or (m and path.endswith(".rs")):
            tag = "py:" if pynext else ""
            items.append(f"{tag}{m.group(1)} {m.group(2)}")
            pynext = False
    d = " ".join(x for x in doc if x)[:220]
    return len(lines), d, "; ".join(items[:MAX_ITEMS]) + (f"; +{len(items) - MAX_ITEMS}" if len(items) > MAX_ITEMS else "")


def main():
    root, prefixes = sys.argv[1], sys.argv[2:]
    files = subprocess.check_output(["git", "-C", root, "ls-files", "-z", *prefixes]).decode().split("\0")
    for p in sorted(f for f in files if f.endswith((".rs", ".cu", ".cuh", ".py", ".toml", ".sh"))):
        loc, doc, items = facts(root, p)
        print(f"{p}\t{loc}\t{doc}\t{items}")


if __name__ == "__main__":
    main()
