"""Validate (or rebuild) the responsibility map.  Run from anywhere: python check_map.py [--merge]."""
import csv
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = subprocess.check_output(["git", "-C", HERE, "rev-parse", "--show-toplevel"]).decode().strip()
SCOPE = ("crates/", "python/", "profile/", "Makefile", "doctor.py", "Cargo.toml", "pyproject.toml")
EXT = (".rs", ".py", ".toml", ".sh")
RC = ["id", "area", "name", "definition", "keywords", "canonical_file", "status", "notes"]
FC = ["path", "loc", "backend", "role", "ids", "summary"]
STATUS = {"owned", "split", "duplicate"}
BACKEND = {"cpu", "cuda", "py", "shared", "build"}
ROLE = {"owner", "impl", "shim", "glue", "test-support", "build"}


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r[cols[0]]))


def fix_loc():
    for p in glob.glob(f"{HERE}/parts/*.files.csv"):
        rows = read(p)
        for r in rows:
            fp = f"{ROOT}/{r['path']}"
            if os.path.isfile(fp):
                with open(fp, "rb") as fh:
                    r["loc"] = str(sum(1 for _ in fh))
        write(p, FC, rows)


def merge():
    fix_loc()
    for kind, cols in (("responsibilities", RC), ("files", FC)):
        rows = [r for p in sorted(glob.glob(f"{HERE}/parts/*.{kind}.csv")) for r in read(p)]
        write(f"{HERE}/{kind}.csv", cols, rows)


def tracked():
    out = subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z"]).decode().split("\0")
    return {f for f in out if f.startswith(SCOPE) and (f.endswith(EXT) or f == "Makefile")}


def check():
    errs = []
    resp, files = read(f"{HERE}/responsibilities.csv"), read(f"{HERE}/files.csv")
    ids = {}
    for r in resp:
        if r["id"] in ids:
            errs.append(f"duplicate id {r['id']}")
        ids[r["id"]] = r
        if r["status"] not in STATUS:
            errs.append(f"{r['id']}: bad status {r['status']!r}")
        if not os.path.isfile(f"{ROOT}/{r['canonical_file']}"):
            errs.append(f"{r['id']}: canonical_file missing {r['canonical_file']}")
    seen = set()
    for f in files:
        p = f["path"]
        if p in seen:
            errs.append(f"{p}: two rows")
        seen.add(p)
        if f["backend"] not in BACKEND or f["role"] not in ROLE:
            errs.append(f"{p}: bad backend/role")
        fid = [x for x in f["ids"].split(";") if x]
        if not fid:
            errs.append(f"{p}: no ids")
        for i in fid:
            if i not in ids:
                errs.append(f"{p}: unknown id {i}")
        if f["role"] == "owner" and fid and ids.get(fid[0], {}).get("canonical_file") != p:
            errs.append(f"{p}: role=owner but not canonical_file of {fid[0]}")
    for r in resp:
        if r["canonical_file"] not in seen:
            errs.append(f"{r['id']}: canonical_file has no files.csv row")
    t = tracked()
    cu = [f for f in subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z", "*.cu", "*.cuh"]).decode().split("\0") if f]
    for c in cu:
        d, stem = os.path.dirname(c), os.path.splitext(os.path.basename(c))[0]
        if not any(f"{d}/{stem}{x}.rs" in seen or f"{d}/{stem}.rs" in seen for x in ("",)) and f"{d}/mod.rs" not in seen:
            errs.append(f"{c}: .cu/.cuh has no same-stem .rs row (covered through it) and no mod.rs row in its directory")
    errs += [f"{p}: tracked but unmapped" for p in sorted(t - seen)]
    errs += [f"{p}: mapped but not tracked" for p in sorted(seen - t)]
    print(f"{len(resp)} responsibilities, {len(files)} files, {len(errs)} problems")
    for e in errs[:80]:
        print(" ", e)
    return 1 if errs else 0


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
    sys.exit(check())
