"""Command line of manifest v1: ``python -m spectramr_io.manifest build ROOT PROFILE --out FILE``.

A thin driver over the crate: every rule (scan, schema, refusals) lives in ``spectramr_io``.
``build-all`` writes one manifest per profile and a JSON report of what was written, refused
or skipped, with the reason; it exits 1 when a scan errored. ``read FILE`` validates a manifest strictly and prints its digests; ``profiles`` lists the
dataset kinds ``build`` accepts. ``from-files`` and ``from-pairs`` build a manifest from a JSON list
of record rows (an inference file list, or input/target pairs) instead of a scan.
"""

from __future__ import annotations

import argparse
import json
import sys

import spectramr_io as io


def from_files(root, profile, rows, out=None, **kw):
    """A manifest of the files ``rows`` name (dicts of record columns); see ``manifest_from_files``."""
    return io.manifest_from_files(str(root), profile, rows, out=out and str(out), **kw)


def from_pairs(root, profile, rows, out=None, **kw):
    """A manifest of input/target pair ``rows``; see ``manifest_from_pairs``."""
    return io.manifest_from_pairs(str(root), profile, rows, out=out and str(out), **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spectramr_io.manifest", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="scan ROOT as dataset kind PROFILE and write a manifest")
    b.add_argument("root")
    b.add_argument("profile")
    b.add_argument("--out", required=True)
    b.add_argument(
        "--relocatable",
        action="store_true",
        help='write data_root "" (paths resolve beside the file)',
    )
    r = sub.add_parser("read", help="validate a manifest strictly and print its digests")
    r.add_argument("path")
    a = sub.add_parser(
        "build-all", help="one manifest per dataset profile under a databases directory"
    )
    a.add_argument("--databases", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--report", required=True, help="JSON report of written, refused and skipped")
    a.add_argument("--relocatable", action="store_true")
    for name, what in (("from-files", "a file list"), ("from-pairs", "input/target pairs")):
        f = sub.add_parser(name, help=f"write a manifest of {what} from a JSON list of rows")
        f.add_argument("root")
        f.add_argument("profile")
        f.add_argument("rows", help="JSON file: a list of record objects")
        f.add_argument("--out", required=True)
        f.add_argument("--relocatable", action="store_true")
    sub.add_parser("profiles", help="list the dataset kinds build accepts")
    args = ap.parse_args(argv)
    if args.cmd == "profiles":
        print("\n".join(io.manifest_profiles()))
        return 0
    if args.cmd == "build-all":
        rows = io.manifest_build_all(args.databases, args.out, relocatable=args.relocatable)
        with open(args.report, "w") as f:
            json.dump(rows, f, indent=1)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print(
            json.dumps(
                {"datasets": len(rows), **counts, "records": sum(r["records"] for r in rows)}
            )
        )
        return 1 if counts.get("error") else 0
    if args.cmd in ("from-files", "from-pairs"):
        with open(args.rows) as f:
            rows = json.load(f)
        make = from_files if args.cmd == "from-files" else from_pairs
        m = make(args.root, args.profile, rows, out=args.out, relocatable=args.relocatable)
    elif args.cmd == "build":
        m = io.manifest_build(args.root, args.profile, out=args.out, relocatable=args.relocatable)
    else:
        m = io.manifest_read(args.path, with_records=False)
    g = m["generated"]
    print(
        json.dumps(
            {
                "records": m["n_records"],
                "manifest_digest": m.get("manifest_digest"),
                "tree_digest": g["tree_digest"],
                "records_digest": g["records_digest"],
                "data_root": m["data_root"],
                "created_utc": g["created_utc"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
