"""Command line of manifest v1: ``python -m spectramr_io.manifest build ROOT PROFILE --out FILE``.

A thin driver over the crate: every rule (scan, schema, refusals) lives in ``spectramr_io``.
``read FILE`` validates a manifest strictly and prints its digests; ``profiles`` lists the
dataset kinds ``build`` accepts.
"""

from __future__ import annotations

import argparse
import json
import sys

import spectramr_io as io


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
    sub.add_parser("profiles", help="list the dataset kinds build accepts")
    args = ap.parse_args(argv)
    if args.cmd == "profiles":
        print("\n".join(io.manifest_profiles()))
        return 0
    if args.cmd == "build":
        m = io.manifest_build(args.root, args.profile, out=args.out, relocatable=args.relocatable)
    else:
        m = io.manifest_read(args.path)
    keys = ("manifest_sha256", "tree_sha256", "records_sha256", "data_root", "created_utc")
    print(json.dumps({"records": len(m["records"]), **{k: m[k] for k in keys if k in m}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
