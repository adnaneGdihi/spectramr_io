"""Record ``masks_outside_digest.json``: sha256 digests of every mask builder outside ``masks/``.

Two steps, both against the tree whose behaviour is being pinned (M2 of the masks SSOT must
reproduce every digest bitwise)::

    MASKS_OUTSIDE_RECORD=/tmp/rust_cases.tsv \
        cargo test --release --features parity --test masks_outside_digest   # the Rust-only builders
    PYTHONPATH=<built wheel>:tests python tests/goldens/gen_masks_outside_digest.py \
        --rust-record /tmp/rust_cases.tsv --base-sha <sha>                   # + the Python-reachable ones

The ``rust`` section holds what only Rust can reach (``mask_gen``, ``LoaderMask``, the ``meta_task``
schedule, ``rep_draw``); the ``python`` section holds the degradations' inline ACS bands, spoke cover
and Poisson masks, read back through ``_masks_outside.py``. Entries are one line each
(``"id": "value",``) because ``masks_outside_digest.rs`` reads the ``rust`` section line by line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import _masks_outside as mo  # noqa: E402
import spectramr_io as native  # noqa: E402


def section(name: str, cases: dict[str, str]) -> str:
    for k, v in cases.items():
        assert '"' not in k + v and "\\" not in k + v, (k, v)
    body = ",\n".join(f'    "{k}": "{v}"' for k, v in cases.items())
    return f'  "{name}": {{\n{body}\n  }}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-record", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "masks_outside_digest.json")
    ap.add_argument("--base-sha", default="unknown")
    args = ap.parse_args()
    rust = dict(line.split("\t", 1) for line in args.rust_record.read_text().splitlines() if line)
    python = mo.python_cases(native)
    head = {
        "format": mo.GOLDEN_FORMAT,
        "recorded_from": args.base_sha,
        "covered_elsewhere": mo.COVERED_ELSEWHERE,
    }
    parts = [f'  "{k}": {json.dumps(v)}' for k, v in head.items()]
    text = "{\n" + ",\n".join([*parts, section("rust", rust), section("python", python)]) + "\n}\n"
    json.loads(text)
    args.out.write_text(text)
    print(f"{args.out}: {len(rust)} rust cases, {len(python)} python cases")


if __name__ == "__main__":
    main()
