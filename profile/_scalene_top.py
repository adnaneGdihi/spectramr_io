"""Rank the functions of a raw Scalene profile by CPU time, split Python / native / system.

    python native/profile/_scalene_top.py native/profile/results/scalene/<name>.json [N]

``threading.py`` is dropped and the rest re-normalised: it reported a constant ~75% in every
scenario here (idle helper threads, not work), which would otherwise bury the real rows.
"native" is time inside compiled code called from Python (torch/numpy/h5py/zlib), the part a
vectorised op or Rust can replace; "python" is interpreter time, which a Rust loader removes.
"""

import json
import sys
from pathlib import Path

SKIP = ("threading.py",)


def rows(profile: dict) -> list[dict]:
    out = []
    for name, f in profile["files"].items():
        if name.endswith(SKIP):
            continue
        for fn in f["functions"]:
            py, nat, sys_ = (
                fn[k] for k in ("n_cpu_percent_python", "n_cpu_percent_c", "n_sys_percent")
            )
            if py + nat + sys_ > 0:
                out.append(
                    {
                        "where": f"{Path(name).name}:{fn['lineno']}",
                        "fn": fn["line"],
                        "py": py,
                        "nat": nat,
                        "sys": sys_,
                    }
                )
    return out


def main() -> None:
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    items = rows(json.loads(Path(sys.argv[1]).read_text()))
    total = sum(r["py"] + r["nat"] + r["sys"] for r in items) or 1.0
    print(
        f"{'share%':>7} {'py%':>6} {'nat%':>6} {'sys%':>6}  function   (shares of non-thread time)"
    )
    for r in sorted(items, key=lambda r: r["py"] + r["nat"] + r["sys"], reverse=True)[:top_n]:
        s = lambda v: 100 * v / total  # noqa: E731
        print(
            f"{s(r['py'] + r['nat'] + r['sys']):7.1f} {s(r['py']):6.1f} {s(r['nat']):6.1f} {s(r['sys']):6.1f}  {r['fn'].strip()} ({r['where']})"
        )


if __name__ == "__main__":
    main()
