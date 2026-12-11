"""Census of every native stage and kernel: ms/op, items/s and GB/s at several thread counts.

The stage half is driven by the crate's own table (``plane_stage_census``: one row per entry of
``stage_kinds::STAGES``), the kernel half by ``degrade_table()`` and the exported kernel families
(``_census_kernels``). A case that cannot be timed prints its reason; coverage is timed cases over
listed cases. Each thread count runs in its own process with ``RAYON_NUM_THREADS`` set, so the
scoped-thread kernels and the stages agree on the count. Output: one ``ROW {json}`` line per
(case, shape, threads), then a table ranked by the single-thread median::

    python profile/stage_census.py --threads 1,4,8 --reps 7 --md CENSUS.md
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from _census_fixtures import FIXTURES


def _stage_rows(threads: int, warmup: int, reps: int, only: list[str] | None) -> list[dict]:
    import spectramr_io as nat

    nat.set_quantile_rank_rule(True)  # the rule the gan_mri bootstrap sets for torch <= 2.13
    _shapes, names = nat.plane_stage_census_rows()
    rows = nat.plane_stage_census(FIXTURES, threads=threads, warmup=warmup, reps=reps, only=only)
    stale = sorted(set(FIXTURES) - set(names))
    for k in stale:
        print(f"WARN fixture for {k!r} names no table row", file=sys.stderr)
    for r in rows:
        r.update(family="stage", case=r.pop("kind"))
    return rows


def _kernel_rows(threads: int, warmup: int, reps: int) -> list[dict]:
    from _census_kernels import cases

    rows = []
    for family, name, setup in cases():
        row = {"family": family, "case": name, "shape": "-"}
        try:
            call, nbytes = setup(threads)
            for _ in range(warmup):
                call()
            times = []
            for _ in range(max(reps, 1)):
                t = time.perf_counter()
                call()
                times.append(time.perf_counter() - t)
            times.sort()
            q = lambda p: times[round((len(times) - 1) * p)]  # noqa: E731
            row.update(ms=1e3 * q(0.5), min_ms=1e3 * times[0], iqr_ms=1e3 * (q(0.75) - q(0.25)))
            row.update(bytes_in=nbytes, bytes_out=0)
        except Exception as e:  # the reason is the census's output for this case
            row["reason"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return rows


def worker(a: argparse.Namespace) -> None:
    t = a.worker
    rows = _stage_rows(t, a.warmup, a.reps, a.only) if not a.kernels_only else []
    if not a.stages_only:
        rows += _kernel_rows(t, a.warmup, a.reps)
    for r in rows:
        r["threads"] = t
        if "ms" in r and r["ms"] > 0:
            r["items_per_s"] = 1e3 / r["ms"]
            r["gb_per_s"] = (r["bytes_in"] + r["bytes_out"]) / (r["ms"] * 1e6)
        print("ROW " + json.dumps(r, sort_keys=True), flush=True)


def _table(rows: list[dict], threads: list[int]) -> list[str]:
    by: dict[tuple, dict[int, dict]] = {}
    for r in rows:
        by.setdefault((r["family"], r["case"], r["shape"]), {})[r["threads"]] = r
    base = threads[0]
    timed = [(k, v) for k, v in by.items() if "ms" in v.get(base, {})]
    timed.sort(key=lambda kv: -kv[1][base]["ms"])
    head = " | ".join(f"ms@{t}" for t in threads)
    out = [
        f"| rank | family | case | shape | {head} | items/s@{base} | GB/s@{base} | x{threads[-1]} |",
        "|" + "---|" * (7 + len(threads)),
    ]
    for i, ((fam, case, shape), v) in enumerate(timed, 1):
        ms = " | ".join(f"{v[t]['ms']:.3f}" if "ms" in v.get(t, {}) else "-" for t in threads)
        b = v[base]
        top = v.get(threads[-1], {}).get("ms")
        sp = f"{b['ms'] / top:.2f}" if top else "-"
        out.append(
            f"| {i} | {fam} | {case} | {shape} | {ms} | {b['items_per_s']:.1f} | "
            f"{b['gb_per_s']:.2f} | {sp} |"
        )
    untimed = [(k, v[base]["reason"]) for k, v in by.items() if "reason" in v.get(base, {})]
    stages = {k for k in by if k[0] == "stage"}
    cover = {k[1] for k in stages if "ms" in by[k].get(base, {})}
    listed = {k[1] for k in stages}
    kern = [k for k in by if k[0] != "stage"]
    kcover = [k for k in kern if "ms" in by[k].get(base, {})]
    out += [
        "",
        f"coverage: stage rows {len(cover)} timed / {len(listed)} table rows; "
        f"kernel cases {len(kcover)} timed / {len(kern)} listed",
        "",
        "untimed (reason):",
    ]
    out += [f"- {fam} {case} [{shape}]: {why}" for (fam, case, shape), why in sorted(untimed)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--threads", default="1,4,8")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--only", nargs="*", default=None, help="stage kinds to time")
    p.add_argument("--stages-only", action="store_true")
    p.add_argument("--kernels-only", action="store_true")
    p.add_argument("--md", default=None, help="write the ranked table here")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker is not None:
        return worker(a)
    threads = [int(t) for t in a.threads.split(",")]
    rows = []
    for t in threads:
        argv = [sys.executable, __file__, "--worker", str(t), "--warmup", str(a.warmup)]
        argv += ["--reps", str(a.reps)] + (["--only", *a.only] if a.only else [])
        argv += ["--stages-only"] * a.stages_only + ["--kernels-only"] * a.kernels_only
        env = dict(os.environ, RAYON_NUM_THREADS=str(t))
        res = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if line.startswith("ROW "):
                print(line, flush=True)
                rows.append(json.loads(line[4:]))
        if res.returncode:
            print(f"worker t={t} exited {res.returncode}: {res.stderr[-2000:]}", flush=True)
    text = "\n".join(_table(rows, threads))
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(f"# Stage and kernel census (median of {a.reps} warm reps)\n\n{text}\n")


if __name__ == "__main__":
    main()
