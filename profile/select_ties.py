"""Characterize the tie semantics of torch's topk / kthvalue / argsort against spectramr_io.selection,
and time both on each available device.

Prints two markdown tables. Ties: for each case, whether the indices equal the documented rule
(lower index first among equal values; NaN largest; -0.0 == 0.0), with the returned indices when
they are short. Timing (``--bench``): median of ``--reps`` calls after ``--warmup`` discarded,
``torch.cuda.synchronize()`` around each call on CUDA, one thread on CPU.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from spectramr_io import selection

NAN, Z = float("nan"), -0.0


def rule_sort(x, descending):
    """The documented rule, written with torch's stable sort on CPU (zeros folded)."""
    keys = x.cpu() + 0 if x.is_floating_point() else x.cpu()
    return torch.sort(keys, dim=-1, descending=descending, stable=True).indices


CASES = [
    ("topk largest, ties", "topk", [1.0, 3, 3, 3, 0, 3], {"k": 3, "largest": True}),
    ("topk smallest, ties", "topk", [1.0, 3, 0, 3, 0, 0], {"k": 3, "largest": False}),
    ("topk all equal n=4096 k=5", "topk", [0.0] * 4096, {"k": 5, "largest": True}),
    ("topk NaN largest", "topk", [1.0, NAN, 2, NAN], {"k": 2, "largest": True}),
    ("topk NaN smallest", "topk", [NAN, 1.0, NAN, 2], {"k": 3, "largest": False}),
    ("topk signed zeros", "topk", [Z, 0.0, Z, 0.0, -1], {"k": 4, "largest": True}),
    ("topk int ties 8x500 k=20", "topk", "int", {"k": 20, "largest": True}),
    ("topk float16 ties", "topk", "half", {"k": 20, "largest": True}),
    ("argsort ascending, ties", "argsort", "int", {"descending": False}),
    ("argsort descending, ties", "argsort", "int", {"descending": True}),
    ("argsort signed zeros", "argsort", [0.0, Z, 0, Z, -1], {"descending": False}),
    ("argsort NaN descending", "argsort", [1.0, NAN, 2, NAN, 2], {"descending": True}),
    ("kthvalue index among ties", "kth", [2.0, 1, 1, 1, 3], {"k": 2}),
    ("kthvalue NaN largest", "kth", [1.0, NAN, 0], {"k": 3}),
    ("kthvalue zero sign k=2 of [0,-0]", "kth", [0.0, Z], {"k": 2}),
]


def _input(spec, device):
    g = torch.Generator().manual_seed(0)
    if spec == "int":
        x = torch.randint(0, 4, (8, 500), generator=g)
    elif spec == "half":
        x = torch.randint(0, 4, (8, 500), generator=g).half()
    else:
        x = torch.tensor(spec)
    return x.to(device)


def _short(t):
    t = t.flatten()
    return str(t.tolist()) if t.numel() <= 6 else f"{t.numel()} idx"


def characterize(device):
    rows = []
    for name, op, spec, kw in CASES:
        x = _input(spec, device)
        if op == "topk":
            k, lg = kw["k"], kw["largest"]
            want = rule_sort(x, lg)[..., :k]
            tv = torch.topk(x, k, dim=-1, largest=lg).indices
            sv = selection.topk(x, k, largest=lg)[1]
            fv = selection.topk(x, k, largest=lg, stable=False)[1]
        elif op == "argsort":
            d = kw["descending"]
            want = rule_sort(x, d)
            tv = torch.argsort(x, dim=-1, descending=d)
            sv = selection.argsort(x, descending=d)
            fv = torch.sort(x, dim=-1, descending=d, stable=True).indices
        else:
            tk = torch.kthvalue(x, kw["k"])
            want = tk.values.cpu()
            tv = tk.indices
            sv = selection.kthvalue(x, kw["k"])
            rows.append((name, f"value {want.item()} idx {tv.item()}", f"value {sv.item()}", ""))
            continue

        def tie(got, want=want):
            ok = "= rule" if torch.equal(got.cpu(), want) else "differs"
            return f"{ok} {_short(got)}"

        rows.append((name, tie(tv), tie(sv), tie(fv)))
    return rows


def _time(fn, device, reps, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def bench(device, reps, warmup):
    g = torch.Generator().manual_seed(1)
    out = []
    shapes = [((16, 256), 64), ((16, 65536), 64), ((1, 1 << 20), 1 << 17), ((4096, 64), 8)]
    for shape, k in shapes:
        x = torch.randint(0, 64, shape, generator=g).float().to(device)
        for name, fn in [
            ("torch.topk", lambda: torch.topk(x, k, dim=-1)),
            ("selection.topk stable", lambda: selection.topk(x, k)),
            ("selection.topk stable=False", lambda: selection.topk(x, k, stable=False)),
            ("torch.kthvalue", lambda: torch.kthvalue(x, k, dim=-1)),
            ("selection.kthvalue", lambda: selection.kthvalue(x, k)),
            ("torch.argsort", lambda: torch.argsort(x, dim=-1)),
            ("torch.argsort stable", lambda: torch.argsort(x, dim=-1, stable=True)),
            ("selection.argsort stable", lambda: selection.argsort(x)),
        ]:
            out.append((f"{tuple(shape)} k={k}", name, _time(fn, device, reps, warmup)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(1)
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    print(f"torch {torch.__version__}")
    for dev in devices:
        label = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
        print(f"\n## Ties on {label}\n")
        print("| case | torch | selection (stable) | selection stable=False / stable torch.sort |")
        print("|---|---|---|---|")
        for r in characterize(dev):
            print("| " + " | ".join(r) + " |")
        if a.bench:
            print(
                f"\n## Timing on {label} (ms, median of {a.reps}, {a.warmup} warm-up discarded)\n"
            )
            print("| shape | op | ms |\n|---|---|---|")
            for s, n, ms in bench(dev, a.reps, a.warmup):
                print(f"| {s} | {n} | {ms:.4f} |")


if __name__ == "__main__":
    main()
