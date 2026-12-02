"""Batched 1-D Cartesian undersampling masks (R=4, 24 ACS lines): loop vs vectorised.

A per-sample Python loop is the shape of most host-side data manipulation; the vectorised
torch form (rand -> topk -> scatter) is the bar a Rust implementation has to clear.
"""

import random

import numpy as np
import torch
from _harness import Recorder, bench, parse_args, resolve_device

W, ACS, R = 256, 24, 4
RNG = np.random.default_rng(0)
LO, HI = (W - ACS) // 2, (W + ACS) // 2
K = W // R


def python_loop(batch: int):
    pool = [i for i in range(W) if not LO <= i < HI]
    out = []
    for _ in range(batch):
        row = [False] * W
        for i in random.sample(pool, K - ACS):
            row[i] = True
        for i in range(LO, HI):
            row[i] = True
        out.append(row)
    return torch.tensor(out)


def numpy_loop(batch: int):
    pool = np.r_[0:LO, HI:W]
    m = np.zeros((batch, W), dtype=bool)
    for b in range(batch):
        m[b, RNG.choice(pool, K - ACS, replace=False)] = True
    m[:, LO:HI] = True
    return torch.from_numpy(m)


def torch_vectorised(batch: int, device: torch.device):
    score = torch.rand(batch, W, device=device)
    score[:, LO:HI] = 2.0  # ACS always ranks first
    idx = score.topk(K, dim=1).indices
    return torch.zeros(batch, W, dtype=torch.bool, device=device).scatter_(1, idx, True)


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("mask_gen", device)
    kw = {"warmup": args.warmup, "reps": args.reps}
    for batch in (64, 1024):
        tag = f"B={batch} W={W}"
        rec.add(
            "python loop", tag, bench(lambda: python_loop(batch), on_cuda=False, items=batch, **kw)
        )
        rec.add(
            "numpy loop", tag, bench(lambda: numpy_loop(batch), on_cuda=False, items=batch, **kw)
        )
        rec.add(
            "torch vectorised cpu",
            tag,
            bench(
                lambda: torch_vectorised(batch, torch.device("cpu")),
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )
        if device.type == "cuda":
            rec.add(
                "torch vectorised cuda",
                tag,
                bench(lambda: torch_vectorised(batch, device), on_cuda=True, items=batch, **kw),
            )


if __name__ == "__main__":
    main()
