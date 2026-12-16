"""Time the Toeplitz normal operator: kernel build and apply, the owners' ``torchkbnufft``
(``calc_toeplitz_kernel``, ``ToepNufft``) against ``spectramr_io`` on the same device and input
(median of warm reps, the first call discarded; CUDA timings bracketed by ``synchronize``).

    python profile/bench_nufft_toeplitz.py cpu
    python profile/bench_nufft_toeplitz.py cuda

The parity line is ``max |ours - theirs| / peak`` of the operator output (the kernel compared
after the ``4 H W`` scale the owners leave to ``ifftn``).
"""

import math
import statistics
import sys
import time

import numpy as np
import spectramr_io as nat
import torch
import torchkbnufft as tkbn

SIZE, SPOKES, BATCH, COILS, REPS = 256, 402, 1, 8, 7


def med(fn, sync, reps=REPS):
    fn()
    sync()
    t = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def case(dev):
    ang = np.arange(SPOKES) * math.pi * (3 - math.sqrt(5))
    r = (np.arange(2 * SIZE) - SIZE) / SIZE * math.pi
    k = np.stack([np.outer(np.cos(ang), r).ravel(), np.outer(np.sin(ang), r).ravel()])
    traj = torch.from_numpy(k.astype(np.float32)).to(dev)
    w = (torch.rand(1, traj.shape[1], generator=torch.Generator().manual_seed(0)) + 0.1).to(dev)
    g = torch.Generator().manual_seed(1)
    shape = (BATCH, COILS, SIZE, SIZE)
    x = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)).to(dev)
    return traj, w, x


def rel(a, b):
    a, b = a.cpu().to(torch.complex128), b.cpu().to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


def run(dev, sync, label, threads=None):
    traj, w, x = case(dev)
    toep = tkbn.ToepNufft()
    hw = (SIZE, SIZE)
    print(f"BENCH {label} samples={traj.shape[1]} x={tuple(x.shape)}")
    theirs = tkbn.calc_toeplitz_kernel(traj, hw, weights=w)
    ours = nat.toeplitz_kernel(traj, hw, w, threads=threads)
    print(f"BENCH {label} parity kernel={rel(ours * 4 * SIZE * SIZE, theirs):.2e} "
          f"apply={rel(nat.toeplitz_apply(ours, x, threads=threads), toep(x, theirs)):.2e}")  # fmt: skip
    rows = [
        ("owner_kernel", 3, lambda: tkbn.calc_toeplitz_kernel(traj, hw, weights=w)),
        ("native_kernel", 3, lambda: nat.toeplitz_kernel(traj, hw, w, threads=threads)),
        ("owner_apply", REPS, lambda: toep(x, theirs)),
        ("native_apply", REPS, lambda: nat.toeplitz_apply(ours, x, threads=threads)),
    ]
    with torch.no_grad():
        for name, reps, fn in rows:
            print(f"BENCH {label} {name}_ms {1e3 * med(fn, sync, reps):.2f}")


def cpu() -> None:
    for t in (1, 8):
        torch.set_num_threads(t)
        run(torch.device("cpu"), lambda: None, f"cpu threads={t}", threads=t)


def cuda() -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    print(f"BENCH gpu={torch.cuda.get_device_name(dev)}")
    run(dev, torch.cuda.synchronize, "cuda")


if __name__ == "__main__":
    {"cpu": cpu, "cuda": cuda}[sys.argv[1] if len(sys.argv) > 1 else "cpu"]()
