"""Time the 3-D non-uniform FFT and its adjoint against ``torchkbnufft`` on the same device and input
(median of warm calls, the first discarded; CUDA timings bracketed by ``synchronize``).

    python profile/bench_nufft_3d.py cpu
    python profile/bench_nufft_3d.py cuda

``points`` is the set-up of a trajectory; ``forward`` and ``adjoint`` leave it out, as the modules of
``torchkbnufft`` are built once too. Each error is the norm of the difference from the dense sum in
float64, at 200 samples (forward) or cells (adjoint).
"""

import math
import statistics
import sys
import time

import torch
import torchkbnufft as tkbn
from spectramr_io.nufft_3d import trajectory_points


def med(fn, sync, reps):
    t = []
    for _ in range(reps + 1):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        t.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(t[1:])


def radial(n, spokes):
    """``(3, spokes * 2 n)``: spokes through the centre, turned by the 3-D golden means."""
    i = torch.arange(spokes, dtype=torch.float64)
    z, turn = 2 * ((i * 0.4656) % 1) - 1, 2 * math.pi * ((i * 0.6823) % 1)
    flat = (1 - z * z).sqrt()
    way = torch.stack([z, flat * turn.sin(), flat * turn.cos()])
    r = (torch.arange(2 * n, dtype=torch.float64) - n) / n * math.pi
    return (way[:, :, None] * r).flatten(1).float()


def dense_errors(traj, x, y, images, samples):
    """Of ``samples`` (forward) and ``images`` (adjoint), one coil each."""
    n = x.shape[-1]
    at = torch.arange(n, dtype=torch.float64, device=x.device) - n // 2
    k = traj.double()
    pick = torch.linspace(0, k.shape[1] - 1, 200, device=x.device).long()
    ez, ey, ex = (torch.exp(-1j * k[a, pick, None] * at) for a in range(3))
    want = torch.einsum("szyx,sz,sy,sx->s", x[0].to(ez.dtype).expand(200, n, n, n), ez, ey, ex)
    cell = torch.linspace(0, n**3 - 1, 200, device=x.device).long()
    place = at[torch.stack([cell // n**2, cell // n % n, cell % n])]
    back = torch.stack([(y[0] * torch.exp(1j * (p @ k))).sum() for p in place.T])
    off = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    return off(samples[0, pick], want), off(images[0].flatten()[cell], back)


def run(dev, sync, label, n, spokes, coils, reps):
    traj, g = radial(n, spokes).to(dev), torch.Generator().manual_seed(0)
    m = traj.shape[1]
    x = torch.randn(coils, n, n, n, dtype=torch.complex64, generator=g).to(dev)
    y = torch.randn(coils, m, dtype=torch.complex64, generator=g).to(dev)
    points, size = trajectory_points(traj, (n, n, n)), (n, n, n)
    fwd, adj = tkbn.KbNufft(im_size=size).to(dev), tkbn.KbNufftAdjoint(im_size=size).to(dev)
    print(f"BENCH {label} image={n}^3 samples={m} coils={coils}")
    print(f"BENCH {label} points_ms {med(lambda: trajectory_points(traj, size), sync, reps):.1f}")
    for name, ours, theirs in (
        ("forward", lambda: points.forward(x), lambda: fwd(x[None], traj)),
        ("adjoint", lambda: points.adjoint(y), lambda: adj(y[None], traj)),
    ):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
        a = med(ours, sync, reps)
        peak = (
            f" peak_MiB={(torch.cuda.max_memory_allocated() - held) >> 20}"
            if dev.type == "cuda"
            else ""
        )
        b = med(theirs, sync, 3)
        rate = m * coils / a / 1e3
        print(
            f"BENCH {label} {name}_ms {a:.1f} ({rate:.2f} Msamples/s{peak}) torchkbnufft_ms {b:.1f}"
        )
    both = ((points.adjoint(y), points.forward(x)), (adj(y[None], traj)[0], fwd(x[None], traj)[0]))
    for who, (images, samples) in zip(("ours", "torchkbnufft"), both, strict=True):
        f, a = dense_errors(traj, x, y, images, samples)
        print(f"BENCH {label} error {who} forward={f:.1e} adjoint={a:.1e}")


def cpu() -> None:
    for t, coils in ((1, 1), (4, 1), (4, 8)):
        torch.set_num_threads(t)
        run(torch.device("cpu"), lambda: None, f"cpu threads={t}", 64, 2048, coils, 5)


def cuda() -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    print(f"BENCH gpu={torch.cuda.get_device_name(dev)}")
    for n, spokes, coils in ((64, 2048, 1), (64, 2048, 8), (128, 8192, 8)):
        run(dev, torch.cuda.synchronize, "cuda", n, spokes, coils, 7)


if __name__ == "__main__":
    with torch.no_grad():
        {"cpu": cpu, "cuda": cuda}[sys.argv[1] if len(sys.argv) > 1 else "cpu"]()
