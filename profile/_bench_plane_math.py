"""Throughput of the Phase 1b plane kernels against torch CPU (and the Python owners where one exists).

Run once per thread count (the native count is fixed per process by ``RAYON_NUM_THREADS``)::

    RAYON_NUM_THREADS=1 PYTHONPATH=src nice -n 19 python native/profile/_bench_plane_math.py --threads 1
    RAYON_NUM_THREADS=4 PYTHONPATH=src nice -n 19 python native/profile/_bench_plane_math.py --threads 4

Median of ``--reps`` after ``--warmup`` discarded calls. Native kernels write into a destination
allocated once outside the timed region; torch is timed both allocating (as the owners call it)
and with ``out=`` where torch offers one. Every native result is checked against torch first.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import time

import numpy as np
import spectramr_native as native
import torch
import torch.nn.functional as F
from spectramr.data.volumes.crop_or_pad import CropOrPad
from spectramr.data.volumes.image import ScalarImage
from spectramr.data.volumes.subject import Subject


def _median_ms(fn, reps: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    assert native.num_threads() == a.threads, "set RAYON_NUM_THREADS to --threads"
    rng = np.random.default_rng(0)
    rows: list[tuple[str, str, float]] = []

    def bench(case: str, side: str, fn) -> None:
        rows.append((case, side, _median_ms(fn, a.reps, a.warmup)))

    # 1. stack 16 x (4, 256, 256) complex64
    items = [
        (rng.standard_normal((4, 256, 256)) + 1j * rng.standard_normal((4, 256, 256))).astype(
            np.complex64
        )
        for _ in range(16)
    ]
    titems = [torch.from_numpy(v) for v in items]
    dst = np.empty((16, 4, 256, 256), np.complex64)
    tdst = torch.from_numpy(np.empty_like(dst))
    native.stack_into(items, dst)
    assert torch.equal(torch.from_numpy(dst), torch.stack(titems))
    bench("stack 16x(4,256,256) c64", "native", lambda: native.stack_into(items, dst))
    bench("stack 16x(4,256,256) c64", "torch.stack", lambda: torch.stack(titems))
    bench("stack 16x(4,256,256) c64", "torch.stack(out=)", lambda: torch.stack(titems, out=tdst))

    # 2. reflect pad (4, 256, 256) f32 by 16 on each spatial side
    x = rng.standard_normal((4, 256, 256)).astype(np.float32)
    tx = torch.from_numpy(x)
    pout = np.empty((4, 288, 288), np.float32)
    w = [(0, 0), (16, 16), (16, 16)]
    native.pad_into(x, pout, w, "reflect")
    assert np.array_equal(pout, np.pad(x, w, mode="reflect"))
    assert torch.equal(torch.from_numpy(pout), F.pad(tx[None], (16, 16, 16, 16), mode="reflect")[0])
    bench(
        "reflect pad (4,256,256)->(4,288,288) f32",
        "native",
        lambda: native.pad_into(x, pout, w, "reflect"),
    )
    bench(
        "reflect pad (4,256,256)->(4,288,288) f32",
        "torch F.pad",
        lambda: F.pad(tx[None], (16, 16, 16, 16), mode="reflect"),
    )
    bench(
        "reflect pad (4,256,256)->(4,288,288) f32",
        "np.pad (owner path)",
        lambda: np.pad(x, w, mode="reflect"),
    )

    # 3. centred crop-or-pad (4, 320, 230, 1) -> (4, 256, 256, 1), reflect, as CropOrPad
    v = rng.standard_normal((4, 320, 230, 1)).astype(np.float32)
    target = (256, 256, 1)
    plan = native.plane_crop_or_pad_plan(
        v.shape[1:], [float(t) for t in target], "voxels", (1.0, 1.0, 1.0), False, False
    )
    cout = np.empty((4, *target), np.float32)
    owner = CropOrPad(target, padding_mode="reflect")
    subj = Subject(t=ScalarImage(tensor=v.copy()))
    native.crop_or_pad_into(v, cout, *plan, "reflect")
    assert np.array_equal(cout, owner(subj)["t"].data.numpy())
    tv = torch.from_numpy(v)

    def torch_cop():
        padded = F.pad(tv[None, ..., 0], (13, 13, 0, 0), mode="reflect")[0]  # W 230 -> 256
        return padded[:, 32:288].contiguous()  # H 320 -> 256, odd voxel at the start

    assert np.array_equal(torch_cop().numpy(), cout[..., 0])
    bench(
        "crop_or_pad (4,320,230,1)->(4,256,256,1) f32",
        "native",
        lambda: native.crop_or_pad_into(v, cout, *plan, "reflect"),
    )
    bench("crop_or_pad (4,320,230,1)->(4,256,256,1) f32", "torch pad+slice", torch_cop)
    bench("crop_or_pad (4,320,230,1)->(4,256,256,1) f32", "CropOrPad owner", lambda: owner(subj))

    # 4. RSS over 16 coils, (16, 256, 256) complex64
    z = (rng.standard_normal((16, 256, 256)) + 1j * rng.standard_normal((16, 256, 256))).astype(
        np.complex64
    )
    tz = torch.from_numpy(z)
    rout = np.empty((256, 256), np.float32)
    native.rss_into(z, rout, 0)
    want = torch.sqrt(torch.sum(torch.abs(tz) ** 2, dim=0))
    assert (torch.from_numpy(rout) - want).abs().max() <= 1e-6 * want.abs().max()
    bench("RSS (16,256,256) c64", "native", lambda: native.rss_into(z, rout, 0))
    bench(
        "RSS (16,256,256) c64",
        "torch owner expr",
        lambda: torch.sqrt(torch.sum(torch.abs(tz) ** 2, dim=0, keepdim=True)),
    )

    # 5. std of (16, 256, 256) float32, unbiased
    s = rng.standard_normal((16, 256, 256)).astype(np.float32)
    ts = torch.from_numpy(s)
    assert abs(native.reduce(s, "std") - ts.std().item()) <= 1e-6 * ts.std().item()
    bench("std (16,256,256) f32", "native", lambda: native.reduce(s, "std"))
    bench("std (16,256,256) f32", "torch.std", lambda: ts.std())

    print(
        f"# {platform.processor() or platform.machine()} threads={a.threads} torch={torch.__version__} reps={a.reps}"
    )
    base: dict[str, float] = {}
    for case, side, ms in rows:
        base.setdefault(case, ms)
        print(f"{case:48s} {side:22s} {ms:9.3f} ms   x{ms / base[case]:.2f} of native")


if __name__ == "__main__":
    main()
