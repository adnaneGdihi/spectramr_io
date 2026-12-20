"""Time the CUDA Subject stages against the host stage through the plane.

Per stage, on a ``(B, C, H, W, S)`` k-space batch: the device (``gpu_stage.stage``, CUDA events
around each call, warm, median) at each ``--batches``, and the host stage through the plane at
``--threads`` (``RAYON_NUM_THREADS``) for one item; the host runs items one by one, so B items
cost B times one. GB/s is the call's minimal traffic against a device-to-device copy roof.
"""

import argparse
import os

import torch
from _harness import Recorder, bench, load_native, resolve_device

REP = {
    "acceleration": 4.0,
    "center_fraction": 0.08,
    "mode": "complementary",
    "seed": 3,
    "pattern": "cartesian_1d",
}


def kspace(shape, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32)
    y = torch.complex(x, torch.roll(x, 1, -1))
    y[:, :, :, ::3, :] = 0  # undersampled phase-encode lines (axis -2 = W)
    return y


def host_call(name, v):
    import spectramr.data.plane as T
    from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    if name == "AcquiredMeasurement":
        st, key = AcquiredMeasurement(-1), "kspace"
    else:
        st, key = ComplementaryRepMasking(**REP), "input"

    def run():
        s = T.Subject(**{key: T.ScalarImage(tensor=v)}, file_id="p0")
        with T.draw_scope("p0", pass_index=0, seed=13):
            return st(s)

    return run


def traffic(name, x):
    n = x.numel() * x.element_size()
    m = x[:, :1].real.numel() * 4
    return 3 * n + m if name == "AcquiredMeasurement" else 3 * n + 3 * m


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--shape", type=int, nargs=4, default=[16, 320, 320, 1])
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--host-reps", type=int, default=5)
    args = p.parse_args()
    if load_native() is None:
        raise SystemExit(1)
    from spectramr_io import gpu, gpu_stage

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("stage_cuda", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    c, h, w, s = args.shape
    for b in args.batches:
        v = kspace((b, c, h, w, s), b)
        xt = v.to(device)
        roof_out = torch.empty_like(xt)
        nb = 2 * xt.numel() * xt.element_size()
        roof = bench(lambda: roof_out.copy_(xt), on_cuda=True, warmup=5, reps=args.reps)
        rec.add("memcpy_d2d/roof", f"B={b}", roof | {"GBps": nb / roof["median_ms"] / 1e6})
        params = f"B={b} {c}x{h}x{w}x{s} c64"
        for name, batch, items in [
            (
                "AcquiredMeasurement",
                {"kspace": xt, "file_id": ["p0"] * b},
                {"phase_encode_axis": -1},
            ),
            ("ComplementaryRepMasking", {"input": xt, "file_id": ["p0"] * b}, REP),
        ]:
            def fn():
                return gpu_stage.stage(name, batch, items)
            st = bench(
                fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=traffic(name, xt)
            )
            rec.add(f"{name}/cuda", params, st)
            if b == 1:
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)
                    hs = bench(
                        host_call(name, v[0].clone()),
                        on_cuda=False,
                        warmup=1,
                        reps=args.host_reps,
                        items=1,
                    )
                    rec.add(f"{name}/host t={t}", params, hs)


if __name__ == "__main__":
    main()
