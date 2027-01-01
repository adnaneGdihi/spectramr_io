"""Time L9e's CUDA coil stages against the host stage and, where one exists, the same math in torch.

Per stage on ``(B, C, H, W, 1)`` complex64 coil k-space: the device (``gpu_stage.stage``, CUDA
events, warm, median, output allocation included) at each batch size, the torch equivalent on the
device, and the host stage through the plane at ``--threads`` on one item, in interleaved rounds.
ESPIRiT has no torch equivalent; it is timed at C = 8, 16 and 32 (the per-pixel eigen cost).
The host reference is the default Rust backend (this wheel has no ``mkl`` feature).
"""

import argparse
import os

import torch
from _harness import Recorder, bench, load_native, resolve_device

ROOT = 13


def _shell(name, o):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(o)

    return Shell()


def _c(shape, g):
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))


def _cfft(x, inverse):
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    x = torch.fft.ifftshift(x, dim=(2, 3))
    return torch.fft.fftshift(f(x, dim=(2, 3), norm="ortho"), dim=(2, 3))


def _rss(x):
    r = _cfft(x, True).abs().square().sum(1, keepdim=True).sqrt()
    return _cfft(r.to(torch.complex64), False)


def _svd_torch(x, k, lines):
    h = x.shape[2]
    a = x[:, :, h // 2 - lines // 2:h // 2 + lines // 2].flatten(2).to(torch.complex128)
    _, v = torch.linalg.eigh(a @ a.mH / a.shape[-1])
    m = v[..., -k:].mH.to(x.dtype)
    return torch.einsum("bkc,bchwd->bkhwd", m, x)


def _whiten_torch(x, cov):
    w = torch.linalg.inv(torch.linalg.cholesky(cov.to(torch.complex128))).to(x.dtype)
    return torch.einsum("bkc,bchwd->bkhwd", w, x)


def cases(c, g, b, n):
    x = _c((b, c, n, n, 1), g)
    a = _c((b, c, c), g).to(torch.complex128)
    cov = (a @ a.mH / c + torch.eye(c)).to(torch.complex64)
    return {
        "AcquiredNoisePower": ({"keys": ["input"], "into": "noise_power"}, {"input": x}, (),
                               lambda x=x: (x.abs() > 0).float().mean((2, 3, 4))),
        "CoilWhitening": ({"source": "scan", "committed_cov": None, "non_coil": []},
                          {"input": x, "noise_covariance": cov}, ("noise_covariance",),
                          lambda x=x, cov=cov: _whiten_torch(x, cov)),
        "SVDCoilCompressionOnInput": ({"num_virtual_coils": 4, "calibration_lines": 24,
                                       "basis_solver": "svd", "non_coil": []}, {"input": x}, (),
                                      lambda x=x: _svd_torch(x, 4, 24)),
        "CoilCombineTransform": ({"method": "rss", "keys": ["input"],
                                  "sensitivity_key": "sensitivity_complex", "channel_groups": 1,
                                  "real_input": "even_channels_are_pairs",
                                  "pairing": "slice_interleave", "mount": "chain",
                                  "precision": "single"}, {"input": x}, (),
                                 lambda x=x: _rss(x)),
    }  # fmt: skip


def espirit(c, g, b, n):
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    acs = 24 if c <= 16 else 34
    # No map cache: its default 256 MB would time the host's lookup of the repeated input.
    st = ESPIRiTSensitivityTransform(acs_size=acs, kernel_size=5, keys=("input",), cache_max_mb=0)
    return st, {"input": _c((b, c, n, n, 1), g)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--espirit-coils", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--host-reps", type=int, default=3)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--ops", nargs="*", default=None)
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    import spectramr.data.plane as T
    from spectramr_io import gpu, gpu_stage

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("stage_cuda_coils", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    n = args.size

    def host(stage, entries, arrays, name, params):
        for rnd in range(args.rounds):
            for t in args.threads:
                os.environ["RAYON_NUM_THREADS"] = str(t)

                def hf():
                    f = {k: v[0].clone() if k in arrays else T.ScalarImage(tensor=v[0].clone())
                         for k, v in entries.items()}  # fmt: skip
                    with T.draw_scope("p0", pass_index=0, seed=ROOT):
                        return stage(T.Subject(**f, file_id="p0"))

                rec.add(f"{name}/host t={t} r{rnd}", params,
                        bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=1))

    for b in args.batches:
        g = torch.Generator().manual_seed(b)
        table = cases(args.coils, g, b, n)
        for name in args.ops or [*table, "ESPIRiTSensitivityTransform"]:
            if name == "ESPIRiTSensitivityTransform":
                for c in args.espirit_coils:
                    st, e = espirit(c, g, b, n)
                    params = f"B={b} C={c} {n}x{n} complex64"
                    batch = {k: v.to(device) for k, v in e.items()}
                    rec.add(f"{name}/cuda", params,
                            bench(lambda name=name, batch=batch, st=st:
                                  gpu_stage.stage(name, batch, st._plane_options()).check(),
                                  on_cuda=True, warmup=2, reps=max(3, args.reps // 4),
                                  items=b))  # fmt: skip
                    if b == 1:
                        host(st, e, (), name, params)
                continue
            o, e, arrays, tc = table[name]
            params = f"B={b} C={args.coils} {n}x{n} complex64"
            batch = {k: v.to(device) for k, v in e.items()}
            rec.add(f"{name}/cuda", params,
                    bench(lambda name=name, batch=batch, o=o: gpu_stage.stage(name, batch, o).check(),
                          on_cuda=True,
                          warmup=3, reps=args.reps, items=b))  # fmt: skip
            dev = {k: v.to(device) for k, v in e.items()}
            src = dev["input"]
            if name == "CoilWhitening":
                rec.add(f"{name}/torch_cuda", params, bench(
                    lambda src=src, dev=dev: _whiten_torch(src, dev["noise_covariance"]), on_cuda=True,
                    warmup=3, reps=args.reps, items=b))  # fmt: skip
            else:
                rec.add(f"{name}/torch_cuda", params, bench(
                    lambda tc=tc, src=src: tc(src), on_cuda=True, warmup=3, reps=args.reps,
                    items=b))  # fmt: skip
            if b == 1 and name == "AcquiredNoisePower":
                # A Python subject cannot carry k-space images; the host stage's own math instead.
                x0 = e["input"][0].numpy()
                for rnd in range(args.rounds):
                    for t in args.threads:
                        os.environ["RAYON_NUM_THREADS"] = str(t)
                        rec.add(f"{name}/host t={t} r{rnd}", params,
                                bench(lambda x0=x0: nat.noise_power_ref(x0), on_cuda=False,
                                      warmup=1, reps=args.host_reps, items=1))  # fmt: skip
            elif b == 1:
                host(_shell(name, o), e, arrays, name, params)


if __name__ == "__main__":
    main()
