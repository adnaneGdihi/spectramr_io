"""Time L9f's CUDA Subject stages against the host stage through the plane.

Each stage runs on its batch-contract case (``tests/_heads_cases.py``) grown to production
size: item 0's tensors tiled over the two in-plane axes to about ``--side`` pixels, repeated to
B items, each item stamped with its own ``file_id``. The device (``gpu_stage.stage``, CUDA
events, warm, median, output allocation included) runs at every B; the host stage runs on one
item at each ``--threads``, in ``--rounds`` interleaved rounds. Parity is item 0's image key,
device against host, as the largest |difference| over the largest |host| (0 is bitwise).
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from _harness import Recorder, bench, load_native, resolve_device

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
ROOT = 13
STAGES = [
    "RepetitionAverage", "RepetitionLayout", "RepetitionRegister", "RepetitionTarget",
    "BundleMultiEcho", "B0FromEcho", "ConcatRole", "ContrastViews", "FederatedPair",
    "MetaTaskUndersample", "PhysicsSynchronization", "JointKSpaceImageRotation",
    "OperatorConsistentAugmentation", "PhaseResidualTransform",
    "RefuseSpatialAugmentationOfPaddedSlice", "GraphEncodingTransform", "SyntheticMarkerTransform",
    "ScoutAcquisitionTransform", "SmartGeometricStandardization",
    "HomomorphicBiasFieldCorrection", "HomomorphicBiasFieldDecomposition",
]  # fmt: skip


def _shell(name, options, dataset_level):
    import spectramr_io as nat
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    if name in dataset_level:
        return lambda s: nat.plane_stage_apply(Shell(), s, overrides=dict(options))
    return Shell()


def _grow(v, f):
    """Item 0 of a case tensor ``(2, C, H, W, D)`` tiled ``f`` times over H and W."""
    x = v[0]
    if x.dim() != 4 or f == 1:
        return x
    return x.repeat(1, f, f, 1)


def _torch_graph(batch, opts):
    """A batched torch-CUDA GraphEncoding of the same shape (its own RNG, so not a parity
    reference): one argsort permutation per (item, slice), the node gather, the coordinates."""
    x = batch["kspace"]
    b, c, h, w, d = x.shape
    n = h * w
    keep = min(n, opts["max_nodes"])
    sig = x[:, : min(c, 2)].permute(0, 4, 2, 3, 1).reshape(b * d, n, -1)
    idx = torch.rand(b * d, n, device=x.device).argsort(dim=1)[:, :keep]
    nodes = torch.gather(sig, 1, idx.unsqueeze(-1).expand(-1, -1, sig.shape[-1]))
    ky, kx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                            torch.linspace(-1, 1, w, device=x.device), indexing="ij")  # fmt: skip
    coords = torch.stack([kx.reshape(-1), ky.reshape(-1)], -1)[idx]
    sig = nodes.real if nodes.is_complex() else nodes
    return torch.cat([sig, coords, torch.ones_like(coords[..., :1])], -1)


# Stages with a torch-CUDA cost reference.
TORCH = {"GraphEncodingTransform": _torch_graph}


def build(name, side, over=()):
    import _heads_cases as H

    case = H.cases(lambda n, o: _shell(n, o, H.DATASET_LEVEL))[name]
    stage, entries, opts, arrays, image = case()
    e = entries  # a case hands its entries built
    hw = max((t.shape[2] * t.shape[3] for t in e.values() if t.dim() == 5), default=1)
    f = max(1, round((side * side / hw) ** 0.5))
    item = {k: _grow(v, f) for k, v in e.items()}
    # Integer images go in as float32: the device batch carries no label kind, and the plane
    # rightly refuses a bilinear resize of uint8.
    item = {k: v if k in arrays or v.is_floating_point() or v.is_complex() else v.float()
            for k, v in item.items()}  # fmt: skip
    # Production data is finite: the cases' special lanes would spread over every FFT line.
    item = {k: torch.nan_to_num(v, 0.0, 0.0, 0.0) if v.is_floating_point() or v.is_complex() else v
            for k, v in item.items()}  # fmt: skip
    if "acquired_extent" in item:  # the acquisition covers the grown grid, as in production
        h, w, d = item[image].shape[1:4]
        item["acquired_extent"] = torch.tensor([0, 0, 0, h, w, d], dtype=item["acquired_extent"].dtype)
    opts = dict(opts) | dict(over)
    if over:
        stage = _shell(name, opts, H.DATASET_LEVEL)
    if "target_shape" in opts:
        opts["target_shape"] = list(item[image].shape[1:3])
        stage = _shell(name, opts, H.DATASET_LEVEL)
    stamps = H.STAMPS.get(name, [{}, {}])
    return stage, item, opts, set(arrays), image, stamps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--side", type=int, default=256)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--host-reps", type=int, default=5)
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
    rec = Recorder("stage_cuda_subject", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    for op in args.ops or STAGES:
        # `Name@key=int,...` overrides the case's options, e.g. a production max_nodes.
        name, _, spec = op.partition("@")
        over = [(k, int(v)) for k, v in (kv.split("=") for kv in spec.split(",") if kv)]
        try:
            stage, item, opts, arrays, image, stamps = build(name, args.side, over)
        except Exception as exc:  # noqa: BLE001 -- a stage the bench cannot grow is reported
            print(f"  skip {op}: {type(exc).__name__}: {exc}")
            continue
        shape = tuple(item[image].shape)

        def subject(k, stamp):
            fields = {key: v.clone() if key in arrays else T.ScalarImage(tensor=v.clone())
                      for key, v in item.items()}  # fmt: skip
            return T.Subject(**fields, **{**stamp, "file_id": f"f{k}"})

        def host(st=stage):
            with T.draw_scope("f0", pass_index=0, seed=ROOT):
                return st(subject(0, stamps[0]))

        for rnd in range(args.rounds):
            for b in args.batches:
                batch = {k: v.unsqueeze(0).expand(b, *v.shape).contiguous().to(device)
                         for k, v in item.items()}  # fmt: skip
                ids = [f"f{k}" for k in range(b)]
                meta = [{**stamps[k % len(stamps)], "file_id": ids[k]} for k in range(b)]
                seeds = [nat.plane_draw_seed(ROOT, 0, i, name, "0") for i in ids]
                params = f"B={b} {shape}"

                def dev(batch=batch, meta=meta, seeds=seeds):
                    return gpu_stage.stage(name, batch, opts, image=image, seeds=seeds, meta=meta)

                try:
                    rec.add(f"{op}/cuda r{rnd}", params,
                            bench(dev, on_cuda=True, warmup=3, reps=args.reps, items=b))  # fmt: skip
                except Exception as exc:  # noqa: BLE001
                    print(f"  cuda {name} B={b}: {type(exc).__name__}: {exc}")
                    break
                if name in TORCH:
                    def ref(batch=batch):
                        return TORCH[name](batch, opts)

                    rec.add(f"{op}/torch r{rnd}", params,
                            bench(ref, on_cuda=True, warmup=3, reps=args.reps, items=b))  # fmt: skip
            for t in args.threads:
                os.environ["RAYON_NUM_THREADS"] = str(t)
                try:
                    rec.add(f"{op}/host t={t} r{rnd}", f"B=1 {shape}",
                            bench(host, on_cuda=False, warmup=1, reps=args.host_reps, items=1))
                except Exception as exc:  # noqa: BLE001 -- a refusal at production size is reported
                    print(f"  host {name} t={t}: {type(exc).__name__}: {exc}")
                    break
        try:
            h, g = host(), dev()
            data = {k: v["data"] if isinstance(v, dict) else v for k, v in g.items()}
            shared = [k for k, v in data.items()
                      if k in h and torch.is_tensor(v) and (torch.is_tensor(h[k]) or hasattr(h[k], "data"))]
            made = sorted(k for k in shared if k not in item)  # an output the stage wrote, if any
            key = made[0] if made else (image if image in shared else sorted(shared)[0])
            want = h[key]
            want = want.data if hasattr(want, "data") else want
            got = g[key]
            got = (got["data"] if isinstance(got, dict) else got)[0].cpu()
            d, w = (torch.view_as_real(z) if z.is_complex() else z for z in (got, want))
            fin = torch.isfinite(w)
            rel = (d[fin].double() - w[fin].double()).abs().max() / w[fin].double().abs().max()
            same = torch.equal(torch.isnan(d), torch.isnan(w))
            print(f"  parity {op} [{key}]: rel {float(rel):.3g}, NaN positions equal {same}")
        except Exception as exc:  # noqa: BLE001
            print(f"  parity {name}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
