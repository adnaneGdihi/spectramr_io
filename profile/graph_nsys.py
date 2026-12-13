"""Drive GraphEncodingTransform on the device for an nsys capture: the production
``max_nodes`` (4096) on the bench's grown case, at each ``--batches``, warm, then ``--reps``
calls each inside an NVTX range named ``B=<b>``. Run under ``nsys profile``."""

import argparse

import torch
from _harness import load_native
from stage_cuda_subject import ROOT, build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-nodes", type=int, default=4096)
    args = p.parse_args()
    nat = load_native()
    from spectramr_io import gpu, gpu_stage

    gpu.init()
    name = "GraphEncodingTransform"
    _, item, opts, _, image, _ = build(name, 256, [("max_nodes", args.max_nodes)])
    for b in args.batches:
        batch = {k: v.unsqueeze(0).expand(b, *v.shape).contiguous().cuda() for k, v in item.items()}
        ids = [f"f{k}" for k in range(b)]
        meta = [{"file_id": i, "slice_index": k} for k, i in enumerate(ids)]
        seeds = [nat.plane_draw_seed(ROOT, 0, i, name, "0") for i in ids]

        def call(batch=batch, meta=meta, seeds=seeds):
            return gpu_stage.stage(name, batch, opts, image=image, seeds=seeds, meta=meta)

        for _ in range(3):
            call()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"B={b}")
        for _ in range(args.reps):
            call()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    print("done", args.batches)


if __name__ == "__main__":
    main()
