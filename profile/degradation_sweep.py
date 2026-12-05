"""Time every registered degradation (the Sim2Rank axes) through ``apply_degradation``.

One complex slice batch per call at mid severity, for every name in ``DEGRADATION_REGISTRY``
that has a 2-D slice implementation. Two numbers decide where the cost is: the time at batch 1
and the ratio batch 8 / batch 1. A ratio near 8 means the kernel loops over the batch in Python
or is already bound by memory; a ratio near 1 means fixed overhead dominates. A degradation
that needs an input this fixture does not carry is listed with the requirement, and coverage
(timed / registered) is printed. ``--device cuda`` times the same calls on the accelerator.
"""

import torch
from _harness import Recorder, bench, parse_args, pin_one_thread, resolve_device
from spectramr.infrastructure.physics.degradations import (
    DEGRADATION_REGISTRY,
    apply_degradation,
    slice_capable_degradations,
)

H = W = 256
THETA, BATCHES = 0.5, (1, 8)


def sample(batch: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6).float()  # an object with a background, as the axes expect
    mag = disc * (0.5 + 0.5 * torch.rand(batch, 1, H, W, generator=g))
    phase = 0.3 * torch.randn(batch, 1, H, W, generator=g)
    return torch.polar(mag, phase).to(device)


def main() -> None:
    args = parse_args(__doc__)
    pin_one_thread()
    device = resolve_device(args.device)
    if args.device == "auto" and device.type == "cuda":
        raise SystemExit("auto resolved to a GPU; pass --device cuda to time it, or --device cpu")
    rec = Recorder("degradation_sweep", device)
    kw = {"on_cuda": device.type == "cuda", "warmup": args.warmup, "reps": args.reps}
    names = slice_capable_degradations()
    timed, skipped, ratios = 0, [], []
    for name in names:
        medians = {}
        for batch in BATCHES:
            x = sample(batch, device)
            try:
                apply_degradation(name, x, THETA, 0)
            except Exception as exc:
                skipped.append((name, f"{type(exc).__name__}: {exc}"[:110]))
                break
            stats = bench(lambda: apply_degradation(name, x, THETA, 0), items=batch, **kw)
            rec.add(name, f"B={batch} {DEGRADATION_REGISTRY[name].family}", stats)
            medians[batch] = stats["median_ms"]
        if len(medians) == len(BATCHES):
            timed += 1
            ratios.append((medians[1], medians[8] / medians[1], name))
    print(f"\ncoverage: {timed} timed / {len(names)} slice-capable / {len(DEGRADATION_REGISTRY)}")
    print("\nranked by time at batch 1 (ms, batch-8 ratio):")
    for ms, ratio, name in sorted(ratios, reverse=True):
        print(f"  {ms:9.2f} ms  x{ratio:4.1f}  {name}")
    if skipped:
        print("\nnot timed (reason):")
        for name, why in skipped:
            print(f"  {name}: {why}")


if __name__ == "__main__":
    main()
