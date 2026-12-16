"""Variable-density Poisson-disc rep masks (R=4, 2-D ACS square): Python vs Rust.

The Python draw (`rep_mask_patterns._draw_poisson`) is a sequential per-bin loop and took ~30%
of per-item loader time in a Scalene profile. The radius bisection is memoised in Python and
passed to Rust, so every variant times the per-item draw only. Masks agree in distribution,
not bit for bit (Philox vs torch RNG): see native/tests/test_poisson.py. "wired" is the loader's
own path, `_draw_poisson` under SPECTRAMR_POISSON_MASK_BACKEND=native_philox: one seed draw, the
B=1 kernel and the torch trim; the python rows pin the oracle whatever the variable says.
"""

import torch
from _harness import Recorder, bench, load_native, parse_args, resolve_device
from spectramr.data.transforms import rep_mask_patterns as rmp
from spectramr.infrastructure.physics.sampling import MaskGenerator
from spectramr.infrastructure.physics.sampling.mask_generator import poisson_backend

poisson_backend.POISSON_BACKEND = "python"

H, W, EDGE, R, CENTER_FRACTION = 256, 256, 30, 4.0, 0.08  # ~24% zero-filled columns, as M4Raw


def grids() -> tuple[torch.Tensor, torch.Tensor, int, float]:
    support = torch.zeros(H, W, dtype=torch.bool)
    support[:, EDGE : W - EDGE] = True
    calib = rmp.calibration_region(H, W, CENTER_FRACTION) & support
    count = round(int(support.sum()) / R)
    radius = rmp._poisson_radius(support & ~calib, count - int(calib.sum()))
    return support, calib, count, radius


def python_loop(batch: int, support, calib, count) -> torch.Tensor:
    gens = [torch.Generator().manual_seed(i) for i in range(batch)]
    return torch.stack([rmp._draw_poisson(support, calib, count, g) for g in gens])


def python_core_loop(batch: int, support, calib, radius) -> torch.Tensor:
    allowed = support & ~calib
    gens = [torch.Generator().manual_seed(i) for i in range(batch)]
    return torch.stack(
        [MaskGenerator.variable_density_poisson_disc(allowed, radius, g) for g in gens]
    )


def wired_native_loop(batch: int, support, calib, count) -> torch.Tensor:
    poisson_backend.POISSON_BACKEND = "native_philox"
    try:
        return python_loop(batch, support, calib, count)
    finally:
        poisson_backend.POISSON_BACKEND = "python"


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("poisson_mask", device)
    native = load_native()
    kw = {"warmup": args.warmup, "reps": args.reps}
    support, calib, count, radius = grids()
    s_np, c_np = support.numpy(), calib.numpy()
    allowed = s_np & ~c_np
    for batch in (8, 64):
        tag = f"B={batch} {H}x{W} R={R:g}"
        if batch <= 8:  # the Python draw is a per-bin loop: small batch only
            rec.add(
                "python _draw_poisson",
                tag,
                bench(
                    lambda: python_loop(batch, support, calib, count),
                    on_cuda=False,
                    items=batch,
                    **kw,
                ),
            )
            rec.add(
                "python saturated core",
                tag,
                bench(
                    lambda: python_core_loop(batch, support, calib, radius),
                    on_cuda=False,
                    items=batch,
                    **kw,
                ),
            )
        if native is None:
            continue
        rec.add(
            "wired _draw_poisson native",
            tag,
            bench(
                lambda: wired_native_loop(batch, support, calib, count),
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )
        rec.add(
            "rust per-item calls",
            tag,
            bench(
                lambda: [
                    native.masks.poisson_masks(s_np, c_np, count, radius, 1, 0, first_index=i)
                    for i in range(batch)
                ],
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )
        rec.add(
            "rust batched",
            tag,
            bench(
                lambda: native.masks.poisson_masks(s_np, c_np, count, radius, batch, 0),
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )
        out = torch.empty(batch, H, W, dtype=torch.bool)
        rec.add(
            "rust batched _into",
            tag,
            bench(
                lambda: native.masks.poisson_masks_into(s_np, c_np, count, radius, out.numpy(), 0),
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )
        rec.add(
            "rust saturated core",
            tag,
            bench(
                lambda: native.masks.poisson_disc(allowed, radius, batch, 0),
                on_cuda=False,
                items=batch,
                **kw,
            ),
        )


if __name__ == "__main__":
    main()
