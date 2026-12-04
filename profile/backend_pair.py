"""Every torchio-provided operation the data layer uses, under torchio and under data/volumes.

One seeded 3-D subject, the same arguments, both implementations in one process (the modules are
imported directly, not through the ``SPECTRAMR_DATA_BACKEND`` selector). Each row reports the
time and the parity of the outputs under the same torch seed: ``bitwise``, ``allclose`` (max
absolute difference at most 1e-5) or ``differs`` with the difference. A row that cannot run
is listed with its reason. Host-only; the device flag is for a uniform CLI.

The ``floor`` rows time the bare torch kernel of the same operation on the tensor alone, with
no container, copy or SimpleITK round trip. They are a lower bound on what a rewrite can reach,
not a drop-in: interpolation and boundary rules differ from the library's, so no parity is claimed.
"""

from collections.abc import Callable
from types import ModuleType

import torch
import torch.nn.functional as F
import torchio
from _harness import Recorder, bench, parse_args, pin_one_thread, resolve_device
from spectramr.data import kernels, volumes

SHAPE = (1, 128, 128, 64)
PATCH = (64, 64, 32)
BACKENDS: dict[str, ModuleType] = {"torchio": torchio, "volumes": volumes}

#: name -> factory taking the backend module; the transform is built once, outside the timing.
TRANSFORMS: dict[str, Callable[[ModuleType], Callable]] = {
    "Crop": lambda m: m.Crop((8, 8, 8, 8, 4, 4)),
    "Pad": lambda m: m.Pad((8, 8, 8, 8, 4, 4)),
    "CropOrPad": lambda m: m.CropOrPad((96, 160, 64)),
    "Resize": lambda m: m.Resize((96, 96, 48)),
    "Resample": lambda m: m.Resample(1.5),
    "ZNormalization": lambda m: m.ZNormalization(),
    "RescaleIntensity": lambda m: m.RescaleIntensity((0, 1), percentiles=(1, 99)),
    "RandomFlip": lambda m: m.RandomFlip(axes=(0, 1), flip_probability=1.0),
    "RandomAffine": lambda m: m.RandomAffine(scales=0.1, degrees=10),
    "RandomElasticDeformation": lambda m: m.RandomElasticDeformation(),
    "RandomAnisotropy": lambda m: m.RandomAnisotropy(),
    "RandomNoise": lambda m: m.RandomNoise(std=(0.05, 0.05)),
    "RandomBlur": lambda m: m.RandomBlur(std=(1.0, 1.0)),
    "RandomBiasField": lambda m: m.RandomBiasField(),
    "RandomGamma": lambda m: m.RandomGamma(),
    "RandomGhosting": lambda m: m.RandomGhosting(),
    "RandomSpike": lambda m: m.RandomSpike(),
    "Compose[Crop,Flip,ZNorm]": lambda m: m.Compose(
        [m.Crop((8, 8, 8, 8, 4, 4)), m.RandomFlip(axes=0, flip_probability=1.0), m.ZNormalization()]
    ),
}


#: op -> the non-default ``KERNEL_TABLE`` choice it reaches; timed as an extra ``volumes[...]`` row.
KERNEL_ROWS: dict[str, tuple[str, str]] = {
    "Resample": ("resample", "torch"),
    "RandomAnisotropy": ("resample", "torch"),
    "RandomElasticDeformation": ("elastic", "torch"),
    "RandomGhosting": ("ghosting", "matrix"),
    "RandomSpike": ("spike", "closed_form"),
}


def with_kernel(fn: Callable[[], object], op: str, impl: str) -> Callable[[], object]:
    def run() -> object:
        previous = kernels.KERNELS[op]
        kernels.KERNELS[op] = impl
        try:
            return fn()
        finally:
            kernels.KERNELS[op] = previous

    return run


def _warp(x: torch.Tensor, theta: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    grid = F.affine_grid(theta, (1, 1, *size), align_corners=False)
    return F.grid_sample(x[None], grid, mode="bilinear", align_corners=False)[0]


def _blur(x: torch.Tensor, std: float = 1.0) -> torch.Tensor:
    radius = int(4 * std + 0.5)
    k = torch.exp(-0.5 * (torch.arange(-radius, radius + 1) / std) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    out = x[None]
    for axis in range(3):  # separable: three 1-D passes instead of one dense 3-D kernel
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape))
    return out[0]


def _bias(x: torch.Tensor, order: int = 3) -> torch.Tensor:
    axes = [torch.linspace(-1, 1, n) for n in x.shape[1:]]
    field = torch.zeros(x.shape[1:])
    g = torch.Generator().manual_seed(0)
    for i in range(order + 1):
        for j in range(order + 1 - i):
            for k in range(order + 1 - i - j):
                c = torch.rand((), generator=g) - 0.5
                field += (
                    c * axes[0][:, None, None] ** i * axes[1][None, :, None] ** j * axes[2] ** k
                )
    return x * field.exp()


_EYE = torch.eye(3, 4)[None]
_KTH = (int(0.01 * 128 * 128 * 64) + 1, int(0.99 * 128 * 128 * 64))

#: Bare-tensor torch kernels: the lower bound a rewrite of each operation can approach.
FLOOR: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "Pad": lambda x: F.pad(x, (4, 4, 8, 8, 8, 8)),
    "CropOrPad": lambda x: F.pad(x[:, 16:112], (0, 0, 16, 16)),
    "Resize": lambda x: F.interpolate(x[None], size=(96, 96, 48), mode="trilinear")[0],
    "Resample": lambda x: F.interpolate(x[None], scale_factor=1 / 1.5, mode="trilinear")[0],
    "ZNormalization": lambda x: (x - x.mean()) / x.std(),
    "RescaleIntensity": lambda x: (
        (x - (lo := x.flatten().kthvalue(_KTH[0]).values))
        / (x.flatten().kthvalue(_KTH[1]).values - lo)
    ).clamp_(0, 1),
    "RandomFlip": lambda x: x.flip((1, 2)).contiguous(),
    "RandomAffine": lambda x: _warp(x, _EYE * 1.05, x.shape[1:]),
    "RandomElasticDeformation": lambda x: F.grid_sample(
        x[None],
        F.affine_grid(_EYE, (1, 1, *x.shape[1:]), align_corners=False)
        + F.interpolate(
            torch.rand(1, 3, 7, 7, 7) * 0.05, size=x.shape[1:], mode="trilinear"
        ).permute(0, 2, 3, 4, 1),
        align_corners=False,
    )[0],
    "RandomAnisotropy": lambda x: F.interpolate(
        F.interpolate(x[None], scale_factor=(1, 1, 1 / 3), mode="nearest"),
        size=x.shape[1:],
        mode="trilinear",
    )[0],
    "RandomNoise": lambda x: x + 0.05 * torch.randn_like(x),
    "RandomBlur": _blur,
    "RandomBiasField": _bias,
    "RandomGamma": lambda x: x.pow(1.2),
    "RandomGhosting": lambda x: (
        torch.fft.ifftn(
            torch.fft.fftn(x, dim=(1, 2, 3)) * (torch.arange(x.shape[1]) % 4 != 0)[:, None, None],
            dim=(1, 2, 3),
        ).real
    ),
    "RandomSpike": lambda x: (
        torch.fft.ifftn(
            torch.fft.fftn(x, dim=(1, 2, 3)).index_put_(
                (torch.tensor(0), torch.tensor(40), torch.tensor(40), torch.tensor(20)),
                torch.tensor(1e3 + 0j),
            ),
            dim=(1, 2, 3),
        ).real
    ),
}


def subject(m: ModuleType):
    g = torch.Generator().manual_seed(0)
    image = torch.rand(SHAPE, generator=g)
    weight = (image > 0.5).float()
    return m.Subject(
        input=m.ScalarImage(tensor=image),
        target=m.ScalarImage(tensor=image.clone()),
        weight=m.LabelMap(tensor=weight),
    )


def seeded(fn: Callable[[], object]) -> Callable[[], object]:
    def run() -> object:
        torch.manual_seed(1234)
        return fn()

    return run


def tensor_of(result: object) -> torch.Tensor:
    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, list):
        return torch.stack([tensor_of(r) for r in result])
    return result["input"].data  # a Subject


def parity(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape:
        return f"differs: shape {tuple(a.shape)} vs {tuple(b.shape)}"
    if torch.equal(a, b):
        return "bitwise"
    gap = (a.double() - b.double()).abs().max().item()
    return "allclose" if gap <= 1e-5 else f"differs: max {gap:.3g}"


def patch_ops(m: ModuleType) -> dict[str, Callable[[], object]]:
    sub = subject(m)
    dataset = m.SubjectsDataset([subject(m) for _ in range(4)])
    uniform = m.data.UniformSampler(PATCH)
    weighted = m.data.WeightedSampler(PATCH, "weight")
    grid = m.data.GridSampler(sub, PATCH, patch_overlap=(16, 16, 8))

    def aggregate() -> torch.Tensor:
        aggregator = m.data.GridAggregator(grid, overlap_mode="hann")
        for i in range(0, len(grid), 4):
            batch = [grid[j] for j in range(i, min(i + 4, len(grid)))]
            data = torch.stack([b["input"].data for b in batch])
            locations = torch.stack([torch.as_tensor(b[m.LOCATION]) for b in batch])
            aggregator.add_batch(data, locations)
        return aggregator.get_output_tensor()

    def queue_fill() -> list:
        queue = m.Queue(
            dataset, max_length=16, samples_per_volume=4, sampler=uniform, num_workers=0
        )
        return [queue[i] for i in range(16)]

    return {
        "SubjectsDataset[i]": lambda: dataset[0],
        "UniformSampler x8": lambda: list(uniform(sub, 8)),
        "WeightedSampler x8": lambda: list(weighted(sub, 8)),
        "GridSampler all": lambda: [grid[i] for i in range(len(grid))],
        "GridAggregator hann": aggregate,
        "Queue 16 patches": queue_fill,
    }


def build(m: ModuleType) -> dict[str, Callable[[], object]]:
    ops: dict[str, Callable[[], object]] = {}
    for name, factory in TRANSFORMS.items():
        try:
            transform = factory(m)
        except Exception as exc:
            ops[name] = exc
            continue
        ops[name] = (lambda t: lambda: t(subject(m)))(transform)
    try:
        ops.update(patch_ops(m))
    except Exception as exc:
        ops["patch ops"] = exc
    return ops


def main() -> None:
    args = parse_args(__doc__)
    pin_one_thread()
    rec = Recorder("backend_pair", resolve_device(args.device))
    kw = {"on_cuda": False, "warmup": args.warmup, "reps": args.reps}
    built = {name: build(m) for name, m in BACKENDS.items()}
    base = bench(lambda: subject(torchio), **kw)
    rec.add("subject build (subtract)", str(SHAPE), base)
    for op in built["torchio"]:
        outputs = {}
        for backend, ops in built.items():
            fn = ops.get(op)
            if fn is None or isinstance(fn, Exception):
                print(f"{backend + ':' + op:<51} SKIPPED {type(fn).__name__}: {fn}")
                continue
            try:
                outputs[backend] = tensor_of(seeded(fn)())
                rec.add(f"{backend}:{op}", str(SHAPE), bench(seeded(fn), **kw))
            except Exception as exc:
                print(f"{backend + ':' + op:<51} FAILED {type(exc).__name__}: {exc}")
        if op in KERNEL_ROWS and "volumes" in outputs and "torchio" in outputs:
            kernel_op, impl = KERNEL_ROWS[op]
            fn = with_kernel(built["volumes"][op], kernel_op, impl)
            label = f"volumes[{kernel_op}={impl}]:{op}"
            rec.add(label, str(SHAPE), bench(seeded(fn), **kw))
            print(f"{'parity:' + label:<51} {parity(outputs['torchio'], tensor_of(seeded(fn)()))}")
        if op in FLOOR:
            x = subject(torchio)["input"].data
            rec.add(
                f"floor:{op}", "bare tensor, x1 image", bench(seeded(lambda: FLOOR[op](x)), **kw)
            )
        if len(outputs) == 2:
            print(f"{'parity:' + op:<51} {parity(outputs['torchio'], outputs['volumes'])}")


if __name__ == "__main__":
    main()
