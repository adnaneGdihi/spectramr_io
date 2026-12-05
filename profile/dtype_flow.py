"""Which dtype comes out of every torchio-surface operation for each dtype that goes in.

A precision set at load time only holds if no transform resets it. Each cell is the output
dtype of the image for one input dtype, under torchio and under data/volumes: ``=`` when the
input dtype is kept, the new dtype when it is changed, or the error. Host-only and untimed;
the device flag is accepted for a uniform CLI.

The second table runs each operation inside a loader chain (``_compose_copying_once``) for every
held precision: a cell reads ``held>compute>served``, the dtype the reader handed over, the dtype
the operation saw inside the chain, and the dtype the chain served to collation.
"""

import warnings

import torch
import torchio
from _harness import parse_args, pin_one_thread
from backend_pair import BACKENDS, TRANSFORMS
from spectramr.data import volumes
from spectramr.data.backend import tio
from spectramr.data.precision import PrecisionPlan, configure_precision
from spectramr.data.transforms.chain_bookkeeping import _compose_copying_once

DTYPES = (torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128)
SHAPE = (1, 24, 24, 12)


def subject(m, dtype: torch.dtype):
    g = torch.Generator().manual_seed(0)
    image = torch.rand(SHAPE, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        image = torch.complex(image, torch.rand(SHAPE, generator=g, dtype=torch.float64))
    return m.Subject(
        input=m.ScalarImage(tensor=image.to(dtype)),
        weight=m.LabelMap(tensor=(image.abs() > 0.5).float()),
    )


def cell(m, factory, dtype: torch.dtype) -> str:
    try:
        sub = subject(m, dtype)
        held = sub["input"].data.dtype
        out = factory(m)(sub)["input"].data.dtype
    except Exception as exc:
        return f"{type(exc).__name__}"
    if held != dtype:
        return f"container:{str(held).removeprefix('torch.')}"
    return "=" if out == dtype else str(out).removeprefix("torch.")


class _Seen(tio.Transform):
    """Records the dtype of ``input`` where it stands in the chain."""

    def __init__(self, seen: list) -> None:
        super().__init__()
        self.seen = seen

    def apply_transform(self, subject):
        self.seen.append(subject["input"].data.dtype)
        return subject


def chain_cell(factory, plan: PrecisionPlan, dtype: torch.dtype) -> str:
    configure_precision(plan)
    seen: list = []
    try:
        out = _compose_copying_once([_Seen(seen), factory(tio)])(subject(tio, dtype))[
            "input"
        ].data.dtype
    except Exception as exc:
        return f"{type(exc).__name__}"
    finally:
        configure_precision(PrecisionPlan())
    return ">".join(str(d).removeprefix("torch.") for d in (dtype, seen[0], out))


def chain_table() -> None:
    # Held dtypes a reader produces in each mode; compute is float32 for a training run.
    plans = {
        "single": (PrecisionPlan("single"), (torch.float32, torch.complex64)),
        "half": (PrecisionPlan("half"), (torch.float16, torch.complex64)),
        "double(data-only)": (
            PrecisionPlan("double", torch.float64),
            (torch.float64, torch.complex128),
        ),
    }
    print(
        f"\n{'operation in a chain':<34}"
        + "".join(f"{m + ' ' + str(d)[6:]:<34}" for m, (_, ds) in plans.items() for d in ds)
    )
    for op, factory in TRANSFORMS.items():
        cells = [chain_cell(factory, plan, d) for plan, ds in plans.values() for d in ds]
        print(f"{op:<34}" + "".join(f"{c:<34}" for c in cells))


def main() -> None:
    parse_args(__doc__)
    pin_one_thread()
    warnings.simplefilter("ignore")
    names = [str(d).removeprefix("torch.") for d in DTYPES]
    print(f"{'operation':<34}" + "".join(f"{n:<22}" for n in names))
    kept = dict.fromkeys(BACKENDS, 0)
    for op, factory in TRANSFORMS.items():
        for backend, m in BACKENDS.items():
            cells = [cell(m, factory, d) for d in DTYPES]
            kept[backend] += sum(c == "=" for c in cells)
            print(f"{backend + ':' + op:<34}" + "".join(f"{c:<22}" for c in cells))
    total = len(TRANSFORMS) * len(DTYPES)
    for backend, n in kept.items():
        print(f"{backend}: input dtype kept in {n} of {total} cells")
    chain_table()
    assert torchio and volumes


if __name__ == "__main__":
    main()
