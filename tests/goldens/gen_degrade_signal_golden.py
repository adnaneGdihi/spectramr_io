"""Write ``degrade_signal_golden.npz`` for ``test_degrade_signal.py`` from the Python owners.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_degrade_signal_golden.py``.
Each op runs through the loader's binder (``SOURCES[source].bind(...).run``), the path the
Sim2Rank transform takes. The owners' draws are recorded where they are made: the
``per_sample_*`` helpers in the consuming registry modules, and ``torch.randn`` / ``torch.rand``
for the core library, which draws from its own generator.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations.catalogue import receive_adc
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.slice2d import fields, noise

HERE = Path(__file__).parent
MASTER = 20261205
SHAPE = (2, 2, 9, 6)
THETAS = (0.0, 0.37, 0.7, 1.0)
GEOM = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
#: (source, axis, where its draws are made, the attribute, the draw names in call order)
OPS = (
    ("physics_registry", "complex_gaussian", noise, "per_sample_normal_pair", ("re", "im")),
    ("physics_registry", "rician", noise, "per_sample_normal_pair", ("eta1", "eta2")),
    ("physics_registry", "bias", fields, "per_sample_rand", ("rand",)),
    ("physics_registry", "receiver_gain_drift", receive_adc, "per_sample_rand", ("rand",)),
    ("physics_registry", "adc_clipping", None, None, ()),
    ("physics_registry", "adc_quantization", None, None, ()),
    ("core_library", "gaussian_noise", torch, "randn", ("re", "im")),
    ("core_library", "rician_noise", torch, "randn", ("re", "im")),
    ("core_library", "bias_field", torch, "rand", ("rand",)),
    ("core_library", "gamma", torch, "rand", ("rand",)),
    ("core_library", "contrast", torch, "rand", ("rand",)),
)


@contextlib.contextmanager
def recorded(module, name, log):
    if module is None:
        yield
        return
    names = (name,) if isinstance(name, str) else name
    reals = {n: getattr(module, n) for n in names}

    def wrapper(real):
        def wrap(*a, **k):
            r = real(*a, **k)
            log.extend(r if isinstance(r, tuple) else (r,))
            return r

        return wrap

    for n, real in reals.items():
        setattr(module, n, wrapper(real))
    try:
        yield
    finally:
        for n, real in reals.items():
            setattr(module, n, real)


def inputs(shape=SHAPE):
    g = torch.Generator().manual_seed(5)
    z = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)) * 3
    z.view(-1)[0] = complex(-0.0, 0.0)
    z.view(-1)[5] = 0
    r = torch.randn(shape, generator=g).abs() * 4
    r.view(-1)[7] = -1.5  # a signed entry: the loader warns but passes it
    bad = z.clone()
    bad.view(-1)[3] = complex(float("nan"), 1.0)
    bad.view(-1)[11] = complex(float("inf"), -2.0)
    return {"complex": z, "real": r, "nonfinite": bad, "nonfinite_real": bad.real.contiguous()}


#: Ops whose non-finite case is informative (no FFT spreads it over the whole sample).
NONFINITE = {"rician", "bias", "bias_field", "gamma"}


def main() -> None:
    xs = inputs()
    arrays: dict[str, np.ndarray] = {
        "meta__torch": np.array(torch.__version__),
        "meta__master": np.array(MASTER),
    }
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    for source, axis, module, attr, names in OPS:
        bound = SOURCES[source].bind(axis, {}, {})
        kinds = ["complex", "real"] + (["nonfinite", "nonfinite_real"] if axis in NONFINITE else [])
        for kind in kinds:
            for theta in THETAS:
                log: list[torch.Tensor] = []
                with recorded(module, attr, log), torch.no_grad():
                    out = bound.run(xs[kind].clone(), theta, MASTER, geometry=GEOM, inputs={})
                case = f"{source}__{axis}__{kind}__{theta}"
                arrays[f"out__{case}"] = out.numpy()
                if names == ("rand",) and log:
                    log = [torch.cat([t.reshape(-1) for t in log])]  # core: one rand(1) per scalar
                if len(log) > len(names):
                    raise RuntimeError(f"{case}: {len(log)} draws recorded, expected {names}")
                for name, t in zip(names, log, strict=False):
                    arrays[f"draw__{case}__{name}"] = t.reshape(-1).to(torch.float32).numpy()
    path = HERE / "degrade_signal_golden.npz"
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes", len(arrays), "arrays")


if __name__ == "__main__":
    main()
