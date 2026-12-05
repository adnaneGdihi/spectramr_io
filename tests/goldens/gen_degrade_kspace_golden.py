"""Write ``degrade_kspace_golden.npz`` for ``test_degrade_kspace.py`` from the Python owners.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_degrade_kspace_golden.py``.
The k-space families (coils, lines and sampling, motion and phase) through the loader's binder,
as ``gen_degrade_signal_golden.py`` does, on four coils so coil axes have coils to drop. A case
key is ``source__axis__variant__kind__theta``; ``opts__axis__variant`` holds the variant's
axis kwargs as JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from gen_degrade_signal_golden import GEOM, MASTER, THETAS, inputs, recorded
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations.catalogue import receive_adc
from spectramr.infrastructure.physics.digital_twin import rf_interference

HERE = Path(__file__).parent
SHAPE = (2, 4, 8, 6)
#: (source, axis, variant, kwargs, where its draws are made, the attribute, draw names, kinds)
OPS = (
    ("physics_registry", "coil_dropout", "full", {"mode": "full"}, receive_adc,
     "per_sample_rand", ("rand",), ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "coil_dropout", "partial", {"mode": "partial"}, receive_adc,
     "per_sample_rand", ("rand",), ("complex", "real")),
    ("physics_registry", "nyquist_ghost", "default", {}, None, None, (), ("complex", "real")),
    ("physics_registry", "partial_fourier", "default", {}, None, None, (), ("complex", "real")),
    ("physics_registry", "cartesian_undersamp", "default", {}, torch, "randperm", ("perm",),
     ("complex", "real")),
    ("physics_registry", "spike", "default", {}, rf_interference, "per_sample_rand", ("rand",),
     ("complex", "real")),
    ("physics_registry", "spike", "p03", {"probability": 0.3}, rf_interference,
     "per_sample_rand", ("rand",), ("complex", "real")),
)  # fmt: skip


def main() -> None:
    xs = inputs(SHAPE)
    arrays: dict[str, np.ndarray] = {
        "meta__torch": np.array(torch.__version__),
        "meta__master": np.array(MASTER),
    }
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    for source, axis, variant, kwargs, module, attr, names, kinds in OPS:
        arrays[f"opts__{axis}__{variant}"] = np.array(json.dumps(kwargs))
        bound = SOURCES[source].bind(axis, dict(kwargs), {})
        for kind in kinds:
            for theta in THETAS:
                log: list[torch.Tensor] = []
                with recorded(module, attr, log), torch.no_grad():
                    out = bound.run(xs[kind].clone(), theta, MASTER, geometry=GEOM, inputs={})
                case = f"{source}__{axis}__{variant}__{kind}__{theta}"
                arrays[f"out__{case}"] = out.numpy()
                if len(log) > len(names):
                    raise RuntimeError(f"{case}: {len(log)} draws recorded, expected {names}")
                for name, t in zip(names, log, strict=False):
                    arrays[f"draw__{case}__{name}"] = t.reshape(-1).to(torch.float32).numpy()
    path = HERE / "degrade_kspace_golden.npz"
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes", len(arrays), "arrays")


if __name__ == "__main__":
    main()
