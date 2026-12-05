"""Write the catalogue goldens for ``test_degrade_catalogue.py`` from the Python owners.

Run from the repository root:
``PYTHONPATH=src python native/tests/goldens/gen_degrade_catalogue_golden.py``.
Same protocol and keys as ``gen_degrade_kspace_golden.py``. The catalogue's motion axes draw
from ``torch.rand`` directly (a float64 call-level uniform, then ``per_sample_rand``'s rows), so
every ``torch.rand`` is recorded in call order and split by ``names``: a draw whose name is in
``FLOAT64`` keeps the owner's float64; the last name collects every later call.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import gen_degrade_kspace_golden as kspace
import numpy as np
import torch
from gen_degrade_signal_golden import GEOM, MASTER, THETAS, inputs
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations.slice2d import fields
from spectramr.infrastructure.physics.digital_twin import image_geometry

HERE = Path(__file__).parent
ALL = ("complex", "real", "nonfinite", "nonfinite_real")
TWO = ("complex", "real")
FLOAT64 = {"t0", "block"}
MOTION = (
    ("respiratory_motion", "default", {}, ("t0",), ALL),
    ("respiratory_motion", "exhale", {"reference": "exhale", "n_states": 5}, ("t0",), TWO),
    ("respiratory_motion", "ro", {"si_axis": "ro", "ap_axis": "pe", "peak_ap_scale": 0.3}, ("t0",), TWO),
    ("respiratory_motion", "shift", {"peak_ap_scale": 0.0}, ("t0",), TWO),
    ("respiratory_motion", "sinus", {"trace": "sinusoid", "n_states": 4, "period_s": 3.0}, ("t0",), ("complex",)),
    ("local_intermittent_motion", "default", {}, ("block", "rand"), ALL),
    ("local_intermittent_motion", "wide", {"max_block_fraction": 1.0, "peak_mm": 4.0}, ("block", "rand"), TWO),
)  # fmt: skip
FILES = {"degrade_catalogue_motion_golden.npz": (MOTION, (2, 2, 16, 12))}
#: Ops whose draws a named helper makes: ``gen_degrade_kspace_golden.write``'s tuples.
FIELD_WARPS = (
    ("physics_registry", "b0_geometric_distortion", "default", {}, image_geometry,
     "per_sample_randn", ("randn",), ALL),
    ("physics_registry", "b0_geometric_distortion", "epi", {"sequence": "epi", "dwell_time": 2e-4},
     image_geometry, "per_sample_randn", ("randn",), TWO),
    ("physics_registry", "b0_geometric_distortion", "s", {"b0_strength": 0.5}, image_geometry,
     "per_sample_randn", ("randn",), ("complex",)),
    ("physics_registry", "chemical_shift", "default", {}, None, None, (), ALL),
    ("physics_registry", "chemical_shift", "phys", {"b0_T": 3.0, "bw_per_pixel_hz": 200.0,
     "fat_fraction": 0.4}, None, None, (), TWO),
    ("physics_registry", "b0_drift", "default", {}, None, None, (), ALL),
    ("physics_registry", "b0_drift", "epi", {"sequence": "epi", "esp_s": 0.0007}, None, None, (),
     TWO),
    ("physics_registry", "susceptibility", "default", {}, fields, "per_sample_randn", ("randn",),
     ALL),
    ("physics_registry", "susceptibility", "axial", {"slice_plane": "axial", "b0_axis": "x"},
     fields, "per_sample_randn", ("randn",), TWO),
)  # fmt: skip
HELPER_FILES = {"degrade_catalogue_fieldwarp_golden.npz": (FIELD_WARPS, (2, 1, 20, 12))}


@contextlib.contextmanager
def recorded_rand(log):
    real = torch.rand

    def wrap(*a, **k):
        r = real(*a, **k)
        log.append(r)
        return r

    torch.rand = wrap
    try:
        yield
    finally:
        torch.rand = real


def write(file: str, ops, shape) -> None:
    xs = inputs(shape)
    arrays: dict[str, np.ndarray] = {
        "meta__torch": np.array(torch.__version__),
        "meta__master": np.array(MASTER),
    }
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    for axis, variant, kwargs, names, kinds in ops:
        arrays[f"opts__{axis}__{variant}"] = np.array(json.dumps(kwargs))
        bound = SOURCES["physics_registry"].bind(axis, dict(kwargs), {})
        for kind in kinds:
            for theta in THETAS:
                log: list[torch.Tensor] = []
                with recorded_rand(log), torch.no_grad():
                    out = bound.run(xs[kind].clone(), theta, MASTER, geometry=GEOM, inputs={})
                case = f"physics_registry__{axis}__{variant}__{kind}__{theta}"
                arrays[f"out__{case}"] = out.numpy()
                if len(log) > len(names):
                    k = len(names) - 1
                    log = [*log[:k], torch.cat([t.reshape(-1) for t in log[k:]])]
                for name, t in zip(names, log, strict=False):
                    t = t.reshape(-1)
                    keep = torch.float64 if name in FLOAT64 else torch.float32
                    if t.dtype != keep:
                        raise RuntimeError(f"{case}: draw {name} is {t.dtype}, expected {keep}")
                    arrays[f"draw__{case}__{name}"] = t.numpy()
    path = HERE / file
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes", len(arrays), "arrays")


if __name__ == "__main__":
    for file, (ops, shape) in FILES.items():
        write(file, ops, shape)
    for file, (ops, shape) in HELPER_FILES.items():
        kspace.write(file, ops, shape)
