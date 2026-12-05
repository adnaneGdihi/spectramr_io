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
from gen_degrade_signal_golden import MASTER, THETAS, inputs
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations.blocks import volume_fields
from spectramr.infrastructure.physics.degradations.catalogue import (
    flow_vessels,
    metal_chemistry,
    receive_common,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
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
    ("respiratory_motion", "vox", {}, ("t0",), TWO),
    ("respiratory_motion", "vox_ro", {"si_axis": "ro", "ap_axis": "pe"}, ("t0",), ("complex",)),
    ("local_intermittent_motion", "vox", {}, ("block", "rand"), TWO),
)  # fmt: skip
#: (axis, variant) -> the geometry's voxel_mm (slice, pe, ro); the others run with None.
VOXEL = {
    ("respiratory_motion", "vox"): (3.0, 1.5, 0.8),
    ("respiratory_motion", "vox_ro"): (3.0, 1.5, 0.8),
    ("local_intermittent_motion", "vox"): (3.0, 0.7, 1.3),
}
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
#: Ops reading a named input (``degrade_into(inputs=...)``), each array recorded in the golden.
INPUT_OPS = (
    ("physics_registry", "flow_ghosts", "vmap_b", {}, flow_vessels, "per_sample_rand", ("rand",),
     ALL),
    ("physics_registry", "flow_ghosts", "vmap_c", {}, flow_vessels, "per_sample_rand", ("rand",),
     TWO),
    ("physics_registry", "correlated_coil_noise", "cov", {}, receive_common,
     "per_sample_normal_pair", ("re", "im"), TWO),
    ("physics_registry", "chemical_shift", "ffmap", {}, None, None, (), ALL),
)  # fmt: skip
INPUT_SHAPE = (2, 3, 16, 12)


def given_inputs() -> dict:
    rng = np.random.default_rng(5)
    b, c, h, w = INPUT_SHAPE
    a = rng.standard_normal((c, c)) + 1j * rng.standard_normal((c, c))
    return {
        ("flow_ghosts", "vmap_b"): {
            "vessel_map": rng.uniform(-0.2, 1.2, (b, 1, h, w)).astype(np.float32)
        },
        ("flow_ghosts", "vmap_c"): {
            "vessel_map": rng.uniform(0.0, 1.0, (1, c, h, w)).astype(np.float32)
        },
        ("correlated_coil_noise", "cov"): {
            "coil_covariance": 5.0 * (a @ a.conj().T + c * np.eye(c))
        },
        ("chemical_shift", "ffmap"): {
            "fat_fraction_map": rng.uniform(0.0, 1.0, (b, 1, h, w)).astype(np.float32)
        },
    }


#: The rest of family iv (``degrade_catalogue_field_golden.npz``), inputs as ``given_inputs``.
FIELD = (
    ("physics_registry", "chemical_shift_phase", "default", {}, volume_fields, "per_sample_rand",
     ("rand",), ALL),
    ("physics_registry", "chemical_shift_phase", "low", {"b0_T": 1.5, "fat_fraction": 0.4,
     "sigma_ppm": None, "max_te_sweep": 0.5}, volume_fields, "per_sample_rand", ("rand",), TWO),
    ("physics_registry", "chemical_shift_phase", "fmap", {}, None, None, (), TWO),
    ("physics_registry", "magic_angle", "default", {}, torch, "rand", ("rand",), ALL),
    ("physics_registry", "magic_angle", "wide", {"collagen_fraction": 0.6, "te": 30.0,
     "t2_magic": 50.0}, torch, "rand", ("rand",), TWO),
    ("physics_registry", "magic_angle", "brain", {"tissue_class": "brain"}, None, None, (), TWO),
    ("physics_registry", "magic_angle", "fg", {}, torch, "rand", ("rand",), TWO),
)  # fmt: skip
FIELD_SHAPE = (2, 2, 16, 12)


def field_inputs() -> dict:
    rng = np.random.default_rng(6)
    b, _, h, w = FIELD_SHAPE
    return {
        ("magic_angle", "fg"): {
            "foreground_mask": (rng.uniform(0.0, 1.0, (b, 1, h, w)) > 0.3).astype(np.float32)
        },
        ("chemical_shift_phase", "fmap"): {
            "fat_map": rng.uniform(0.0, 1.0, (b, 1, h, w)).astype(np.float32)
        },
    }


#: Family iv's transmit ops (``degrade_catalogue_transmit_golden.npz``).
TRANSMIT = (
    ("physics_registry", "b1_transmit", "default", {}, volume_fields, "per_sample_rand", ("rand",),
     ALL),
    ("physics_registry", "b1_transmit", "vox", {}, volume_fields, "per_sample_rand", ("rand",), TWO),
    ("physics_registry", "b1_transmit", "gre", {"sequence": "gre", "fa_deg": 30.0}, volume_fields,
     "per_sample_rand", ("rand",), ("complex",)),
    ("physics_registry", "b1_transmit", "ernst", {"sequence": "spoiled_gre", "fa_deg": 60.0,
     "tr_ms": 20.0, "t1_ms": 800.0}, volume_fields, "per_sample_rand", ("rand",), ("complex",)),
    ("physics_registry", "b1_transmit", "tse", {"sequence": "tse", "kappa_peak": 0.3},
     volume_fields, "per_sample_rand", ("rand",), ("complex",)),
    ("physics_registry", "b1_transmit", "kmap", {}, None, None, (), ("complex", "real",
     "nonfinite")),
    ("physics_registry", "b1_transmit", "kmap_c", {"sequence": "gre", "fa_deg": 70.0}, None, None,
     (), ("complex",)),
    ("physics_registry", "metal_artifact", "default", {}, metal_chemistry, "per_sample_rand",
     ("rand", "z0"), ALL),
    ("physics_registry", "metal_artifact", "vox", {}, metal_chemistry, "per_sample_rand",
     ("rand", "z0"), TWO),
    ("physics_registry", "metal_artifact", "gre", {"gradient_echo": True, "te_ms": 20.0},
     metal_chemistry, "per_sample_rand", ("rand", "z0"), TWO),
    ("physics_registry", "metal_artifact", "strong", {"b0_T": 7.0, "readout_bw_hz_per_px": 100.0,
     "rf_bandwidth_hz": 400.0, "max_radius_mm": 3.0}, metal_chemistry, "per_sample_rand",
     ("rand", "z0"), ("complex",)),
    ("physics_registry", "dielectric_b1", "default", {}, None, None, (), ALL),
    ("physics_registry", "dielectric_b1", "vox", {"b0_T": 7.0}, None, None, (), TWO),
    ("physics_registry", "dielectric_b1", "gre", {"b0_T": 7.0, "eps_r": 80.0, "sequence": "gre",
     "fa_deg": 45.0, "standing_wave_amplitude": 0.3}, None, None, (), ("complex",)),
)  # fmt: skip
TRANSMIT_SHAPE = (2, 2, 12, 10)
TRANSMIT_VOXEL = {
    ("b1_transmit", "vox"): (3.0, 1.2, 0.9),
    ("dielectric_b1", "vox"): (5.0, 8.0, 9.0),
    ("metal_artifact", "vox"): (2.0, 0.8, 0.9),
    ("dielectric_b1", "gre"): (2.0, 6.0, 7.0),
}


def transmit_inputs() -> dict:
    rng = np.random.default_rng(7)
    b, c, h, w = TRANSMIT_SHAPE
    return {
        ("b1_transmit", "kmap"): {
            "kappa_map": rng.uniform(0.6, 1.4, (b, 1, h, w)).astype(np.float32)
        },
        ("b1_transmit", "kmap_c"): {
            "kappa_map": rng.uniform(0.6, 1.4, (1, c, h, w)).astype(np.float32)
        },
    }


#: Family vi (``degrade_catalogue_geometry_golden.npz``).
GEOMETRY = (
    ("physics_registry", "geometric_warp", "default", {}, torch, "rand", ("rand",), ALL),
    ("physics_registry", "geometric_warp", "m3", {"n_modes": 3, "max_amplitude_px": 3.0}, torch,
     "rand", ("rand",), TWO),
)  # fmt: skip
GEOMETRY_SHAPE = (2, 2, 14, 11)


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
        voxel = VOXEL.get((axis, variant))
        arrays[f"voxel__{axis}__{variant}"] = np.array(json.dumps(voxel))
        geometry = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=voxel)
        bound = SOURCES["physics_registry"].bind(axis, dict(kwargs), {})
        for kind in kinds:
            for theta in THETAS:
                log: list[torch.Tensor] = []
                with recorded_rand(log), torch.no_grad():
                    out = bound.run(xs[kind].clone(), theta, MASTER, geometry=geometry, inputs={})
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
    kspace.write("degrade_catalogue_inputs_golden.npz", INPUT_OPS, INPUT_SHAPE, given_inputs())
    kspace.write("degrade_catalogue_field_golden.npz", FIELD, FIELD_SHAPE, field_inputs())
    kspace.write("degrade_catalogue_geometry_golden.npz", GEOMETRY, GEOMETRY_SHAPE)
    kspace.write(
        "degrade_catalogue_transmit_golden.npz",
        TRANSMIT,
        TRANSMIT_SHAPE,
        transmit_inputs(),
        TRANSMIT_VOXEL,
    )
