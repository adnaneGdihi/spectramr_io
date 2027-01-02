"""Write ``degrade_volume_contrast_golden.npz`` for ``test_degrade_volume_contrast.py`` from the
owner's transmit, contrast and parallel-imaging volume functions (``degradations/catalogue``)
through ``apply_degradation(..., geometry=...)``.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``. The owner's draws are
recorded where they are made: ``per_sample_rand`` of the smooth fields and of the coil maps, and
``per_sample_normal_pair`` of the g-factor noise. The owner solves SENSE in complex64, so its own
rounding grows with the conditioning of the maps; ``y64`` is the same function on the same float32
draws in complex128.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.blocks import volume_fields
from spectramr.infrastructure.physics.degradations.catalogue import recon_sense, sense_core
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation

HERE = Path(__file__).parent
SEED = 20261221
SHAPES = {"a": (2, 2, 3, 9, 8), "odd": (1, 3, 5, 7, 11), "one": (2, 2, 1, 8, 9)}
COILS = {"four": (2, 4, 4, 8, 6)}
MODES = {"ms": AcquisitionMode.MULTISLICE_2D, "vol": AcquisitionMode.VOLUME_3D}
# The owner's functions are one per axis, so both modes are frozen on one shape only.
ONE_MODE = {"odd": "vol", "one": "ms", "four": "vol"}
VOXEL = (3.0, 1.0, 1.25)
DRAWS = {
    "b1_transmit": ("rand",),
    "imperfect_fat_sat": ("rand", "fat"),
    "gfactor_noise": ("csm",),
    "pi_residual_aliasing": ("csm", "eps"),
}
SENSE = ("gfactor_noise", "pi_residual_aliasing")
CAIPI = {"acceleration": [2, 2]}


def _inputs(rng, shape):
    """The map inputs each axis is tried with: ``(axis, tag, options, inputs)``."""
    b, c, d, h, w = shape
    f32 = np.float32

    def t(lo, hi, *s):
        return rng.uniform(lo, hi, s).astype(f32)

    small = {"qmaps.t1": t(400, 2000, 1, 1, d, h, w), "qmaps.t2": t(30, 150, 1, 1, d, h, w)}
    full = {"qmaps.t1": t(400, 2000, b, c, d, h, w), "qmaps.t2": t(30, 150, b, c, d, h, w)}
    pd = {"qmaps.t1": small["qmaps.t1"], "qmaps.pd": t(0.2, 1, b, 1, d, h, w)}
    per_coil = {"qmaps.t1": t(400, 2000, d, h, w), "qmaps.pd": t(0.2, 1, c, d, h, w)}
    maps = (rng.standard_normal((1, c, d, h, w)) + 1j * rng.standard_normal((1, c, d, h, w))) * 0.3
    maps = (maps + np.exp(1j * np.arange(c))[None, :, None, None, None]).astype(np.complex64)
    a = rng.standard_normal((c, c)) + 1j * rng.standard_normal((c, c))
    cov = (a @ a.conj().T).real + np.eye(c) * c
    return [
        ("b1_transmit", "gre", {"sequence": "gre", "fa_deg": 20.0, "tr_ms": 30.0}, {}),
        ("b1_transmit", "map5", {}, {"kappa_map": t(0.5, 1.4, b, 1, d, h, w)}),
        ("b1_transmit", "map4", {}, {"kappa_map": t(0.5, 1.4, c, d, h, w)}),
        ("dielectric_b1", "3T", {"b0_T": 3.0, "sequence": "gre", "fa_deg": 15.0}, {}),
        ("imperfect_fat_sat", "fat", {}, {"fat_map": t(0, 0.4, b, 1, d, h, w)}),
        ("imperfect_fat_sat", "b0", {}, {"b0_map_hz": t(-200, 200, d, h, w)}),
        ("imperfect_inversion", "pd", {"ti_ms": 150.0}, pd),
        ("imperfect_inversion", "coil", {"ti_ms": 900.0}, per_coil),
        ("field_contrast", "small", {"tr_ms": 600.0, "te_ms": 15.0, "b0_T": 3.0}, small),
        ("field_contrast", "full", {"tr_ms": 600.0, "te_ms": 15.0, "b0_T": 3.0}, full),
        ("gfactor_noise", "maps", {}, {"coil_maps": maps, "coil_covariance": cov}),
        ("pi_residual_aliasing", "maps", {}, {"coil_maps": maps, "coil_covariance": cov}),
    ]


PLAIN = (
    "b1_transmit",
    "dielectric_b1",
    "imperfect_fat_sat",
    "sar_limited_flip",
    "gfactor_noise",
    "pi_residual_aliasing",
)


def record(axis, x, theta, geom, options, inputs):
    """The owner's output and its draws, by the native draw names."""
    uniforms, normals = [], []
    owners = [
        (volume_fields, "per_sample_rand", uniforms),
        (sense_core, "per_sample_rand", uniforms),
    ]
    owners.append((recon_sense, "per_sample_normal_pair", normals))
    saved = [getattr(m, n) for m, n, _ in owners]

    def spy(fn, into):
        def run(*a, **k):
            dtype = k.pop("dtype", torch.float32)
            out = fn(*a, **k, dtype=torch.float32)
            into.extend(out if isinstance(out, tuple) else [out])
            return tuple(v.to(dtype) for v in out) if isinstance(out, tuple) else out.to(dtype)

        return run

    kwargs = dict(options)
    for name, v in inputs.items():
        v = torch.from_numpy(v)
        if v.is_complex() and x.is_complex():
            v = v.to(x.dtype)
        if name.startswith("qmaps."):
            kwargs.setdefault("qmaps", {})[name[6:]] = v
        else:
            kwargs[name] = v
    for (m, n, into), fn in zip(owners, saved, strict=True):
        setattr(m, n, spy(fn, into))
    try:
        y = apply_degradation(axis, x, theta, SEED, geometry=geom, **kwargs)
    finally:
        for (m, n, _), fn in zip(owners, saved, strict=True):
            setattr(m, n, fn)
    names = [n for n in DRAWS.get(axis, ()) if not (n == "csm" and "coil_maps" in inputs)]
    draws = dict(zip(names, uniforms, strict=True)) if uniforms else {}
    draws.update(zip(("re", "im"), normals, strict=False))
    return y, draws


def main() -> None:
    rng = np.random.default_rng(7)
    out, cases = {}, []
    for sid, shape in (SHAPES | COILS).items():
        z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        z[..., 2:6, 2:6] += 4.0
        out[f"x|{sid}"] = z.astype(np.complex64)
        # Signed, so that an axis which keeps a real image's sign is told from one that does not.
        out[f"r|{sid}"] = z.real.astype(np.float32)
        with_maps = _inputs(rng, shape)
        if sid in COILS:
            with_maps = [c for c in with_maps if c[0] in SENSE]
            with_maps = [(a, f"caipi-{t}", CAIPI, i) for a, t, _, i in with_maps]
            with_maps += [(a, "caipi", CAIPI, {}) for a in SENSE]
            with_maps.append(
                ("gfactor_noise", "shift0", {"acceleration": [1, 2], "caipi_shift": 0}, {})
            )
            plain = []
        else:
            plain = [(a, "plain", {}, {}) for a in PLAIN]
        for axis, tag, options, inputs in plain + with_maps:
            for name, v in inputs.items():
                out[f"in|{sid}|{axis}|{tag}|{name}"] = v
            for mode_id in [ONE_MODE[sid]] if sid in ONE_MODE else MODES:
                runs = [("x", 1.0), ("r", 0.5)]
                if sid == "a":
                    runs += [("x", 0.5), ("x", 0.0), ("r", 0.0)]
                for src, theta in runs:
                    x = torch.from_numpy(out[f"{src}|{sid}"].copy())
                    geom = AcquisitionGeometry(MODES[mode_id], VOXEL)
                    y, draws = record(axis, x, theta, geom, options, inputs)
                    key = f"{len(cases):03d}"
                    cases.append([axis, sid, tag, mode_id, src, theta, options, sorted(inputs)])
                    out[f"{key}|y"] = y.numpy()
                    if axis in SENSE and theta > 0:
                        wide = x.to(torch.complex128)
                        y64 = record(axis, wide, theta, geom, options, inputs)[0]
                        out[f"{key}|y64"] = y64.numpy().astype(np.complex64)
                    for name, v in draws.items():
                        out[f"{key}|draw|{name}"] = v.numpy().astype(np.float32).reshape(-1)
    out["cases"] = np.array(json.dumps(cases))
    np.savez_compressed(HERE / "degrade_volume_contrast_golden.npz", **out)


if __name__ == "__main__":
    main()
