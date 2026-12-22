"""Write ``degrade_volume_noise_golden.npz`` for ``test_degrade_volume_noise.py`` from the owner's
volume noise (``degradations/volume/noise.py``) through ``apply_degradation(..., geometry=...)``.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``. The owner's draws are
recorded where they are made: ``per_sample_normal_pair`` in ``volume/noise.py``, and every
``torch.rand`` call for ``emi`` (positions, amplitudes, one row block per sample) and ``spike``
(one block per sample).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation
from spectramr.infrastructure.physics.degradations.volume import noise

HERE = Path(__file__).parent
SEED = 20261221
SHAPE = (2, 2, 3, 9, 8)
MODES = {"ms": AcquisitionMode.MULTISLICE_2D, "vol": AcquisitionMode.VOLUME_3D}
AXES = ("complex_gaussian", "rician", "emi", "resolution_snr", "spike")
REAL_INPUT = ("complex_gaussian", "rician", "emi")


def record(axis, x, theta, geom):
    """The owner's output and its draws, by the native draw names."""
    normals, uniforms = [], []
    pair, rand = noise.per_sample_normal_pair, torch.rand

    def spy_pair(*a, **k):
        out = pair(*a, **k)
        normals.extend(out)
        return out

    def spy_rand(*a, **k):
        out = rand(*a, **k)
        uniforms.append(out.reshape(-1))
        return out

    noise.per_sample_normal_pair, torch.rand = spy_pair, spy_rand
    try:
        y = apply_degradation(axis, x, theta, SEED, geometry=geom)
    finally:
        noise.per_sample_normal_pair, torch.rand = pair, rand
    draws = {}
    if normals:
        names = ("eta1", "eta2") if axis == "rician" else ("re", "im")
        draws = {n: v.reshape(-1) for n, v in zip(names, normals, strict=True)}
    elif axis == "emi" and uniforms:
        draws = {"pos": uniforms[0], "amp": uniforms[1], "rows": torch.cat(uniforms[2:])}
    elif axis == "spike" and uniforms:
        draws = {"rand": torch.cat(uniforms)}
    return y, draws


def main() -> None:
    rng = np.random.default_rng(7)
    z = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    z[..., 2:7, 2:6] += 3.0
    xc = torch.from_numpy(z.astype(np.complex64))
    out = {"x": xc.numpy(), "x_real": xc.abs().numpy()}
    for axis in AXES:
        for mode_id, mode in MODES.items():
            if axis == "spike" and mode_id == "ms":
                continue
            geom = AcquisitionGeometry(mode, (3.0, 1.0, 1.0))
            cases = [("x", t) for t in (0.0, 0.6, 1.0)]
            if axis in REAL_INPUT:
                cases.append(("x_real", 0.6))
            for src, theta in cases:
                y, draws = record(axis, torch.from_numpy(out[src].copy()), theta, geom)
                key = f"{axis}|{mode_id}|{src}|{theta}"
                out[f"{key}|y"] = y.numpy()
                for name, v in draws.items():
                    out[f"{key}|draw|{name}"] = v.numpy().astype(np.float32)
    np.savez_compressed(HERE / "degrade_volume_noise_golden.npz", **out)


if __name__ == "__main__":
    main()
