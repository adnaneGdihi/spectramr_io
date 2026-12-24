"""Write ``degrade_volume_receive_golden.npz`` for ``test_degrade_volume_receive.py`` from the
owner's receive chain (``catalogue/receive_adc.py``, ``receive_noise.py``) through
``apply_degradation(..., geometry=...)``. The draws of the drawing axes are replayed from the
owner's generators and recorded beside each output.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import _generator
from spectramr.infrastructure.physics.degradations.catalogue.receive_common import (
    control_generator,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    LineOrder,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair, per_sample_rand

HERE = Path(__file__).parent
SEED = 20261222
THETA = 0.7
SHAPE = (2, 4, 3, 16, 12)
MODES = {
    "ms": AcquisitionGeometry(AcquisitionMode.MULTISLICE_2D, None),
    "vol": AcquisitionGeometry(AcquisitionMode.VOLUME_3D, None),
    "centric": AcquisitionGeometry(AcquisitionMode.VOLUME_3D, None, line_order=LineOrder.CENTRIC),
}
DEV = torch.device("cpu")


def _normals(shape):
    re, im = per_sample_normal_pair(*shape, generator=_generator(DEV, SEED), device=DEV)
    return {"re": re.numpy(), "im": im.numpy()}


def _uniform(*shape):
    g = control_generator(DEV, SEED)
    return per_sample_rand(*shape, generator=g, device=DEV).numpy()


def draws_of(axis, options):
    b, c, d, h, w = SHAPE
    if axis == "receiver_gain_drift":
        return {"rand": _uniform(b, 2)}
    if axis == "coil_dropout":
        return {"rand": _uniform(b, c + 1)}
    if axis == "emi_burst":
        n_burst = min(math.ceil(0.2 * d * h), max(1, math.ceil(THETA * 0.2 * d * h - 1e-9)))
        return {"start": _uniform(b), **_normals((b, c, n_burst, w))}
    if axis == "correlated_coil_noise" or options.get("noise_sigma"):
        return _normals(SHAPE)
    return {}


CASES = {
    "adc_clipping": ("adc_clipping", {}),
    "adc_quantization": ("adc_quantization", {}),
    "antialias_rolloff": ("antialias_rolloff", {}),
    "antialias_noise": ("antialias_rolloff", {"noise_sigma": 0.1}),
    "receiver_gain_drift": ("receiver_gain_drift", {}),
    "coil_dropout": ("coil_dropout", {}),
    "coil_dropout_partial": ("coil_dropout", {"mode": "partial"}),
    "emi_burst": ("emi_burst", {}),
    "correlated_coil_noise": ("correlated_coil_noise", {}),
}


def main() -> None:
    rng = np.random.default_rng(7)
    z = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    z[..., 4:11, 3:9] += 3.0
    x = z.astype(np.complex64)
    out = {"x": x, "seed": np.int64(SEED), "theta": np.float64(THETA)}
    for case, (axis, options) in CASES.items():
        for mode, geom in MODES.items():
            # Injected anti-alias noise is per-slice k-space noise only.
            if case == "antialias_noise" and mode != "ms":
                continue
            y = apply_degradation(
                axis, torch.from_numpy(x), THETA, SEED, geometry=geom, **options
            ).numpy()
            out[f"{case}__{mode}"] = y
            print(case, mode, float(np.abs(y - x).max()))
        for name, value in draws_of(axis, options).items():
            out[f"draw__{case}__{name}"] = value
    np.savez_compressed(HERE / "degrade_volume_receive_golden.npz", **out)


if __name__ == "__main__":
    main()
