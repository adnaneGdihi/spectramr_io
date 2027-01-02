"""The owner's torch outputs of the field and geometry volume axes (``volume/fields_b0.py``,
``fields_maps.py``, ``geometric.py``, ``magic_angle.py``) with the draws that made them, for
``test_degrade_volume_field_maps.py``, which also calls :func:`owner` where spectraMR is installed.

The owner's ``torch.rand``/``randn``/``multinomial`` results are recorded as it runs and laid out
as the native draws (``field_maps/*.rs``); a multinomial centre becomes the uniform in the middle of
its bin of the support's cumulative weight.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``: writes
``degrade_volume_field_maps_golden.npz``.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEED = 20270102
MAX_PATCHES = 512
MS = {"mode": "multislice_2d"}
MS_MM = {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.2], "slice_thickness_mm": 2.2}
VOL = {"mode": "volume_3d"}
VOL_MM = {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.5]}
PLAIN = [({}, g) for g in (MS, MS_MM, VOL, VOL_MM)]
#: axis -> (options, geometry) variants.
CASES = {
    "b0": [*PLAIN, ({"max_strength": 0.4}, MS_MM), ({"strength": 0.7}, VOL)],
    "b0_geometric_distortion": [
        *PLAIN,
        ({"max_b0_strength": 0.5, "dwell_time": 2e-05}, VOL_MM),
        ({"b0_strength": 0.3}, MS),
    ],
    "bias": [*PLAIN, ({"max_log_b": 1.1}, VOL_MM)],
    "susceptibility": [
        *PLAIN,
        ({"max_dropout_pct": 0.9}, {**VOL_MM, "b0_axis": "pe"}),
        ({}, {**MS_MM, "b0_axis": "ro"}),
    ],
    "coil_miscal": [*PLAIN, ({"max_relative_error": 0.3}, MS_MM)],
    "geometric_warp": [*PLAIN, ({"max_amplitude_px": 2.5, "n_modes": 2}, VOL_MM)],
    "gradient_nonlinearity": [*PLAIN, ({"max_severity": 0.0003}, VOL_MM)],
    "magic_angle": [
        *PLAIN,
        ({"collagen_fraction": 0.8, "te": 30.0, "t2_base": 12.0, "t2_magic": 25.0}, VOL_MM),
        ({"collagen_fraction": 0.05}, MS),
    ],
    "concomitant_phase": [
        ({}, MS_MM),
        ({}, VOL_MM),
        ({"b0_T": 0.05, "max_gradient_mT_per_m": 40.0, "duration_ms": 12.0}, VOL_MM),
    ],
}


def image(shape, seed=3):
    """An object on a dim background, complex64."""
    rng = np.random.default_rng(seed)
    z = 0.02 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    h, w = shape[-2:]
    block = (slice(None),) * 3 + (slice(h // 5, h - h // 6), slice(w // 6, w - w // 5))
    z[block] += 1.0 + 0.4j + 0.3 * rng.standard_normal(z[block].shape)
    return z.astype(np.complex64)


@contextmanager
def _recorded():
    import torch

    log = []
    own = {n: getattr(torch, n) for n in ("rand", "randn", "multinomial")}
    normal_ = torch.Tensor.normal_

    def spy(name):
        def call(*a, **k):
            y = own[name](*a, **k)
            weights = a[0].numpy().copy() if name == "multinomial" else None
            log.append((name, y.numpy().copy(), weights))
            return y

        return call

    def normal(self, *a, **k):
        y = normal_(self, *a, **k)
        log.append(("randn", y.numpy().copy(), None))
        return y

    for n in own:
        setattr(torch, n, spy(n))
    torch.Tensor.normal_ = normal
    try:
        yield log
    finally:
        for n, f in own.items():
            setattr(torch, n, f)
        torch.Tensor.normal_ = normal_


def _bin_middle(weights, idx):
    """The uniforms whose target is the middle of voxel ``idx`` of the support's running weight."""
    sup = (weights.astype(np.float32) - np.float32(1e-12)).astype(np.float64)
    top = np.cumsum(sup)
    return (top[idx] - 0.5 * sup[idx]) / top[-1]


def _layout(axis, log, b):
    """The recorded draws as ``{name: flat float32}``, empty for the identity."""
    if not log:
        return {}
    if axis == "magic_angle":
        normals, uniforms = [], []
        for s in range(b):
            (_, n, _), (_, wave, _), (_, idx, weights), (_, radii, _) = log[4 * s : 4 * s + 4]
            pick, rad = np.zeros(MAX_PATCHES), np.zeros((MAX_PATCHES, 3))
            pick[: idx.size] = _bin_middle(weights, idx)
            rad[: idx.size] = radii
            normals.append(n)
            uniforms += [wave, pick, rad.ravel()]
        out = {"randn": normals, "rand": uniforms}
    else:
        rows = [v.ravel() for _, v, _ in log]
        if axis == "b0_geometric_distortion":  # the coefficients, then the coarse grids
            rows = [v for s in range(b) for v in (rows[s], rows[b + s])]
        out = {log[0][0]: rows}
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


class DelegatedError(RuntimeError):
    """The owner ran ``spectramr_io`` for the axis, so its output is no reference."""


@contextmanager
def _torch_only():
    from spectramr_io import _native

    run = _native.degrade_volume_into

    def refuse(axis, *_a, **_k):
        raise DelegatedError(
            f"spectraMR runs {axis} on spectramr_io: it is no longer a torch reference"
        )

    _native.degrade_volume_into = refuse
    try:
        yield
    finally:
        _native.degrade_volume_into = run


def owner(axis, x, theta, geom, options=None, **inputs):
    """``(y, draws)`` of the owner's torch ``axis`` on ``x``; :class:`DelegatedError` without one."""
    import torch
    from spectramr.infrastructure.physics.degradations.geometry import (
        AcquisitionGeometry,
        AcquisitionMode,
    )
    from spectramr.infrastructure.physics.degradations.registry import apply_degradation

    g = dict(geom)
    mode, voxel = AcquisitionMode(g.pop("mode")), g.pop("voxel_mm", None)
    own = AcquisitionGeometry(mode, voxel and tuple(voxel), **g)
    kw = {k: torch.from_numpy(v) for k, v in inputs.items()} | (options or {})
    with _recorded() as log, _torch_only():
        y = apply_degradation(axis, torch.from_numpy(x.copy()), theta, SEED, geometry=own, **kw)
    return y.numpy(), _layout(axis, log, x.shape[0])


def main() -> None:
    out, names = {"seed": np.int64(SEED)}, []
    shapes = {"odd": (2, 1, 5, 9, 11), "even": (1, 2, 4, 12, 8)}
    for sid, shape in shapes.items():
        out[f"x_{sid}"] = image(shape)
    for axis, variants in CASES.items():
        for i, (options, geom) in enumerate(variants):
            for sid, theta in (("odd", 1.0), ("even", 0.5)):
                key = f"{axis}|{i}|{sid}|{theta}"
                y, draws = owner(axis, out[f"x_{sid}"], theta, geom, options)
                out[f"y|{key}"] = y
                out |= {f"d|{key}|{n}": v for n, v in draws.items()}
                names.append(key)
                print(key, float(np.abs(y - out[f"x_{sid}"]).max()))
    out["cases"] = np.array(names)
    np.savez_compressed(HERE / "degrade_volume_field_maps_golden.npz", **out)


if __name__ == "__main__":
    main()
