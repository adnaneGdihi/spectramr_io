"""Subjects and the direct native call the ``sio.Degrade`` tests compare with, for every row of
``sio.degradations()``: an axis added to the native tables is tested with no edit here."""

from __future__ import annotations

import numpy as np
import spectramr_io as sio
import torch

TABLE = sio.degradations()
ROWS = [(s, a, m) for s, axes in TABLE.items() for a, modes in axes.items() for m in modes]
SHAPE = (2, 24, 20, 7)
#: Spacings along (W, H, D); the slices run along D.
SPACING = (1.5, 1.0, 3.0)
AFFINE = torch.diag(torch.tensor([*SPACING, 1.0], dtype=torch.float64))
#: What each mode's geometry is given besides its voxel size.
GEOMETRY = {"multislice_2d": {"slice_thickness_mm": 3.0}, "volume_3d": {}}
#: The options an axis has no default for.
OPTIONS = {"imperfect_inversion": {"ti_ms": 900.0}}
QMAPS = {"qmaps": {"t1": "t1_map", "t2": "t2_map", "pd": "pd_map"}}
#: The core operations that take a statistic over the whole call.
POOLED = {"gaussian_noise", "rician_noise", "contrast"}


def image(data):
    return sio.ScalarImage(tensor=data, affine=AFFINE)


def voxels(seed=0, real=False, shape=SHAPE):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, dtype=torch.complex64, generator=g) * 0.1
    x[:, 5:18, 4:15] += 1.0 + 0.3j
    return x.abs() if real else x


def maps(shape=SHAPE[1:]):
    """Relaxation times in ms and a proton density, smooth over the grid."""
    w = torch.linspace(0, 1, shape[0])[:, None, None].expand(shape)[None].contiguous()
    return {"t1_map": 600 + 900 * w, "t2_map": 50 + 60 * w, "pd_map": 0.5 + 0.5 * w}


def subject(seed=0, real=False, **images):
    held = {"scan": voxels(seed, real), **maps(), **images}
    return sio.Subject(**{k: image(v) for k, v in held.items()}, name=f"s{seed}")


def inputs_of(source, axis, mode):
    return QMAPS if "qmaps" in TABLE[source][axis][mode]["requires"] else {}


def transform(source, axis, mode, theta=0.6, *, pe=-1, **kw):
    kw.setdefault("inputs", inputs_of(source, axis, mode))
    kw.setdefault("axis_kwargs", OPTIONS.get(axis, {}))
    if mode != "slice":
        kw.setdefault("geometry", GEOMETRY[mode])
    return sio.Degrade(axis, theta, source=source, mode=mode, phase_encode_axis=pe,
                       include=["scan"], **kw)  # fmt: skip


def canonical(x, pe, mode):
    """``(C, W, H, D)`` as the kernels' ``(D, C, PE, RO)`` or ``(1, C, D, PE, RO)``."""
    inplane = (1, 2) if pe == -2 else (2, 1)
    if mode == "slice":
        return x.permute(3, 0, *inplane).contiguous()
    return x.permute(0, 3, *inplane)[None].contiguous()


def subject_layout(y, pe, mode):
    """The inverse of :func:`canonical`."""
    if mode == "slice":
        return y.permute(1, 2, 3, 0) if pe == -2 else y.permute(1, 3, 2, 0)
    return y[0].permute(0, 2, 3, 1) if pe == -2 else y[0].permute(0, 3, 2, 1)


def direct(source, axis, mode, sub, theta, seed, *, pe=-1, options=None, arrays=None, run=None):
    """The native call on ``sub["scan"]``, in the subject's layout. ``run`` takes its arguments in
    place of the host entry point."""
    row = TABLE[source][axis][mode]
    options = options or OPTIONS.get(axis)
    w, h, d = SPACING
    voxel = [d, w, h] if pe == -2 else [d, h, w]
    inputs = dict(arrays or {})
    if "voxel_mm" in row["inputs"]:
        inputs["voxel_mm"] = np.array(voxel)
    if "qmaps" in row["requires"]:
        inputs["qmaps"] = {
            k: canonical(sub[v].data, pe, mode).numpy() for k, v in QMAPS["qmaps"].items()
        }
    x = canonical(sub["scan"].data, pe, mode).numpy()
    if run is not None:
        return subject_layout(run(x, options, inputs or None, voxel), pe, mode)
    out = np.empty_like(x)
    if mode == "slice":
        pool = "call" if source == "core_library" and axis in POOLED else None
        sio._native.degrade_into(
            source, axis, x, out, theta, seed, options=options, inputs=inputs or None, pool=pool
        )
    else:
        geometry = {"mode": mode, "voxel_mm": voxel, **GEOMETRY[mode]}
        sio._native.degrade_volume_into(
            axis, x, out, theta, seed, geometry, options, None, inputs or None
        )
    return subject_layout(torch.from_numpy(out), pe, mode)


def applied(out, name="scan"):
    """``(theta, seed)`` the last history entry says ``name`` got."""
    entry = out.get_applied_transforms()[-1]
    return entry.theta[name], entry.seed[name]
