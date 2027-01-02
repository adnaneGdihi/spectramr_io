"""The golden cases of the transmit, contrast and parallel-imaging volume axes, shared by the host
test and the CUDA test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GOLDEN = np.load(Path(__file__).parent / "goldens" / "degrade_volume_contrast_golden.npz")
FIELDS = ("axis", "sid", "tag", "mode", "src", "theta", "options", "inputs")
CASES = [
    {"key": f"{i:03d}", **dict(zip(FIELDS, c, strict=True))}
    for i, c in enumerate(json.loads(str(GOLDEN["cases"])))
]
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.25]},
    "vol": {"mode": "volume_3d", "voxel_mm": [3.0, 1.0, 1.25]},
}
# The axes that run in the input's own dtype: a real image keeps its sign.
KEEP_REAL = {
    "b1_transmit",
    "dielectric_b1",
    "field_contrast",
    "imperfect_fat_sat",
    "imperfect_inversion",
}
COMPLEX = {"gfactor_noise", "pi_residual_aliasing", "sar_limited_flip"}


def case_id(c) -> str:
    return "-".join(str(c[k]) for k in ("axis", "tag", "sid", "mode", "src", "theta"))


def arguments(c):
    """The call of case ``c``: input, options, inputs, the owner's draws and its output."""
    inputs = {n: GOLDEN[f"in|{c['sid']}|{c['axis']}|{c['tag']}|{n}"] for n in c["inputs"]}
    prefix = f"{c['key']}|draw|"
    draws = {k[len(prefix) :]: GOLDEN[k] for k in GOLDEN.files if k.startswith(prefix)}
    options = {k: tuple(v) if isinstance(v, list) else v for k, v in c["options"].items()}
    x = GOLDEN[f"{c['src']}|{c['sid']}"]
    return x, options or None, inputs or None, draws or None, GOLDEN[f"{c['key']}|y"]


def relmax(a, b) -> float:
    a, b = a.astype(np.complex128), b.astype(np.complex128)
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)
