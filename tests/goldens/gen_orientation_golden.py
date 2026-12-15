"""Freeze nibabel's ``io_orientation`` / ``aff2axcodes`` on the affines where core's and nibabel's
axis assignment can differ, into ``io_orientation.npz`` (variants ``aff``, ``ornt``, ``codes``).

Run: ``source gan_mri/.venv/bin/activate; python tests/goldens/gen_orientation_golden.py``.
A dropped axis is ``-`` in ``codes`` and NaN in ``ornt``. Consumed by ``test_orientation_pin.py``;
``core/orientation_tests.rs`` pins the same affines (inline) against core's own answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _golden import save  # noqa: E402

VERSIONS = f"nibabel={nib.__version__} scipy={scipy.__version__} numpy={np.__version__}"


def _aff(rzs, t=(1.0, 2.0, 3.0)) -> np.ndarray:
    a = np.eye(4)
    a[:3, :3] = rzs
    a[:3, 3] = t
    return a


def _rot_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot(axis, deg: float) -> np.ndarray:
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    t = np.deg2rad(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def affines() -> dict[str, np.ndarray]:
    return {
        "contested": _aff([[0.3, 0, 0], [0.954, 1, 0], [0, 0, 1]]),
        "oblique30": _aff(_rot_z(30.0) @ np.diag([1.5, 2.0, 2.5])),
        # two input axes compete for one output axis: strongest-first and input order disagree
        "oblique_conflict": _aff(_rot((1, -1, 2), 80.0)),
        "flip": _aff(np.diag([-1.0, 1.0, -2.0])),
        "identity": np.eye(4),
        # columns 0 and 1 differ by 1e-9: the zoom-normalised block has a ~7e-10 singular value
        "near_singular": _aff([[1, 1, 0], [0, 1e-9, 0], [0, 0, 1]]),
        "flat": _aff(np.diag([1.0, 1.0, 0.0])),
    }


def main() -> None:
    outs: dict[str, dict[str, np.ndarray]] = {"aff": {}, "ornt": {}, "codes": {}}
    for name, a in affines().items():
        outs["aff"][name] = a
        outs["ornt"][name] = nib.orientations.io_orientation(a)
        outs["codes"][name] = np.array(["-" if c is None else c for c in nib.aff2axcodes(a)], "U1")
    print(save("io_orientation", {}, outs, VERSIONS))


if __name__ == "__main__":
    main()
