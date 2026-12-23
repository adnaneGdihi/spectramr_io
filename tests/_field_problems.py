"""Exact phantoms of the field-map tests and the challenge volume, read from
``$SPECTRAMR_DATABASES`` and never stored here."""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from _data_roots import DB

CHALLENGE = Path(DB) / "external/qsm_challenge_2/extracted/Stage1"
#: Proton, MHz/T, and the field of the challenge, as its own reconstruction script has them.
GYRO, FIELD = 42.7747892, 7.0


def gan_mri(module):
    root = os.environ.get("SPECTRAMR_ROOT")
    if root and f"{root}/src" not in sys.path:
        sys.path.append(f"{root}/src")
    try:
        return importlib.import_module(f"spectramr.infrastructure.physics.{module}")
    except ImportError as e:
        pytest.skip(f"needs gan_mri's src: {e}")


def complex_of(x):
    """A real field as the complex64 data the methods take."""
    return torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))


def spheres(shape=(32, 40, 36), seed=0):
    """``(chi, mask)``: a few spheres of susceptibility inside an ellipsoid."""
    g = np.random.default_rng(seed)
    axes = [torch.linspace(-1, 1, n) for n in shape]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    mask = ((z / 0.8) ** 2 + (y / 0.8) ** 2 + (x / 0.8) ** 2 < 1).float()
    chi = torch.zeros(shape)
    for _ in range(5):
        cz, cy, cx = g.uniform(-0.35, 0.35, 3)
        chi[(z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 < g.uniform(0.02, 0.08)] += float(
            g.uniform(-0.2, 0.3)
        )
    return chi * mask, mask


def challenge(sim="Sim1"):
    """``(field_ppm, chi, mask)`` of the in-silico QSM challenge 2.0, the field direction on the
    first axis."""
    nib = pytest.importorskip("nibabel")
    at = CHALLENGE / sim
    if not at.is_dir():
        pytest.skip("needs qsm_challenge_2 under $SPECTRAMR_DATABASES")
    load = lambda p: torch.from_numpy(  # noqa: E731
        np.asarray(nib.load(p).dataobj, dtype=np.float32).transpose(2, 0, 1).copy()
    )
    freq = load(at / "Frequency.nii.gz")
    mask = (load(at / "MaskBrainExtracted.nii.gz") > 0).float()
    chi = load(CHALLENGE / f"{sim}GT/Chi.nii.gz")
    return freq / (GYRO * FIELD), chi, mask


def nrmse(x, truth, mask):
    """The challenge's figure: per cent, both demeaned inside the mask."""
    m = mask > 0
    a, b = x[m].double(), truth[m].double()
    a, b = a - a.mean(), b - b.mean()
    return float(100 * (a - b).norm() / b.norm())
