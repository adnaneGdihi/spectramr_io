"""Spherical deconvolution of planted crossing fibres: peak angles, response, refusals."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _diffusion import DEVICES, compartments, device, rotation, table
from spectramr_io import diffusion
from spectramr_io.diffusion.sphere import harmonics, hemisphere

B, G = table(shells=(3000.0,), directions=64)
SHARP = np.array([1.7e-3, 0.3e-3, 0.3e-3])


def fibre(direction):
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    return SHARP[1] * np.eye(3) + (SHARP[0] - SHARP[1]) * np.outer(d, d)


def angle(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return np.degrees(np.arccos(min(abs(float(a @ b)), 1.0)))


def response_of(dev):
    """Single fibres in random directions."""
    axes = [rotation(s)[:, 0] for s in range(40)]
    y = np.stack([compartments(B, G, [1.0], [fibre(a)]) for a in axes], 1)
    return diffusion.fibre_response(torch.tensor(y, device=device(dev)), B, G, voxel_count=40)


@pytest.mark.parametrize("dev", DEVICES)
def test_harmonics_are_orthonormal(dev):
    d = device(dev)
    dirs = torch.tensor(hemisphere(20000), device=d)
    y = harmonics(dirs, 8)
    gram = (y.T @ y) * (2 * np.pi / len(dirs))
    want = torch.eye(y.shape[1], device=d) / 2  # the hemisphere holds half of each even function
    assert float((gram - want).abs().max()) < 5e-3


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("crossing", [90.0, 60.0])
def test_crossing_fibres_are_found(dev, crossing):
    response = response_of(dev)
    rng = np.random.default_rng(int(crossing))
    a = rotation(7)[:, 0]
    other = rotation(7)[:, 1]
    b = np.cos(np.radians(crossing)) * a + np.sin(np.radians(crossing)) * other
    clean = compartments(B, G, [0.5, 0.5], [fibre(a), fibre(b)])
    noisy = np.abs(clean[:, None] + rng.normal(0, 1000 / 40, (len(B), 20)))
    y = torch.tensor(np.concatenate([clean[:, None], noisy], 1), device=device(dev))
    fod = diffusion.csd(y, B, G, response)
    found = diffusion.peaks(fod).cpu().numpy()
    errors, spurious = [], 0
    for v in range(found.shape[-1]):
        size = np.linalg.norm(found[:, :, v], axis=1)
        strong = found[size > 0.3 * size.max(), :, v]
        spurious += len(strong) != 2
        errors += [min(angle(p, t) for p in strong) for t in (a, b)]
    print(f"crossing {crossing}: mean {np.mean(errors):.1f} deg, max {np.max(errors):.1f}, "
          f"wrong count {spurious} of {found.shape[-1]}")  # fmt: skip
    assert angle(found[0, :, 0], a) < 6 or angle(found[0, :, 0], b) < 6
    assert np.median(errors) < 6 and spurious <= 3


def test_refusals():
    response = response_of("cpu")
    y = torch.ones(len(B), 2)
    with pytest.raises(ValueError, match="one shell"):
        two = table()
        diffusion.csd(torch.ones(len(two[0]), 2), *two, response)
    with pytest.raises(ValueError, match="response"):
        diffusion.csd(y, B, G, response, lmax=6)
    with pytest.raises(ValueError, match="even harmonic"):
        diffusion.peaks(torch.zeros(10, 2))
