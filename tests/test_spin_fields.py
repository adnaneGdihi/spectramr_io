"""An object that moves through uneven B0 and receive fields, against points that see the fields at their places."""

import dataclasses

import numpy as np
import pytest
import test_spin_motion
import torch
from _moving_spins import signal
from _pulse_helpers import FOV, GRE, N, sequence
from test_spin_motion import SCANNER, T1, T2, apart, blob, flips, path, played, smooth_object

#: Times over which the object moves by up to 2 mm between the pulse and the echo.
SLOW = {**GRE, "tr_ms": 60.0, "te_ms": 25.0, "dummies": 1}
#: Cells per pixel: B0 is linear between cells, which leaves an error that falls with the square of their size.
FINE = 8


def bent(x, y):
    """Hz: 20 at 25 mm from the middle, growing with the square, and a slope across."""
    return 20.0 * (x**2 + y**2) / 0.025**2 + 900.0 * y


def coil(x, y):
    """A coil whose size and phase change over the object."""
    return np.exp(-((x - 0.05) ** 2 + y**2) / 2 / 0.04**2 + 25j * y)


def lattice(n=16, layers=48):
    """The middles of a grid over the object, 15 mm along z. The sum over it of what is smooth is exact but for
    aliasing, so few points do."""
    a, b = (np.arange(n) + 0.5) / n - 0.5, (np.arange(layers) + 0.5) / layers - 0.5
    x, y, z = (
        v.ravel()
        for v in np.meshgrid(0.012 + 0.064 * a, -0.017 + 0.064 * a, 0.015 * b, indexing="ij")
    )
    weight = blob(x, y) * (0.064 / 0.005) ** 2 / 4 * 3.0 / len(x)
    keep = weight > 1e-4 * weight.max()
    return np.stack([x, y, z], 1)[keep], weight[keep]


@pytest.mark.parametrize("kind", ["b0", "coil"])
def test_an_object_that_moves_sees_the_field_of_every_place(monkeypatch, kind):
    monkeypatch.setattr(test_spin_motion, "OS", FINE)
    m = smooth_object()
    c = ((np.arange(N * FINE) + 0.5) / FINE - 0.5 - N // 2) * FOV[0] / N * 1e-3
    x, y = c[None], c[:, None]
    if kind == "b0":
        scanner = dataclasses.replace(SCANNER, b0_hz=torch.tensor(bent(x, y), dtype=torch.float32))
        seen = {"hz": lambda r: bent(r[:, 0], r[:, 1])}
    else:
        maps = torch.tensor(coil(x, y), dtype=torch.complex64)[None]
        scanner = dataclasses.replace(SCANNER, coil_maps=maps)
        seen = {"coil": lambda r: coil(r[:, 0], r[:, 1])}
    seq, way = sequence("gradient_echo", **SLOW), path("in_plane")
    points, weights = lattice()

    def at(t):
        turn, shift = way.at([t])
        return points @ turn[0].T + shift[0] * 1e-3

    want = signal(seq, 1.5, at, weights, T1, T2, flips(seq), **seen) / N
    got = played(seq, m, scanner, path=way)
    assert apart(got, want) < 0.005
