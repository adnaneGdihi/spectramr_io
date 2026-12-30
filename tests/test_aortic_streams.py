"""The jet of a valve and the helix of the arch: no flow through a section, no divergence, and the speed that continuity gives."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io.aortic_streams import ArchHelix, ValveJet, helix, through_valve
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path

R, STEP = 12.0, 1.0
STRAIGHT = Path(np.stack([np.zeros(61), np.zeros(61), np.linspace(-1, 119, 61)], 1), R)
BLOCK = (100, 27, 27)


def field(kind, one):
    """The added velocity ``(3, z, y, x)`` on a block of cubes, of a flow of speed 1 along z."""
    z, y, x = (torch.arange(n, dtype=torch.float64) * STEP for n in BLOCK)
    y, x = torch.meshgrid(y - 13.0, x - 13.0, indexing="ij")
    n = math.prod(BLOCK)
    unit = torch.zeros((3, n), dtype=torch.float64)
    unit[2] = 1.0
    flow = SimpleNamespace(cells=torch.arange(n), unit=unit, record={"profile": "plug"})
    more, held = kind(flow, VesselNet({"aorta": STRAIGHT}), one, None, (y, x, z.numpy(), (STEP,) * 3))
    return (more * held).reshape(3, *BLOCK), torch.hypot(x, y)


@pytest.mark.parametrize("tilt", [0.0, 0.9])
def test_a_jet_adds_no_flow_and_has_no_divergence(tilt):
    jet = ValveJet("aorta", 100.0, tilt=tilt)
    v, r = field(through_valve, jet)
    section = math.pi * R**2
    assert float(v[2, 2:].sum((1, 2)).abs().max()) < 0.03 * section
    div = sum(torch.gradient(v[i], dim=d)[0] for i, d in ((0, 2), (1, 1), (2, 0)))
    turn = v.abs().amax()
    inside = div[8:70][:, r < R - 2.5]
    assert float(inside.square().mean().sqrt()) < 0.012 * float(turn)
    # Nothing goes through the wall.
    y, x = torch.meshgrid(*[torch.arange(27.0) - 13.0] * 2, indexing="ij")
    rim = (r > R - 1.0) & (r < R)
    out = ((v[0] * x + v[1] * y) / r)[4:, rim]
    assert float(out.abs().max()) < 0.12


@pytest.mark.parametrize("opening", [60.0, 150.0])
def test_the_blood_in_the_opening_has_the_speed_of_continuity(opening):
    v, _ = field(through_valve, ValveJet("aorta", opening))
    assert float(v[2, 0, 13, 13]) + 1.0 == pytest.approx(math.pi * R**2 / opening, rel=0.02)
    # Beside the jet the blood is slow, and at the end it flows as before.
    assert abs(float(v[2, 0, 13, 24]) + 1.0) < 0.3
    assert float(v[:, 82:].abs().max()) == 0.0


def test_a_tilted_jet_runs_to_one_wall():
    v, _ = field(through_valve, ValveJet("aorta", 130.0, tilt=0.9))
    x = torch.arange(27.0) - 13.0
    fast = v[2].clamp_min(0.0) ** 2
    y0 = (fast.sum(2) * x).sum(1) / fast.sum((1, 2)).clamp_min(1e-9)
    x0 = (fast.sum(1) * x).sum(1) / fast.sum((1, 2)).clamp_min(1e-9)
    aside = torch.hypot(x0, y0)
    assert float(aside[1]) < 0.5
    assert float(aside[30]) > 2.0


def test_the_helix_turns_and_does_not_flow():
    v, _ = field(helix, ArchHelix("aorta", 10.0, 90.0, 0.4))
    assert float(v[2].abs().max()) < 1e-9
    assert float(torch.hypot(v[0], v[1]).max()) == pytest.approx(0.4, rel=0.05)
    div = sum(torch.gradient(v[i], dim=d)[0] for i, d in ((0, 2), (1, 1)))
    assert float(div.abs().max()) < 0.02
    x = torch.arange(27.0) - 13.0
    assert float((v[1, 49] * x - v[0, 49] * x[:, None]).sum()) > 0  # right-handed about +z


@pytest.mark.parametrize("kw", [{"opening_mm2": -1.0}, {"opening_mm2": 90.0, "tilt": 2.0}])
def test_a_wrong_jet_is_refused(kw):
    with pytest.raises(ValueError, match="ValveJet"):
        ValveJet("aorta", **kw)


def test_an_opening_wider_than_the_ring_is_refused():
    with pytest.raises(ValueError, match="not narrower than the ring"):
        field(through_valve, ValveJet("aorta", 500.0))
