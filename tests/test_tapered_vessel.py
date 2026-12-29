"""Vessels that taper: continuity along a cone, and nothing new where the radius does not change."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import divergence, through
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import Grid, VesselNet, solve
from spectramr_io.vessel_path import Path, along, cells_across

GRID = Grid((41, 31, 31), (-15.0, -15.0, -20.0), (1.0, 1.0, 1.0))
LINE = [[0.0, 0.0, z] for z in (-40.0, -10.0, 10.0, 40.0)]
CONE = Path(LINE, 6.0, [1.0, 1.0, 1.75, 1.75])


def cells():
    y, x = torch.meshgrid(*[torch.arange(31, dtype=torch.float64) - 15.0] * 2, indexing="ij")
    return y, x, np.arange(41) - 20.0, (1.0, 1.0, 1.0)


def test_a_scale_of_one_changes_no_bit():
    plain, one = Path(LINE, 6.0), Path(LINE, 6.0, np.ones(4))
    jet = Jet("a", 0.4, centre_mm=40.0, length_mm=20.0)
    for use in (None, jet):
        a, b = (along(p, *cells(), profile="laminar", jet=use) for p in (plain, one))
        assert torch.equal(a.cells, b.cells)
        torch.testing.assert_close(a.unit, b.unit, rtol=0, atol=1e-6)
        a, b = (solve(VesselNet({"a": p}, jets=(jet,) if use else ()), GRID, "cpu", profile="laminar") for p in (plain, one))
        assert torch.equal(a.speed, b.speed)


@pytest.mark.parametrize("profile", ["laminar", "plug"])
def test_the_speed_in_a_cone_goes_as_one_over_its_section(profile):
    flow = solve(VesselNet({"a": CONE}), GRID, "cpu", profile=profile)
    assert float(divergence(flow)[(flow.cells.along_mm > 5) & (flow.cells.along_mm < 75)].abs().max()) < 1e-8
    np.testing.assert_allclose(through(flow, "a", [15, 30, 40, 50, 65]), 1.0, atol=1e-8)
    z = flow.cells.at[:, 2].numpy() - 20.0
    middle = (flow.cells.at[:, 0] == 15) & (flow.cells.at[:, 1] == 15)
    speed = flow.unit[2, middle].numpy()
    wide = CONE.scale_at(z[middle] + 40.0)
    # A cone is no straight tube, and blood enters over the first cells of the net.
    far = (np.abs(z[middle]) > 14.0) & (np.abs(z[middle]) < 36.0)
    np.testing.assert_allclose((speed * wide**2)[far], 1.0, atol=0.06)


def test_one_path_carries_its_flow_through_a_cone():
    tube, plain = (along(p, *cells(), profile="laminar") for p in (CONE, Path(LINE, 6.0)))
    layer = tube.cells // 31**2
    carried, want = (
        torch.bincount(t.cells // 31**2, weights=t.unit[2].double(), minlength=41).numpy() for t in (tube, plain)
    )
    np.testing.assert_allclose(carried, want, rtol=0.005)
    np.testing.assert_allclose(want[8:33], math.pi * 36.0 / 2, rtol=0.005)
    # Its wall leans outwards, and so does the blood beside it.
    x = tube.cells % 31 - 15.0
    here = (layer == 20) & (x > 5)
    assert bool((tube.unit[0, here] > 0).all())


def test_the_least_and_the_widest_place_count():
    assert CONE.widest_mm == 10.5
    assert VesselNet({"a": CONE}).least_mm() == {"a": 12.0}
    assert cells_across(CONE, (-40.0, 40.0), (1.0, 1.0, 1.0)) == cells_across(Path(LINE, 6.0), (-40.0, 40.0), (1.0, 1.0, 1.0))
    assert VesselNet({"a": CONE}).record()["parts"]["a"][2] == [1.0, 1.0, 1.75, 1.75]


@pytest.mark.parametrize("scale", [[1.0], [1.0, 1.0, 0.0, 1.0], [1.0, math.nan, 1.0, 1.0]])
def test_a_wrong_scale_is_refused(scale):
    with pytest.raises(ValueError, match="scale must be 4 positive numbers"):
        Path(LINE, 6.0, scale)
