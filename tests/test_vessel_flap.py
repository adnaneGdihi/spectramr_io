"""A flap in a vessel: the shares of the section, no flow through it but by its tears, and one flow in all."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import divergence, through
from spectramr_io.vessel_flap import Flap, offset_of_share
from spectramr_io.vessel_net import Grid, VesselNet, solve
from spectramr_io.vessel_path import Path

GRID = Grid((101, 27, 27), (-13.0, -13.0, -50.0), (1.0, 1.0, 1.0))
TEARS = ((40.0, 10.0), (100.0, 10.0))


def torn(tears=TEARS, false_share=0.6, thickness_mm=1.5, **kw):
    bent = Path([[0.0, 0.0, -70.0], [0.4, 0.0, 0.0], [0.0, 0.0, 70.0]], 11.0)
    flap = Flap("a", 20.0, 120.0, false_share, tears=tears, thickness_mm=thickness_mm, **kw)
    return VesselNet({"a": bent}, flaps=(flap,))


def by_side(flow, place):
    """What crosses ``place`` in the true and in the false lumen."""
    a, n = flow.cells.along_mm, flow.next[2, 1]
    here = (a < place) & (n >= 0) & (a[n] >= place)
    out = flow.speed[2, 1] / flow.reference_mm2
    return [float(out[here & (flow.cells.flap.side == k)].sum()) for k in (1, 2)]


@pytest.mark.parametrize("share", [0.2, 0.5, 0.8])
def test_a_chord_cuts_its_share_off_a_circle(share):
    h = offset_of_share(share)
    assert (math.acos(h) - h * math.sqrt(1 - h * h)) / math.pi == pytest.approx(share, abs=1e-6)


def test_both_lumens_have_their_share_of_the_section():
    flow = solve(torn(thickness_mm=0.2), GRID, "cpu", profile="plug")
    middle = (flow.cells.at[:, 2] - 50).abs() < 5
    false = float((flow.cells.flap.side[middle] == 2).double().mean())
    assert false == pytest.approx(0.6, abs=0.04)


@pytest.mark.parametrize("profile", ["plug", "laminar"])
def test_blood_goes_through_the_tears_and_none_is_lost(profile):
    flow = solve(torn(), GRID, "cpu", profile=profile)
    a = flow.cells.along_mm
    assert float(divergence(flow)[(a > 5) & (a < 135)].abs().max()) < 1e-8
    np.testing.assert_allclose(through(flow, "a", [10, 45, 70, 95, 130]), 1.0, atol=1e-8)
    true, false = by_side(flow, 70.0)
    assert true + false == pytest.approx(1.0, abs=1e-8)
    assert 0.1 < false < 0.9
    # Before the first tear the false lumen is a dead end.
    assert abs(by_side(flow, 34.0)[1]) < 0.25 * false


def test_without_a_tear_the_false_lumen_is_at_rest():
    flow = solve(torn(tears=()), GRID, "cpu", profile="plug")
    assert abs(by_side(flow, 70.0)[1]) < 1e-9
    assert by_side(flow, 70.0)[0] == pytest.approx(1.0, abs=1e-8)
    speed = flow.unit.norm(dim=0)
    assert float(speed[flow.cells.flap.side == 2].max()) < 1e-6


@pytest.mark.parametrize(
    ("kw", "why"),
    [({"false_share": 1.0}, "false_share"), ({"tears": ((150.0, 5.0),)}, "a tear lies"), ({"to_mm": 5.0}, "from_mm < to_mm")],
)
def test_a_flap_that_cannot_be_is_refused(kw, why):
    with pytest.raises(ValueError, match=why):
        Flap(**({"part": "a", "from_mm": 20.0, "to_mm": 120.0} | kw))


def test_a_flap_of_no_part_and_one_past_its_end_are_refused():
    path = Path([[0, 0, -20], [0.1, 0, 0], [0, 0, 20]], 10.0)
    with pytest.raises(ValueError, match="a flap needs one of the parts"):
        VesselNet({"a": path}, flaps=(Flap("b", 1.0, 9.0),))
    with pytest.raises(ValueError, match="mm long"):
        solve(VesselNet({"a": path}, flaps=(Flap("a", 1.0, 90.0),)), GRID, "cpu", profile="plug")
