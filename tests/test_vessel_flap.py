"""A flap in a vessel: the shares of the section, no flow through it but by its tears, and one flow in all."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import divergence, through
from spectramr_io.vessel_flap import Flap, offset_of_share
from spectramr_io.vessel_flow import Vessel
from spectramr_io.vessel_net import Grid, VesselNet, solve
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_waves import wave_of_groups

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
    [({"false_share": 1.0}, "false_share"), ({"tears": ((150.0, 5.0),)}, "a tear lies"), ({"to_mm": 5.0}, "from_mm < to_mm"),
     ({"tear_loss_mm": -1.0}, "tear_loss_mm"), ({"tears": TEARS, "swing": 0.5}, "tears that cost pressure")],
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


def test_a_tear_that_costs_pressure_leaves_the_false_lumen_less():
    free, dear = (solve(torn(tear_loss_mm=v), GRID, "cpu", profile="plug") for v in (0.0, 300.0))
    assert by_side(dear, 70.0)[1] < 0.6 * by_side(free, 70.0)[1]
    assert sum(by_side(dear, 70.0)) == pytest.approx(1.0, abs=1e-8)


def test_blood_leaves_the_false_lumen_by_the_tears_alone():
    # The last tear ends just before the flap does, where the false lumen is a sliver of cells.
    flow = solve(torn(tears=((40.0, 10.0), (113.0, 12.0)), tear_loss_mm=300.0), GRID, "cpu", profile="plug")
    side, n = flow.cells.flap.side, flow.next
    past = (n >= 0) & (side == 2) & (side[n] == 0)
    assert float(flow.speed.abs()[past].sum()) == 0.0


def test_a_branch_across_the_flap_leaves_from_one_lumen():
    main = Path([[0.0, 0.0, -70.0], [0.4, 0.0, 0.0], [0.0, 0.0, 70.0]], 11.0)
    flap = Flap("a", 20.0, 120.0, 0.5, angle_deg=90.0, tears=TEARS, tear_loss_mm=300.0)
    side = Path([[0.4, 0.0, 0.0], [40.0, 3.0, 0.0]], 5.0)
    net = VesselNet({"a": main, "b": side}, outflow={"a": 0.8, "b": 0.2}, flaps=(flap,))
    flow = solve(net, GRID, "cpu", profile="plug")
    cells, n = flow.cells, flow.next
    mouth = (n >= 0) & (cells.part == 1) & (cells.part[n] == 0) & (cells.flap.side == 0)
    assert len(cells.flap.side[n][mouth].unique()) == 1
    assert flow.carried()["b"] == pytest.approx(0.2, abs=1e-6)


def test_the_swing_loses_no_blood_and_turns_the_false_lumen_back():
    flow = solve(torn(tear_loss_mm=300.0, swing=0.5), GRID, "cpu", profile="plug")
    plain = solve(torn(tear_loss_mm=300.0), GRID, "cpu", profile="plug")
    torch.testing.assert_close(flow.by_wave.sum(0), plain.speed)
    a, swing = flow.cells.along_mm, replace(flow, speed=flow.by_wave[-1])
    assert float(divergence(swing)[(a > 5) & (a < 135)].abs().max()) < 1e-8
    np.testing.assert_allclose(through(swing, "a", [10, 45, 70, 95, 130]), 0.0, atol=1e-8)
    waves = wave_of_groups(flow.net, Vessel(100.0, 0.0, (0.0, 0.0, 1.0), "wave", wave=(1.0, 0.0, 0.0, 0.0)), 4)
    assert waves.shape == (2, 4)
    np.testing.assert_allclose(waves.mean(1), 25.0)
    rest = [by_side(replace(flow, speed=v), 70.0) for v in flow.by_wave]
    true, false = (sum(w[2] * r[k] for w, r in zip(waves, rest, strict=True)) for k in (0, 1))
    assert false < 0 < true and true + false == pytest.approx(0.0, abs=1e-6)


def test_flaps_of_one_net_with_two_swings_are_refused():
    net = torn(tear_loss_mm=300.0, swing=0.5)
    with pytest.raises(ValueError, match="one swing"):
        replace(net, flaps=(*net.flaps, replace(net.flaps[0], swing=0.0)))
