"""Diseases of the aorta: their size, that no blood is lost, the speeds and drops they make, and what is refused."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, divergence, through
from spectramr_io import aorta_anatomy as aa
from spectramr_io import aorta_disease as ad
from spectramr_io.net_volume import stack_grid
from spectramr_io.vessel_anatomy import aortic_net
from spectramr_io.vessel_disease import Plaque, paint_diseased_net
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import Grid, lumen, solve

SMALL = Grid((4, 4, 4), (0.0, 0.0, 0.0), (2.5, 2.5, 2.5))
CHEST = [d for d in ad.DISEASES if d != "abdominal_aneurysm"]


def healthy(**kw):
    return aa.thoracic_net(body(step=5.0, slices=3)[0].record, **kw)


@pytest.mark.parametrize("severity", [0.0, 1.0])
@pytest.mark.parametrize("disease", CHEST)
def test_no_blood_is_lost(disease, severity):
    net = ad.diseased_aorta(healthy(), disease, severity).net
    flow, path = solve(net, SMALL, "cpu", profile="plug"), net.parts["aorta"]
    a, end = flow.cells.along_mm, path.places_mm[-1]
    inside = (flow.cells.part == 0) & (a > 8) & (a < end - 8)
    assert float(divergence(flow)[inside].abs().max()) < 1e-8
    below = 1.0 - (16.0 + 7.6 + 8.7) / 99.3
    np.testing.assert_allclose(through(flow, "aorta", [30, 60, 300, end - 15]), [1, 1, below, below], atol=1e-6)


def test_the_collaterals_carry_what_the_narrow_isthmus_does_not():
    sick = ad.diseased_aorta(healthy(), "coarctation", 1.0)
    flow = solve(sick.net, SMALL, "cpu", profile="plug")
    carried, below = flow.carried(), 1.0 - (16.0 + 7.6 + 8.7) / 99.3
    beside = sum(carried[n] for n in sick.record["collaterals"])
    assert 0.01 < beside < 0.2
    assert float(through(flow, "aorta", [sick.record["at_mm"]])[0]) == pytest.approx(below - beside, abs=1e-3)
    assert ad.diseased_aorta(healthy(), "coarctation", 0.2).record["collaterals"] == []


def peak(disease, severity, share=0.999):
    """The systolic speed in cm/s that all but ``1 - share`` of the cells stay below, of 5.6 l/min."""
    layers = body(step=3.0, slices=101)
    net = aa.thoracic_net(layers[0].record)
    sick = ad.diseased_aorta(net, disease, severity)
    flow = ad.aorta_flow(ad.paint_aorta(layers, sick), sick, aa.aortic_speeds(net), frames=1)
    top = aa.aortic_speeds(net).systolic_cm_s
    return top * float(flow.unit.double().norm(dim=0).quantile(share))


@pytest.mark.parametrize(
    ("disease", "low", "high"),
    [("coarctation", (150, 250), (250, 450)), ("valve_stenosis", (180, 300), (400, 600)), ("bicuspid_valve", (130, 220), (250, 380))],
)
def test_a_narrow_place_is_fast(disease, low, high):
    a, b = peak(disease, 0.0), peak(disease, 1.0)
    assert low[0] < a < low[1] and high[0] < b < high[1]
    # The drop 4 v^2 of a severe one lies between 20 and 150 mmHg.
    assert 20 < 4 * (b / 100) ** 2 < 150


def test_a_spindle_has_its_diameter_and_slows_the_blood():
    net = healthy()
    small, large = (ad.diseased_aorta(net, "ascending_aneurysm", s) for s in (0.0, 1.0))
    for sick, wide in ((small, 40.0), (large, 65.0)):
        path = sick.net.parts["aorta"]
        # The bulge makes the axis longer, so its middle lies a little further on.
        near_it = np.abs(path.places_mm - sick.record["at_mm"]) < 25
        place = path.places_mm[near_it][path.scale[near_it].argmax()]
        assert 2 * path.radius_mm * float(path.scale_at(place)) == pytest.approx(wide, abs=0.5)
        cells = lumen(sick.net, SMALL, "cpu")
        near = (cells.part == 0) & ((cells.along_mm - place).abs() < 4)
        area = int(near.sum()) * 2.5**3 / 8.0
        assert 2 * math.sqrt(area / math.pi) == pytest.approx(wide, rel=0.06)


def test_clot_lies_between_the_lumen_and_the_wall_of_an_abdominal_aneurysm():
    layers = body("abdomen", step=2.5, slices=73)
    net = aortic_net(float(layers[0].record["body_size"]))
    clot = []
    for severity in (0.2, 0.9):
        sick = ad.diseased_aorta(net, "abdominal_aneurysm", severity)
        painted = ad.paint_aorta(layers, sick)
        names, labels = painted[0].label_names, torch.stack([m.labels for m in painted])
        mark = torch.stack([m.lesion for m in painted]) > 0
        assert torch.equal(mark, labels == names.index("aortic_clot"))
        said = painted[0].record["vessel_diseases"]["aorta"]
        assert said["wall_ml"] == pytest.approx(float(mark.sum()) * 2.5**3 / 1000)
        clot.append(said["wall_ml"])
        assert sick.outer is not None
        # Around the clot lies no blood of the lumen but within it.
        whole = lumen(sick.outer, stack_grid(painted), "cpu")
        index = stack_grid(painted).flat(whole.at)
        inside = {names[i] for i in labels.view(-1)[index[index >= 0]].unique().tolist()}
        assert inside == {"blood", "aortic_clot"}
    assert 3 < clot[0] < clot[1] < 250


@pytest.mark.parametrize("disease", ["dissection_a", "dissection_b"])
def test_a_flap_parts_the_aorta(disease):
    layers = body(step=2.5)
    net = aa.thoracic_net(layers[0].record)
    sick = ad.diseased_aorta(net, disease, 0.8)
    painted = ad.paint_aorta(layers, sick)
    flap = torch.stack([m.lesion for m in painted]) > 0
    assert 2 < float(flap.sum()) * 2.5**3 / 1000 < 40
    flow = solve(sick.net, stack_grid(painted), "cpu", profile="plug")
    side, a = flow.cells.flap.side, flow.cells.along_mm
    middle = (flow.cells.part == 0) & ((a - 0.5 * (sick.record["from_mm"] + sick.record["to_mm"])).abs() < 10)
    share = float((side[middle] == 2).double().mean())
    assert share == pytest.approx(sick.record["false_share"], abs=0.12)
    speed = flow.unit.norm(dim=0) * aa.aortic_speeds(net).systolic_cm_s
    true, false = (float(speed[middle & (side == k)].median()) for k in (1, 2))
    assert 40 < true < 180 and 10 < false < 0.7 * true  # test_aorta_published has the published ones
    first = sick.record["tears_mm"][0][0]
    assert (first < 60) == (disease == "dissection_a")


def test_what_cannot_be_is_refused():
    net = healthy()
    with pytest.raises(ValueError, match="unknown disease 'gout'"):
        ad.diseased_aorta(net, "gout")
    with pytest.raises(ValueError, match="severity must be"):
        ad.diseased_aorta(net, "coarctation", 1.5)
    with pytest.raises(ValueError, match="needs the aorta of an abdomen"):
        ad.diseased_aorta(net, "abdominal_aneurysm")
    with pytest.raises(ValueError, match="needs the aorta of a thorax"):
        ad.diseased_aorta(aortic_net(), "dissection_b")
    with pytest.raises(ValueError, match="must be wider than the vessel"):
        ad.with_spindle(net, 60.0, 10.0, 50.0)
    with pytest.raises(ValueError, match="no aorta in anatomy 'brain'"):
        ad.paint_aorta(body("brain", step=5.0, slices=3, fov=220.0), ad.DiseasedAorta(net))


def test_a_plaque_goes_into_the_chest():
    layers = body(step=2.5)
    whole = aa.thoracic_net(layers[0].record)
    place = aa.landmarks_mm(whole.parts["aorta"])["descending"]
    net = replace(whole, jets=(Jet("aorta", 0.3, centre_mm=place, length_mm=30.0),))
    chest = aa.cleared_chest(layers, {"thoracic_aorta": net})
    painted = paint_diseased_net(chest, "thoracic_aorta", net, plaques={"aorta": Plaque()})
    mark = torch.stack([m.lesion for m in painted]) > 0
    z = np.nonzero(mark.numpy().any((1, 2)))[0]
    assert mark.sum() * 2.5**3 > 500 and np.ptp(z) * 2.5 < 45
