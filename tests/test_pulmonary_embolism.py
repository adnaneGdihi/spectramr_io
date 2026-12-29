"""A clot in an artery of the lungs: a defect in the blood, less flow through it and less perfusion behind it."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _aorta import body, divergence, through
from spectramr_io.aorta_anatomy import pulmonary_net
from spectramr_io.lung_regions import lung_mask, scaled_by_regions
from spectramr_io.net_volume import stack_grid
from spectramr_io.pulmonary_embolism import embolised, paint_embolism, perfusion_behind
from spectramr_io.vessel_net import VesselNet, solve


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_clot_fills_the_artery_and_takes_its_blood(side):
    layers = body(step=2.5)
    net = pulmonary_net(layers[0].record)
    volumes, shares = [], []
    for severity in (0.0, 1.0):
        sick = embolised(net, side, severity)
        painted = paint_embolism(layers, sick)
        clot = torch.stack([m.lesion for m in painted]) > 0
        labels = torch.stack([m.labels for m in painted])
        assert torch.equal(clot, labels == painted[0].label_names.index("pulmonary_clot"))
        volumes.append(float(clot.sum()) * 2.5**3 / 1000)
        flow = solve(sick.net, stack_grid(painted), "cpu", profile="plug")
        # In the clot, before the first branch.
        mid = float(through(flow, f"pulmonary_{side}", [22.0])[0])
        want = sick.record["perfusion"][side] * {"right": 0.54, "left": 0.46}[side]
        assert mid == pytest.approx(want, abs=1e-3)
        shares.append(mid)
        for lobe, v in flow.ends.items():
            if lobe.startswith(f"pulmonary_{side}"):
                assert v == pytest.approx(net.outflow[lobe] * sick.record["perfusion"][side], abs=1e-6)
        path = flow.net.parts[f"pulmonary_{side}"]
        inside = (flow.cells.along_mm > 8) & (flow.cells.along_mm < path.places_mm[-1] - 8)
        inside &= flow.cells.part == list(net.parts).index(f"pulmonary_{side}")
        assert float(divergence(flow)[inside].abs().max()) < 1e-8
    assert 1 < volumes[0] < volumes[1] < 20 and shares[1] < 0.5 * shares[0]


def test_the_lung_behind_the_clot_has_less_blood_and_the_other_more():
    layers = body(step=2.5)
    m = layers[len(layers) // 2]
    sick = embolised(pulmonary_net(m.record), "right", 0.8)
    blood, lung = scaled_by_regions(m, perfusion_behind(sick), "blood"), lung_mask(m, "test")
    x = (torch.arange(m.pd.shape[1]) + 0.5) * 2.5 - 210.0
    right, left = (lung & (side.expand_as(lung)) for side in (x < -30, x > 30))
    said = sick.record["perfusion"]
    assert torch.allclose(blood[right], torch.tensor(said["right"]).float())
    assert torch.allclose(blood[left], torch.tensor(said["left"]).float())
    assert said["right"] < 0.5 < 1 < said["left"]
    # The output of the heart stays.
    assert 0.54 * said["right"] + 0.46 * said["left"] == pytest.approx(1.0)


def test_what_is_no_embolism_is_refused():
    net = pulmonary_net(body(step=5.0, slices=3)[0].record)
    with pytest.raises(ValueError, match="side must be"):
        embolised(net, "middle")
    with pytest.raises(ValueError, match="severity must be"):
        embolised(net, "left", 2.0)
    with pytest.raises(ValueError, match="needs the net of pulmonary_net"):
        embolised(VesselNet({"aorta": net.parts["pulmonary_trunk"]}), "left")
