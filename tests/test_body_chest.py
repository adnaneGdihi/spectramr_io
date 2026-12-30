"""Nets of vessels in the chest of a connected body: they lie on the drawn vessels, flow as in a thorax alone, and refuse what has none."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import aorta_anatomy as aa
from spectramr_io import aorta_disease as ad
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.body_chest import chest_layers
from spectramr_io.connected_body import Body, render_body
from spectramr_io.net_volume import net_cells
from spectramr_io.vessel_volume import vessel_flow

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def stack(seed=1, body=None, **kw):
    how: dict[str, Any] = {
        "matrix": 128, "fov_mm": 384.0, "field_t": 3.0, "plane": "axial", "centre_mm": (3.0, 6.0, 190.0), "slices": 101,
        "slice_mm": 3.0, "oversample": 1,
    }  # fmt: skip
    return render_body(body or Body(seed), **(how | kw))


@pytest.mark.parametrize("phase", [(0.0, 0.0), (1.0, 1.0)])
@pytest.mark.parametrize("seed", [1, 3, 4])
def test_both_circulations_lie_in_the_chest_of_a_body(seed, phase):
    layers = chest_layers(stack(seed, phase=phase))
    record = layers[0].record
    assert record["anatomy"] == "thorax" and len(layers) == 100
    blood = torch.stack([m.labels == m.label_names.index("blood") for m in layers]).flatten()
    nets = {
        "thoracic_aorta": aa.thoracic_net(record),
        "pulmonary_arteries": aa.pulmonary_net(record),
    }
    # The net is wider than the drawn aorta: 0.65 in a thorax alone.
    assert float(blood[net_cells(nets["thoracic_aorta"], layers)].float().mean()) > 0.6
    painted = aa.paint_in_chest(layers, nets)
    held = torch.stack([m.labels == m.label_names.index("blood") for m in painted]).flatten()
    assert all(bool(held[net_cells(net, layers)].all()) for net in nets.values())


@pytest.mark.parametrize("device", DEVICES)
def test_the_aorta_of_a_body_carries_its_shares(device):
    layers = chest_layers(stack(device=device))
    for make in (aa.thoracic_net, aa.whole_aorta_net):
        net = make(layers[0].record)
        flow = vessel_flow(
            aa.paint_in_chest(layers, {"aorta_net": net}),
            frames=2,
            profile="plug",
            speeds={"aorta_net": aa.aortic_speeds(net)},
        )
        carries = flow.record["nets"]["aorta_net"]["carries"]
        assert ("reservoir" in flow.record["nets"]["aorta_net"]) == bool(net.reservoir)
        for name in ("brachiocephalic", "carotid_left", "subclavian_left"):
            assert carries[name] == pytest.approx(net.outflow[name], rel=0.05)


def test_a_sick_aorta_goes_into_a_body():
    layers = chest_layers(stack())
    sick = ad.diseased_aorta(aa.thoracic_net(layers[0].record), "dissection_b", severity=0.7)
    painted = ad.paint_aorta(layers, sick)
    assert any(not torch.equal(a.labels, b.labels) for a, b in zip(layers, painted, strict=True))


def test_what_has_no_chest_is_refused():
    with pytest.raises(ValueError, match="needs the layers of connected_body"):
        chest_layers(
            [
                pt.render_patient(
                    pt.PatientSpec("thorax", "healthy", 1), matrix=16, fov_mm=400.0, field_t=3.0
                )
            ]
        )
    with pytest.raises(ValueError, match="needs plane='axial'"):
        chest_layers(stack(plane="coronal", matrix=16, slices=1))
    with pytest.raises(ValueError, match="no thorax in this field of view"):
        chest_layers(
            stack(matrix=16, slices=1, body=Body(1, (pt.PatientSpec("heart", "healthy", 1),)))
        )
