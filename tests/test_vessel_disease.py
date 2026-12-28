"""An aneurysm and a plaque in the arteries of a patient: their size, their cells and the blood in them."""

from __future__ import annotations

import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_anatomy as va
from spectramr_io import vessel_disease as vd
from spectramr_io.net_volume import paint_nets
from spectramr_io.patient_volume import render_volume
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import Grid, VesselNet, lumen, solve
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import vessel_flow

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def stack(anatomy, device="cpu", *, n, fov, slices, dz):
    spec = pt.PatientSpec(anatomy, "healthy", 1, tissue_cv=0.0)
    return render_volume(
        spec, matrix=n, fov_mm=fov, slices=slices, slice_mm=dz, field_t=3.0, device=device
    )


def straight(radius=2.0):
    return VesselNet({"artery": Path([[-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]], radius)})


def test_the_sac_is_a_ball_on_the_wall():
    net = vd.with_aneurysm(
        straight(), "artery", at_mm=20.0, direction=(0, 1, 0), dome_mm=8.0, neck_mm=4.0
    )
    assert net.inflow == {"artery": 1.0} and net.outflow == {"artery": 1.0}
    grid = Grid((80, 80, 160), (-19.875, -4.875, -9.875), (0.25, 0.25, 0.25))
    cells = lumen(net, grid, "cpu")
    volume = float((cells.part == 2).sum()) * 0.25**3
    # A ball drawn out by the fifth of the neck that its axis is long; the artery takes a little of it.
    r = net.parts["artery_sac"].radius_mm
    assert volume == pytest.approx(4 / 3 * math.pi * r**3 + math.pi * r**2 * 0.8, rel=0.05)


def test_blood_turns_slowly_in_the_sac_and_the_artery_keeps_its_flow():
    net = vd.with_aneurysm(
        straight(), "artery", at_mm=20.0, direction=(0, 1, 0), dome_mm=8.0, neck_mm=4.0
    )
    grid = Grid((40, 40, 80), (-19.75, -4.75, -9.75), (0.5, 0.5, 0.5))
    flow = solve(net, grid, "cpu", profile="laminar", name="artery")
    speed = flow.unit.norm(dim=0)
    sac = flow.cells.part == 2
    far = (flow.cells.part == 0) & ((flow.cells.along_mm - 20).abs() > 8)
    assert 0 < float(speed[sac].mean()) < 0.1 * float(speed[far].mean())
    # What enters a cell leaves it, in the sac too.
    unlike = (flow.speed[:, 1] - flow.speed[:, 0]).sum(0)
    assert float(unlike[sac].abs().max()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("site", ["communicating", "middle_left", "basilar"])
def test_an_aneurysm_of_the_circle_of_willis_is_blood_and_a_lesion(site, device):
    layers = stack("brain", device, n=96, fov=150.0, slices=32, dz=0.8)
    axes = layers[0].record["pial_semi_axes_mm"]
    net = vd.with_aneurysm(va.willis_net(axes, None), site, dome_mm=7.0)
    got = vd.paint_diseased_net(layers, "circle_of_willis", net)
    said = got[0].record["vessel_diseases"]["circle_of_willis"][f"{site}_sac"]
    cells = sum(int((m.lesion > 0).sum()) for m in got)
    voxel = 0.8 * (150 / 192) ** 2
    assert said["volume_mm3"] == pytest.approx(cells * voxel, rel=1e-6)
    assert 90 < cells * voxel < 260
    code = got[0].label_names.index("blood")
    assert all(bool((m.labels[m.lesion > 0] == code).all()) for m in got)
    flow = vessel_flow(got, frames=2)
    assert "circle_of_willis" in flow.record["vessels"]


def test_sizes_are_the_published_means_or_drawn():
    net = straight()
    given: dict[str, Any] = {"at_mm": 20.0, "direction": (0, 1, 0)}
    mean = vd.with_aneurysm(net, "artery", **given)
    assert 2 * mean.parts["artery_sac"].radius_mm == pytest.approx(6.29)
    assert 2 * mean.parts["artery_neck"].radius_mm == pytest.approx(3.66)
    one, again, other = (vd.with_aneurysm(net, "artery", seed=s, **given) for s in (1, 1, 2))
    assert one.record() == again.record() != other.record()


def narrowed(narrowing=0.6):
    return va.aortic_net(jets=(Jet("aorta", narrowing, length_mm=40.0, centre_mm=180.0),))


@pytest.mark.parametrize("device", DEVICES)
def test_a_plaque_fills_what_the_stenosis_takes_from_the_lumen(device):
    layers = stack("abdomen", device, n=128, fov=300.0, slices=36, dz=2.5)
    plain = paint_nets(layers, {"aorta": narrowed()}, replaces=("aorta",))
    plaque = vd.Plaque(outward=0.2)
    got = vd.paint_diseased_net(
        layers, "aorta", narrowed(), plaques={"aorta": plaque}, replaces=("aorta",)
    )
    blood = plain[0].label_names.index("blood")
    names = got[0].label_names
    codes = [names.index(n) for n in vd.PLAQUE_VALUES]
    for before, after in zip(plain, got, strict=True):
        hard = torch.isin(after.labels, torch.tensor(codes, device=after.labels.device))
        assert torch.equal(after.labels == blood, before.labels == blood)
        assert torch.equal(after.lesion > 0, hard)
        for q in ("t1_ms", "t2_ms", "pd"):
            assert torch.equal(getattr(after, q)[~hard], getattr(before, q)[~hard])
    said = got[0].record["vessel_diseases"]["aorta"]["aorta_plaque"]
    total = sum(said["volume_mm3"].values())
    # Between the wall 9 (1 + 0.2 c) and the lumen 9 (1 - 0.6 c), c a squared cosine over 40 mm.
    want = math.pi * 81 * 40 * (2 * 0.8 * 0.5 + (0.04 - 0.36) * 3 / 8)
    assert total == pytest.approx(want, rel=0.05)
    assert all(v > 0 for v in said["volume_mm3"].values())
    flow = vessel_flow(got, frames=2)
    assert "aorta" in flow.record["vessels"]


def test_a_net_without_disease_is_painted_as_before():
    layers = stack("abdomen", n=64, fov=340.0, slices=12, dz=2.5)
    net = va.aortic_net()
    plain = paint_nets(layers, {"aorta": net}, replaces=("aorta",))
    got = vd.paint_diseased_net(layers, "aorta", net, replaces=("aorta",))
    for a, b in zip(plain, got, strict=True):
        for q in ("t1_ms", "t2_ms", "pd", "adc", "labels", "lesion"):
            assert torch.equal(getattr(a, q), getattr(b, q))


def test_refusals_name_the_way_out():
    net = straight()
    with pytest.raises(ValueError, match="no part 'vein'"):
        vd.with_aneurysm(net, "vein")
    with pytest.raises(ValueError, match="give at_mm and direction"):
        vd.with_aneurysm(net, "artery")
    with pytest.raises(ValueError, match="neck < dome"):
        vd.with_aneurysm(net, "artery", at_mm=5, direction=(0, 1, 0), dome_mm=3.0, neck_mm=4.0)
    with pytest.raises(ValueError, match="runs into"):
        vd.with_aneurysm(
            va.willis_net((64.0, 80.0, 60.0)), "communicating", direction=(0, 0, -1), dome_mm=40.0
        )
    layers = stack("abdomen", n=64, fov=340.0, slices=4, dz=2.5)
    with pytest.raises(ValueError, match="no stenosis"):
        vd.paint_diseased_net(layers, "aorta", va.aortic_net(), plaques={"aorta": vd.Plaque()})
    with pytest.raises(ValueError, match="Plaque: needs"):
        vd.Plaque(lipid=0.8, calcium=0.4)
