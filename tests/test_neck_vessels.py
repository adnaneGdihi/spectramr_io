"""The arteries and veins of the neck: named, of the recorded calibre, and forking as nets."""

from __future__ import annotations

import math

import pytest
import torch
from _patient import render
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_anatomy as va
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.patient_volume import render_volume

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
NAMES = {"carotid_left", "carotid_right", "jugular_left", "jugular_right"}
SPEC = pt.PatientSpec("neck", "healthy", 1)


def stack(device="cpu", slices=16):
    return render_volume(SPEC, matrix=160, fov_mm=200.0, slices=slices, slice_mm=1.8, field_t=3.0,
                         device=device, oversample=1)  # fmt: skip


@pytest.mark.parametrize("seed", range(12))
def test_the_four_vessels_are_apart_and_as_wide_as_recorded(seed):
    maps = render(pt.PatientSpec("neck", "healthy", seed), matrix=256)
    y, x = vf._positions(maps)
    found = {}
    for region in vf._regions(maps.labels == maps.label_names.index("blood")):
        found[vf._name(maps, region, y, x)] = float(region.sum()) * (200 / 512) ** 2
    assert set(found) == NAMES
    for name, area in found.items():
        assert area == pytest.approx(math.pi * maps.record["vessels"][name][2] ** 2, rel=0.08)


def test_blood_goes_up_in_the_carotids_and_down_in_the_jugulars():
    maps = render(SPEC)
    flow = vf.vessel_velocity(maps, frames=8)
    y, x = vf._positions(maps)
    peak = flow.velocity_cm_s[:, 2].abs().amax(0)
    for name, (cx, cy, r) in maps.record["vessels"].items():
        here = torch.hypot(x - cx, y - cy) < 0.7 * r
        speed = flow.velocity_cm_s[:, 2][:, here]
        assert bool(((speed > 0) if name.startswith("carotid") else (speed < 0)).all())
        assert float(peak[here].max()) > 0.6 * vf.top_speed(vf.VESSELS[name])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [None, 3, 4])
def test_the_carotids_fork_as_nets(device, seed):
    before = stack(device)
    layers = va.add_carotid_bifurcations(before, seed=seed)
    names = layers[0].label_names
    blood = [(m.labels == names.index("blood")).cpu() for m in layers]
    assert len(vf._regions(blood[0])) == 4, "below the fork"
    assert len(vf._regions(blood[-1])) in (4, 6)
    flow = vv.vessel_flow(layers, frames=2)
    assert flow.on_grid(0).device.type == device
    for name in ("carotid_left", "carotid_right"):
        shares = flow.record["nets"][name]["carries"]
        assert shares["internal"] / shares["external"] == pytest.approx(51 / 49, rel=1e-6)
    veins = [
        vf._name(before[0], r, *vf._positions(before[0]))
        for r in vf._regions(before[0].labels == names.index("blood"))
    ]
    assert {n for n in veins if n.startswith("jugular")} == {"jugular_left", "jugular_right"}


def test_a_turn_of_the_fork_moves_its_plane_and_nothing_else():
    flat, turned = (va.carotid_net((1.0, 2.0, 3.0), 5, turn_deg=t) for t in (0.0, 90.0))
    same = va.carotid_net((1.0, 2.0, 3.0), 5)
    for name, path in flat.parts.items():
        a, b = path.points_mm - [1.0, 2.0, 3.0], turned.parts[name].points_mm - [1.0, 2.0, 3.0]
        assert (path.points_mm == same.parts[name].points_mm).all()
        assert b[:, 1] == pytest.approx(a[:, 0]) and b[:, 2] == pytest.approx(a[:, 2])
        assert b[:, 0] == pytest.approx(-a[:, 1])


def test_refusals():
    with pytest.raises(ValueError, match="needs a neck"):
        va.add_carotid_bifurcations(render_volume(pt.PatientSpec("abdomen", "healthy", 1), matrix=32, fov_mm=400.0,
                                                  slices=2, slice_mm=2.0, field_t=3.0))  # fmt: skip
    with pytest.raises(ValueError, match="jets are of"):
        va.add_carotid_bifurcations(stack(slices=2), jets={"aorta": ()})
    with pytest.raises(ValueError, match="no named vessels in anatomy 'breast'"):
        vf.vessel_velocity(render(pt.PatientSpec("breast", "healthy", 1)))
