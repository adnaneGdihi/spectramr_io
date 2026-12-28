"""Branches of a net with waveforms of their own, and blood that turns about its vessel."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_anatomy as va
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.net_volume import paint_nets
from spectramr_io.patient_volume import render_volume
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_swirl import Swirl
from spectramr_io.vessel_waves import groups_of, wave_of_groups

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SPEED = {"y": vf.Vessel(100.0, 20.0, (0, 0, -1))}
FLAT = vf.Vessel(1.0, 0.6, (0, 0, 1))


def body(device="cpu", slices=12):
    """An abdomen without blood of its own."""
    layers = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=64, fov_mm=192.0,
        slices=slices, slice_mm=3.0, field_t=3.0, device=device,
    )  # fmt: skip
    blood = layers[0].label_names.index("blood")
    return [
        replace(m, labels=torch.where(m.labels == blood, 1, m.labels).to(m.labels.dtype))
        for m in layers
    ]


def fork(waves=None):
    """A trunk along -z whose two daughters take 0.7 and 0.3."""
    parts = {
        "trunk": vv.Path([[0.0, 0.0, 82.0], [0.0, 0.0, 12.0]], 9.0),
        "left": vv.Path([[0.0, 0.0, 12.0], [-30.0, 0.0, -58.0]], 7.0),
        "right": vv.Path([[0.0, 0.0, 12.0], [30.0, 0.0, -58.0]], 6.0),
    }
    return VesselNet(parts, outflow={"left": 0.7, "right": 0.3}, waves=waves or {})


def ways(flow, layers, sign):
    """The volume flow in cm/s cells of every frame through the lowest layer, right or left of the middle."""
    y, x = vf._positions(layers[0])
    flat = flow.cells % y.numel()
    own = (flow.cells // y.numel() == 0) & (x.flatten()[flat] * sign > 0)
    return np.array(
        [float(flow.velocity(f)[2, own].double().sum()) for f in range(flow.waves_cm_s.shape[1])]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_each_daughter_follows_its_own_waveform(device):
    layers = paint_nets(body(device), {"y": fork({"right": FLAT})})
    flow = vv.vessel_flow(layers, frames=8, speeds=SPEED)
    at = [(i + 0.5) / 8 for i in range(8)]
    trunk, flat = (np.array([vf.waveform(v, s) for s in at]) for v in (SPEED["y"], FLAT))
    flat *= trunk.mean() / flat.mean()
    left, right = ways(flow, layers, -1), ways(flow, layers, 1)
    whole = left + right
    assert np.allclose(right / whole.mean(), 0.3 * flat / trunk.mean(), atol=0.01)
    assert np.allclose(left / whole.mean(), (trunk - 0.3 * flat) / trunk.mean(), atol=0.01)
    assert flow.record["nets"]["y"]["waves"]["rms_left_out"] < 0.1
    peak = flow.record["nets"]["y"]["systolic_cm_s"]["right"]
    assert peak == pytest.approx(0.3 * flat.max() * (9 / 6) ** 2, rel=0.03)


def test_the_groups_add_to_the_waveform_of_the_net():
    net = fork({"right": FLAT})
    assert [ends for _, ends in groups_of(net)] == [("left",), ("right",)]
    waves = wave_of_groups(net, SPEED["y"], 20)
    want = [vf.waveform(SPEED["y"], (i + 0.5) / 20) for i in range(20)]
    assert np.allclose(np.array([0.7, 0.3]) @ waves, want, atol=1e-12)


def test_a_net_without_waveforms_keeps_its_bits():
    layers = paint_nets(body(), {"y": fork()})
    a = vv.vessel_flow(layers, frames=4, speeds=SPEED)
    assert a.group is None and a.waves_cm_s.shape == (1, 4)
    assert "waves" not in a.record["nets"]["y"] and "waves" not in fork().record()
    # The same shape for one branch as for the trunk gives the same flow again.
    same = paint_nets(body(), {"y": fork({"right": SPEED["y"]})})
    b = vv.vessel_flow(same, frames=4, speeds=SPEED)
    assert torch.equal(a.cells, b.cells)
    assert torch.allclose(a.velocity(1), b.velocity(1), atol=2e-3)


def test_the_kidneys_have_the_measured_speed():
    net = va.aortic_net()
    layers = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=80, fov_mm=340.0,
        slices=20, slice_mm=3.0, field_t=3.0,
    )  # fmt: skip
    flow = vv.vessel_flow(va.add_aortic_branches(layers), frames=2)
    peak = flow.record["nets"]["aorta"]["systolic_cm_s"]
    assert set(net.waves) == {"coeliac", "mesenteric", "renal_left", "renal_right"}
    # Doppler: 85 cm/s on average, 49 to 150 (Baumgartner 1999).
    assert 49 < peak["renal_left"] < 150
    assert 100 <= peak["coeliac"] < 237 and 100 < peak["mesenteric"] < 218


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("profile", ["laminar", "plug"])
def test_a_swirl_turns_and_keeps_the_flow(device, profile):
    """v_theta = share / most * v_s r / R on a straight tube, with nothing more through any section."""
    axis = np.array([0.0, math.sin(0.3), math.cos(0.3)])
    path = vv.Path([list(-60 * axis), list(60 * axis)], 12.0)
    layers = vv.paint_vessels(body(device, 10), {"tube": path})
    speeds = {"tube": vf.Vessel(50.0, 20.0, (0, 0, 1))}
    more: Any = {"frames": 4, "speeds": speeds, "profile": profile}
    plain = vv.vessel_flow(layers, **more)
    turned = vv.vessel_flow(layers, **more, swirl=Swirl("tube", 0.4))
    y, x = vv._positions(layers[0])
    flat, size = turned.cells % y.numel(), y.numel()
    z = torch.as_tensor(vv._heights(layers), device=y.device)[turned.cells // size]
    at = torch.stack([x.flatten()[flat], y.flatten()[flat], z]).double()
    s = torch.as_tensor(axis, device=y.device)
    along = (plain.unit.double() * s[:, None]).sum(0)
    off = at - s[:, None] * (at * s[:, None]).sum(0)
    most = 1.0 if profile == "plug" else 2 / math.sqrt(27)
    want = 0.4 / most * along * torch.linalg.cross(s[:, None].expand_as(off), off, dim=0) / 12.0
    extra = (turned.unit - plain.unit).double()
    assert torch.allclose(extra, want, atol=5e-3)
    assert float(extra.norm(dim=0).max()) == pytest.approx(0.4, rel=0.06)
    layer = turned.cells // size
    net = torch.zeros(10, dtype=torch.float64, device=y.device).index_add_(0, layer, extra[2])
    flow = torch.zeros_like(net).index_add_(0, layer, plain.unit[2].double())
    assert float((net / flow).abs().max()) < 1e-2
    assert torch.equal(turned.travel_mm, plain.travel_mm)
    assert turned.record["swirl"] == ["tube", 0.4] and "swirl" not in plain.record


def test_a_swirl_in_a_drawn_vessel_and_in_one_slice_alone():
    layers = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=160, fov_mm=340.0,
        slices=4, slice_mm=3.0, field_t=3.0,
    )  # fmt: skip
    a, b = (vv.vessel_flow(layers, frames=2, swirl=s) for s in (None, Swirl("aorta", -0.3)))
    own = a.vessel == list(a.record["vessels"]).index("aorta")
    assert torch.equal(a.unit[:, ~own], b.unit[:, ~own])
    extra = (b.unit - a.unit)[:, own]
    assert float(extra[2].abs().max()) == 0.0
    assert float(extra.norm(dim=0).max()) == pytest.approx(0.3, rel=0.1)


def test_refusals():
    layers = paint_nets(body(slices=4), {"y": fork()})
    for make, match in (
        (lambda: fork({"nobody": FLAT}), "waves"),
        (lambda: fork({"left": FLAT, "right": FLAT}), "waves"),
        (lambda: Swirl("aorta", 0.0), "share"),
        (lambda: Swirl("aorta", 1.5), "share"),
        (lambda: vv.vessel_flow(layers, speeds=SPEED, swirl=Swirl("y", 0.2)), "swirl"),
        (lambda: vv.vessel_flow(layers, speeds=SPEED, swirl=Swirl("x", 0.2)), "swirl"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
