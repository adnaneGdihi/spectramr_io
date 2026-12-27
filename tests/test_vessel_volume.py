"""Vessels as tubes through a slab: one volume flow in every section, a field without divergence."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.patient_volume import render_volume
from spectramr_io.vessel_volume import Path

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, DZ = 64, 16, 3.0
FOV = {"abdomen": 360.0, "heart": 380.0, "brain": 220.0}
TUBE = {"p": vf.Vessel(100.0, 20.0, (0, 0, 1))}


def stack(anatomy, device="cpu", slices=NZ, dz=DZ):
    return render_volume(
        pt.PatientSpec(anatomy, "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV[anatomy],
        slices=slices, slice_mm=dz, field_t=3.0, device=device,
    )  # fmt: skip


def tilted(radius=12.0):
    half = NZ * DZ / 2 + 10
    return Path([[-30, -20, -half], [10, 5, half]], radius)


def curved(radius=12.0):
    a = np.linspace(-1, 1, 60)
    return Path(np.stack([40 - 60 * np.cos(a), 0 * a - 10, 60 * np.sin(a)], 1), radius)


def flow_of_layers(flow, vessel, cell_mm2):
    """The volume flow through every layer over the speed on the axis, mm^2."""
    own = flow.vessel == vessel
    layer = flow.cells[own] // math.prod(flow.shape[1:])
    out = torch.zeros(flow.shape[0], dtype=torch.float64, device=layer.device)
    return out.index_add_(0, layer, flow.unit[2, own].double()).cpu().numpy() * cell_mm2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("anatomy", ["abdomen", "heart"])
def test_the_reference_layer_is_the_single_slice(anatomy, device):
    layers = stack(anatomy, device)
    for given in (layers, layers[NZ // 2 : NZ // 2 + 1]):  # a slab, and one partition
        flow = vv.vessel_flow(given, frames=4)
        middle = len(given) // 2
        one = vf.vessel_velocity(given[middle], frames=4).velocity_cm_s
        cells = flow.cells[flow.cells // one[0, 0].numel() == middle] % one[0, 0].numel()
        assert len(cells) > 20
        for f in range(4):
            got = flow.on_grid(f)[:, middle].flatten(1)[:, cells]
            assert torch.equal(got[2], one[f, 2].flatten()[cells])
            if len(given) == 1:
                assert torch.equal(got, one[f].flatten(1)[:, cells])
    assert "aorta" in flow.record["vessels"]


@pytest.mark.parametrize("jet", [None, vf.Jet("aorta", 0.5)])
def test_drawn_vessels_carry_one_flow_through_every_layer(jet):
    layers = stack("abdomen")
    flow = vv.vessel_flow(layers, frames=2, jet=jet)
    assert flow.record["at_rest"] == ["liver_vein"]
    for i, sign in enumerate((-1, 1)):
        q = flow_of_layers(flow, i, 1.0)
        assert np.abs(q / q.mean() - 1).max() < 1e-6 and np.sign(q[0]) == sign
    peak = flow.unit[2, flow.vessel == 0].abs()
    layer = flow.cells[flow.vessel == 0] // layers[0].pd.numel()
    of = torch.stack([peak[layer == i].max() for i in range(NZ)])
    if jet is None:
        assert torch.allclose(of, torch.ones(NZ))
    else:
        assert of.argmax() == NZ // 2 and float(of.max()) == pytest.approx(4.0, rel=0.35)
        assert float(of[0]) == pytest.approx(1.0, rel=1e-5), "wide away from the throat"


@pytest.mark.parametrize("path", [tilted(), curved()], ids=["tilted", "curved"])
@pytest.mark.parametrize("profile", ["plug", "laminar"])
@pytest.mark.parametrize("narrowing", [None, 0.4])
def test_a_painted_vessel_carries_the_flow_of_its_lumen(path, profile, narrowing):
    layers = vv.paint_vessels(stack("brain"), {"p": path})
    jet = None if narrowing is None else vf.Jet("p", narrowing, length_mm=40.0)
    flow = vv.vessel_flow(layers, frames=2, profile=profile, speeds=TUBE, jet=jet)
    cell = (FOV["brain"] / N / 2) ** 2
    want = math.pi * path.radius_mm**2 * (1.0 if profile == "plug" else 0.5)
    got = flow_of_layers(flow, 0, cell) / want
    # The voxel grid cuts a narrow core coarsely; without it the flow holds to 5 %, at the oblique ends too.
    assert np.abs(got - 1).max() < (0.05 if jet is None else 0.08)
    assert np.abs(got.mean() - 1) < 0.02


def divergence(v, size):
    """Of ``(3, L, h, w)`` where the six neighbours move too, times the radius over the speed."""
    slope = lambda t, a, d: (torch.roll(t, -1, a) - torch.roll(t, 1, a)) / (2 * d)  # noqa: E731
    div = slope(v[0], 2, size[0]) + slope(v[1], 1, size[1]) + slope(v[2], 0, size[2])
    inside = (v != 0).any(0)
    keep = inside.clone()
    for a in range(3):
        for step in (1, -1):
            keep &= torch.roll(inside, step, a)
    keep[0] = keep[-1] = False
    return float(div[keep].square().mean().sqrt() * 12.0 / v[:, keep].norm(dim=0).mean())


def test_the_voxel_field_has_little_divergence():
    base = stack("brain")
    size = (FOV["brain"] / N / 2, FOV["brain"] / N / 2, DZ)
    for path, bound in ((tilted(), 0.02), (curved(), 0.08)):
        layers = vv.paint_vessels(base, {"p": path})
        flow = vv.vessel_flow(layers, frames=1, speeds=TUBE)
        assert divergence(flow.on_grid(0), size) < bound
        narrow = vv.vessel_flow(layers, frames=1, speeds=TUBE, jet=vf.Jet("p", 0.3, length_mm=60.0))
        converging = divergence(narrow.on_grid(0), size)
        assert converging < 0.12
        # Without the part across the axis the narrowing would create blood.
        axial = narrow.on_grid(0) * 1.0
        t = torch.tensor(np.diff(path.points_mm[[0, -1]], axis=0)[0], dtype=torch.float32)
        if path.points_mm.shape[0] == 2:
            t = (t / t.norm())[:, None, None, None]
            axial = (axial * t).sum(0) * t
            assert divergence(axial, size) > 2 * converging


def test_the_cerebral_vessels_are_tubes_in_space():
    layers = vv.add_cerebral_paths(stack("brain", dz=2.0))
    flow = vv.vessel_flow(layers, frames=4)
    names = list(flow.record["vessels"])
    assert set(names) == {
        "middle_cerebral_left", "middle_cerebral_right", "anterior_cerebral", "sagittal_sinus",
    }  # fmt: skip
    left = flow.vessel == names.index("middle_cerebral_left")
    upper = flow.unit[:, left][:, flow.cells[left] // layers[0].pd.numel() == NZ // 2]
    assert float(upper[0].max()) > 0.9, "it runs outwards at the reference height"
    assert float(flow.unit[2, left].max()) > 0.9, "and comes from below"
    assert bool(flow.travel_mm[:, left].isfinite().all()), "its blood came into the slab"
    # Over the slab above the bend no blood of the artery is there.
    drawn = vv.add_cerebral_paths(render_volume(
        pt.PatientSpec("brain", "healthy", 1), matrix=N, fov_mm=220.0, slices=4, slice_mm=2.0,
        field_t=3.0, offset=12,
    ))  # fmt: skip
    assert "middle_cerebral_left" not in vv.vessel_flow(drawn, frames=1).record["vessels"]


def test_a_path_that_begins_in_the_slab_has_old_blood():
    path = Path([[-20, 0, 0], [40, 0, 0]], 8.0)
    layers = vv.paint_vessels(stack("brain"), {"p": path})
    assert not vv.vessel_flow(layers, frames=1, speeds=TUBE).travel_mm.isfinite().any()


def test_painting_changes_the_tube_only():
    before = stack("brain")
    after = vv.paint_vessels(before, {"p": tilted()})
    blood = after[0].label_names.index("blood")
    for a, b in zip(before, after, strict=True):
        own = b.labels == blood
        assert own.any() and torch.equal(a.t1_ms[~own], b.t1_ms[~own])
        assert torch.equal(a.labels[~own], b.labels[~own]) and len(b.t1_ms[own].unique()) == 1
    assert "vessel_paths" not in before[0].record


def test_refusals():
    abdomen, brain = stack("abdomen"), stack("brain")
    painted = vv.paint_vessels(brain, {"p": tilted()})
    for call, match in (
        (lambda: vv.vessel_flow(brain), "add_cerebral_paths"),
        (lambda: vv.vessel_flow(painted), "give the speeds of"),
        (lambda: vv.vessel_flow(abdomen, profile="blunt"), "profile"),
        (lambda: vv.vessel_flow(abdomen, speeds={"q": TUBE["p"]}), "unknown vessels"),
        (lambda: vv.vessel_flow(abdomen, jet=vf.Jet("liver_vein", 0.5)), "no 'liver_vein'"),
        (lambda: vv.vessel_flow(abdomen, jet=vf.Jet("aorta", 0.5, 300.0)), "peak_cm_s"),
        (lambda: vv.vessel_flow(abdomen, speeds={"aorta": vf.Vessel(9, 9, (0, 0, 1), "pump")}), "reverses"),
        (lambda: vv.vessel_flow(abdomen, speeds={"aorta": vf.Vessel(9, 9, (1, 0, 0))}), "along z"),
        (lambda: vv.paint_vessels(painted, {"p": tilted()}), "already"),
        (lambda: vv.paint_vessels(brain, {"p": tilted(), "q": tilted()}), "another vessel"),
        (lambda: vv.paint_vessels(brain, {"p": Path([[0, 0, 99], [0, 9, 99]], 2)}), "does not meet"),
        (lambda: vv.vessel_flow([abdomen[0], replace(abdomen[1], slice_mm=9.0)]), "slice_mm"),
        (lambda: vv.add_cerebral_paths(abdomen), "needs a brain"),
        (lambda: Path([[0, 0, 0]], 1.0), "at least 2"),
        (lambda: Path([[0, 0, 0], [0, 0, 0]], 1.0), "twice"),
        (lambda: Path([[0, 0, 0], [0, 0, 1]], 0.0), "radius_mm"),
        (lambda: vf.Jet("aorta", 0.5, length_mm=0.0), "length_mm"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            call()
