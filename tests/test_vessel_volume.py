"""Vessels as tubes through a slab: one volume flow in every section, a field without divergence."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _flow_reference import way_on_a_circle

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


@pytest.mark.parametrize(
    "path",
    [
        Path([[-150, -10, -1.5], [150, -10, -1.5]], 9.0),
        Path([[60, -10, -41.5], [129, -10, -1.5]], 9.0),
    ],
    ids=["through both sides", "in by the face, out by the side"],
)
def test_a_vessel_that_leaves_by_the_side_keeps_its_speed(path):
    layers = vv.paint_vessels(stack("brain"), {"p": path})
    flow = vv.vessel_flow(layers, frames=1, profile="plug", speeds=TUBE)
    speed = flow.unit.norm(dim=0)
    assert float(speed.max()) < 1.1 and float(speed.min()) > 0.9


@pytest.mark.parametrize("degrees", [0, 30, 60, 75])
def test_every_streamline_of_a_tilted_vessel_enters_at_its_own_place(degrees):
    a = math.radians(degrees)
    way = np.array([math.sin(a), 0.0, math.cos(a)])
    middle, reach = np.array([0.0, -10.0, -1.5]), min(33 / way[2], 95 / max(way[0], 1e-9))
    path = Path([middle - reach * way, middle + reach * way], 9.0)
    layers = vv.paint_vessels(stack("brain"), {"p": path})
    flow = vv.vessel_flow(layers, frames=1, profile="plug", speeds=TUBE)
    height = (flow.cells // layers[0].pd.numel()).double() * DZ
    want = torch.stack([height, height + DZ]) / way[2]
    assert float((flow.travel_mm - want).abs().max()) < 1e-6


def test_the_way_through_a_bend_is_that_of_streamlines_walked_back():
    """Over the top of a circle that ends in the slab, against each streamline by itself."""
    a = np.linspace(math.pi * 1.02, 0.35 * math.pi, 90)
    top, radius = 20.0, 38.0
    points = np.stack([radius * np.cos(a), 0 * a - 10, radius * np.sin(a) + top - radius - 9.5], 1)
    layers = vv.paint_vessels(stack("brain"), {"p": Path(points, 8.0)})
    flow = vv.vessel_flow(layers, frames=1, profile="plug", speeds=TUBE)
    y, x = vf._positions(layers[0])
    layer, row, col = np.unravel_index(flow.cells.numpy(), flow.shape)
    centres = np.stack([x.numpy()[row, col], y.numpy()[row, col], (layer - NZ // 2) * DZ], 1)
    low, checked = -(NZ // 2) * DZ - DZ / 2, 0
    got = flow.travel_mm.mean(0).numpy()
    for i in range(0, len(got), 11):
        want = way_on_a_circle(centres[i], (0.0, top - radius - 9.5), radius, low, 0.02)
        assert np.abs(got[i] - want) < 1.2, (centres[i], got[i], want)
        checked += 1
    assert checked > 40


TURNS = {"p": vf.Vessel(100.0, 10.0, (0, 0, 1), "triphasic", 30.0)}


@pytest.mark.parametrize("degrees", [0, 40, 70])
def test_blood_that_turns_round_knows_its_way_to_both_faces(degrees):
    a = math.radians(degrees)
    way = np.array([math.sin(a), 0.0, math.cos(a)])
    middle, reach = np.array([0.0, -10.0, -1.5]), 33 / way[2]
    path = Path([middle - reach * way, middle + reach * way], 9.0)
    layers = vv.paint_vessels(stack("brain"), {"p": path})
    flow = vv.vessel_flow(layers, frames=20, profile="plug", speeds=TURNS)
    assert flow.waves_cm_s.min() == pytest.approx(-30.0, rel=0.05)
    assert flow.record["reversal_cm_s"] == {"p": 30.0}
    height = (flow.cells // layers[0].pd.numel()).double() * DZ
    want = torch.stack([NZ * DZ - height - DZ, NZ * DZ - height]) / way[2]
    assert float((flow.onward_mm - want).abs().max()) < 1e-6
    down = flow.on_grid(int(np.argmin(flow.waves_cm_s[0])))
    assert float(down[2].max()) == 0.0 and float(down.norm(dim=0).max()) > 28.0


def test_a_wave_of_ones_own_is_the_wave_it_holds():
    """Values at the frames of a triphasic beat give its flow, bit for bit; between two values the wave is straight."""
    frames, layers = 10, vv.paint_vessels(stack("brain"), {"p": tilted()})
    known = vv.vessel_flow(layers, frames=frames, speeds=TURNS)
    at = [vf.waveform(TURNS["p"], i / 20) for i in range(20)]  # frame i is at (2 i + 1) / 20
    wave = [(v - 10.0) / 90.0 for v in at]
    top = max(wave)
    own = vf.Vessel(10.0 + 90.0 * top, 10.0, (0, 0, 1), "wave", wave=[v / top for v in wave])
    flow = vv.vessel_flow(layers, frames=frames, speeds={"p": own})
    np.testing.assert_allclose(flow.waves_cm_s, known.waves_cm_s, atol=1e-9)
    assert flow.onward_mm is not None and flow.record["wave"] == {"p": list(own.wave)}
    share = np.linspace(0, 1, 97)
    want = np.interp(share, np.arange(21) / 20, 10.0 + 90.0 * top * np.array([*own.wave, own.wave[0]]))
    np.testing.assert_allclose([vf.waveform(own, s) for s in share], want, atol=1e-9)


def test_the_throat_of_a_vessel_with_a_wave_has_its_top_speed():
    """A stenosis keeps the volume flow at the largest speed of the wave, wherever in the beat that is."""
    maps, wave = stack("abdomen")[0], (0.0, 0.2, 0.4, 1.0)
    speeds = {"aorta": vf.Vessel(60.0, 12.0, (0, 0, -1), "wave", wave=wave)}
    field = vf.vessel_velocity(maps, frames=32, speeds=speeds, jet=vf.Jet("aorta", 0.5), profile="plug")
    blood = maps.labels == maps.label_names.index("blood")
    top = max(vf.waveform(speeds["aorta"], (i + 0.5) / 32) for i in range(32))
    got = field.velocity_cm_s[:, 2][:, blood].abs().max()
    assert float(got) == pytest.approx(4 * top, rel=1e-5)


def test_the_way_out_of_a_bend_is_that_of_streamlines_walked_on():
    """The bend of the next test run the other way: what was behind the blood is ahead of it."""
    a = np.linspace(math.pi * 1.02, 0.35 * math.pi, 90)
    points = np.stack([38 * np.cos(a), 0 * a - 10, 38 * np.sin(a) - 27.5], 1)
    layers = vv.paint_vessels(stack("brain"), {"p": Path(points[::-1], 8.0)})
    flow = vv.vessel_flow(layers, frames=20, profile="plug", speeds=TURNS)
    y, x = vf._positions(layers[0])
    layer, row, col = np.unravel_index(flow.cells.numpy(), flow.shape)
    centres = np.stack([x.numpy()[row, col], y.numpy()[row, col], (layer - NZ // 2) * DZ], 1)
    got, low = flow.onward_mm.mean(0).numpy(), -(NZ // 2) * DZ - DZ / 2
    some = range(0, len(got), 11)
    want = [way_on_a_circle(centres[i], (0.0, -27.5), 38.0, low, 0.02) for i in some]
    assert len(want) > 40 and np.abs(got[list(some)] - want).max() < 1.2
    assert not flow.travel_mm.isfinite().any(), "it begins in the slab"


def test_a_drawn_vessel_that_turns_round_mirrors_its_ways():
    layers = stack("abdomen")
    speeds = {"aorta": vf.Vessel(80.0, -15.0, (0, 0, -1))}
    flow = vv.vessel_flow(layers, frames=4, speeds=speeds)
    own = flow.vessel == list(flow.record["vessels"]).index("aorta")
    (near, far), (ahead, all_) = flow.travel_mm[:, own], flow.onward_mm[:, own]
    assert torch.allclose(far + ahead, near + all_)
    layer = flow.cells[own] // layers[0].pd.numel()
    assert float(near[layer == NZ - 1].max()) == 0.0 and float(ahead[layer == 0].max()) < 1e-9


def test_blood_that_comes_back_into_the_slab_is_refused():
    a = np.linspace(-1.35, 1.35, 200)
    top = (NZ // 2 - 0.5) * DZ
    for over in (-4.0, -0.2, 0.2, 3.0):  # the axis stays in or leaves; some of the blood leaves
        arch = np.stack([30 * np.sin(a), 0 * a - 10, 30 * np.cos(a) - 30 + top + over], 1)
        legs = [[[arch[0, 0] - 0.01, -10, -40]], arch, [[arch[-1, 0] + 0.01, -10, -40]]]
        layers = vv.paint_vessels(stack("brain"), {"p": Path(np.vstack(legs), 6.0)})
        with pytest.raises(
            ValueError, match="leaves the slab and comes back.*smooth a noisy centreline"
        ):
            vv.vessel_flow(layers, frames=1, speeds=TUBE)
    arch[:, 2] -= 11.0  # all of it stays in
    layers = vv.paint_vessels(stack("brain"), {"p": Path(np.vstack([legs[0], arch]), 6.0)})
    assert bool(vv.vessel_flow(layers, frames=1, speeds=TUBE).travel_mm.isfinite().all())


def test_thin_vessels_carry_their_flow_or_are_refused():
    for matrix in (64, 96):
        layers = render_volume(
            pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=matrix, fov_mm=220.0,
            slices=NZ, slice_mm=DZ, field_t=3.0,
        )  # fmt: skip
        flow = vv.vessel_flow(vv.add_cerebral_paths(layers), frames=1)
        names = list(flow.record["vessels"])
        q = flow_of_layers(flow, names.index("anterior_cerebral"), (110.0 / matrix) ** 2)
        # Its path begins inside the slab.
        start = -0.3 * layers[0].record["pial_semi_axes_mm"][2]
        held = np.array([m.record["slice_z_mm"] > start for m in layers])
        assert 0 < held.sum() < len(held) and not q[~held].any()
        assert np.abs(q[held] / (2 * math.pi) - 1).max() < 0.04
    coarse = render_volume(
        pt.PatientSpec("brain", "healthy", 1), matrix=32, fov_mm=200.0, slices=8, slice_mm=6.0,
        field_t=3.0,
    )  # fmt: skip
    with pytest.raises(ValueError, match="cells per diameter"):
        vv.vessel_flow(vv.add_cerebral_paths(coarse), frames=1)


@pytest.mark.parametrize("slices, dz", [(4, 2.0), (8, 3.0), (16, 1.5)])
def test_cerebral_vessels_that_only_graze_the_layers_are_left_out(slices, dz):
    ran = 0
    for offset in (-12, -6, 0, 5, 10):
        layers = render_volume(
            pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=64, fov_mm=220.0,
            slices=slices, slice_mm=dz, field_t=3.0, offset=offset,
        )  # fmt: skip
        painted = vv.add_cerebral_paths(layers)
        record = painted[0].record
        names = {*record["vessel_paths"], *record["vessel_paths_left_out"]}
        assert len(names) == 4 == len(record["vessel_paths"]) + len(record["vessel_paths_left_out"])
        flow = vv.vessel_flow(painted, frames=1)
        assert len(torch.unique(flow.vessel)) == len(record["vessel_paths"])
        ran += 1
    assert ran == 5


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
        (lambda: vf.Vessel(9, 9, (0, 0, 1), "pumps"), "unknown shape"),
        (lambda: vf.Vessel(9, 9, (0, 0, 1), reversal_cm_s=3.0), "'triphasic'"),
        (lambda: vf.Vessel(9, 9, (0, 0, 1), "wave"), "needs its wave"),
        (lambda: vf.Vessel(9, 9, (0, 0, 1), wave=(0.0, 1.0)), "no other shape"),
        (lambda: vf.Vessel(9, 9, (0, 0, 1), "wave", wave=(0.0, 0.9)), "largest 1"),
        (lambda: vf.Vessel(9, 9, (0, 0, 1), "wave", wave=(1.0, float("nan"))), "finite"),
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


def test_the_brain_keeps_its_flow_with_a_weak_heart(monkeypatch):
    monkeypatch.setattr("spectramr_io.heart_function.stroke_share", lambda maps: 0.5)
    table, said = vf.speed_table(None, {"aorta": vf.VESSELS["aorta"]})
    kept = {n for n, v in table.items() if v == vf.VESSELS[n]}
    assert kept == vf.AUTOREGULATED | {"aorta"} and "circle_of_willis" in kept
    assert table["common_carotid"].systolic_cm_s == 0.5 * vf.VESSELS["common_carotid"].systolic_cm_s
    assert said == {
        "stroke_share": 0.5, "speeds_given": ["aorta"], "speeds_autoregulated": sorted(vf.AUTOREGULATED),
    }  # fmt: skip


def test_drawn_speeds_follow_what_the_heart_ejects():
    from spectramr_io.heart_function import HeartFunction, stroke_share

    path = {"aorta": Path([[30.0, -60.0, -60.0], [30.0, -60.0, 60.0]], 14.0)}
    got = {}
    for name, heart in (
        ("weak", HeartFunction(ejection_fraction=0.3)),
        ("own", HeartFunction()),
        ("none", None),
    ):
        maps = list(render_volume(
            pt.PatientSpec("heart", "healthy", 1, heart=heart), matrix=64, fov_mm=320.0, slices=4,
            slice_mm=6.0, field_t=3.0,
        ))  # fmt: skip
        share, tube = stroke_share(maps[0]), vv.paint_vessels(maps, path)
        flow = vv.vessel_flow(tube, frames=4)
        slab = vf.vessel_velocity(maps[2], frames=4)
        given = vv.vessel_flow(tube, frames=4, speeds={"aorta": vf.VESSELS["aorta"]})
        got[name] = share, flow, slab, given
    (share, weak, weak_slab, given), (one, own, own_slab, _), (_, none, none_slab, _) = got.values()
    print("stroke share", share)
    assert share < 0.8 and one == 1.0 and weak.record["stroke_share"] == share
    assert np.allclose(weak.waves_cm_s, share * own.waves_cm_s) and "stroke_share" not in own.record
    assert np.array_equal(given.waves_cm_s, own.waves_cm_s), "a speed that is given stays"
    assert np.array_equal(own.waves_cm_s, none.waves_cm_s)
    top = lambda f: float(f.velocity_cm_s.abs().max())  # noqa: E731
    assert top(weak_slab) == pytest.approx(share * top(own_slab), rel=0.02) and top(none_slab) > 0
