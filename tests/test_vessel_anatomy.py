"""The nets of vessels of the body in the layers of a patient, up to the velocity a scan decodes."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_anatomy as va
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.net_volume import paint_nets, stack_grid
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import (
    Grid,
    Lumen,
    VesselNet,
    _sources,
    check,
    largest_cell_mm,
    lumen,
    solve,
)
from spectramr_io.vessel_waves import groups_of, wave_of_groups

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def stack(anatomy, device="cpu", *, n=64, fov=None, slices=16, dz=3.0):
    return render_volume(
        pt.PatientSpec(anatomy, "healthy", 1, tissue_cv=0.0), matrix=n,
        fov_mm=fov or {"abdomen": 340.0, "brain": 150.0}[anatomy], slices=slices, slice_mm=dz,
        field_t=3.0, device=device,
    )  # fmt: skip


def cells_of(flow, name):
    """Which cells of ``flow`` lie in the vessel or net ``name``."""
    vessel = list(flow.record["vessels"]).index(name)
    if flow.group is None:
        return flow.vessel == vessel
    return torch.as_tensor(flow.group, device=flow.vessel.device)[flow.vessel] == vessel


def through(flow, layers, name):
    """The mean volume flow up through every layer over the speed on the axis, mm^2."""
    own = cells_of(flow, name)
    layer = flow.cells[own] // math.prod(flow.shape[1:])
    out = torch.zeros(flow.shape[0], dtype=torch.float64, device=layer.device)
    size = stack_grid(layers).size_mm
    return out.index_add_(0, layer, flow.unit[2, own].double()).cpu().numpy() * size[0] * size[1]


@pytest.mark.parametrize("device", DEVICES)
def test_the_aorta_gives_the_kidneys_and_the_legs_their_shares(device):
    layers = va.add_aortic_branches(stack("abdomen", device, slices=60))
    flow = vv.vessel_flow(layers, frames=4)
    names = [n for n in ("aorta", "vena_cava") if n in flow.record["vessels"]]
    assert names == ["aorta", "vena_cava"]
    got = through(flow, layers, "aorta")
    z = np.array(flow.record["stack"]["z_mm"])
    full = math.pi * 81 / 2
    assert np.allclose(got[z > 50], -full, rtol=1e-5)
    # Below the coeliac trunk, below the renal arteries, below the end of the mesenteric one and below the fork.
    assert np.allclose(got[(z > 28) & (z < 32)], -full * 52 / 66, rtol=2e-3)
    assert np.allclose(got[(z > -30) & (z < -5)], -full * 29 / 66, rtol=1e-5)
    assert np.allclose(got[z < -45], -full * 13 / 66, rtol=1e-5)
    assert flow.record["nets"]["aorta"]["carries"]["renal_left"] == pytest.approx(11.5 / 66)
    # Peaks on the axes, inside the ranges measured by Doppler: renal 49 to 150 cm/s, coeliac 90 to 237.
    top = flow.record["nets"]["aorta"]["systolic_cm_s"]
    assert top["aorta"] == pytest.approx(100.0)
    assert 49 < top["renal_left"] == top["renal_right"] < 150
    assert 90 < top["coeliac"] < 237 and 80 < top["mesenteric"] < 218
    assert flow.record["at_rest"] == ["liver_vein"]


def test_the_net_replaces_the_drawn_aorta_and_nothing_else():
    before = stack("abdomen", slices=76)
    after = va.add_aortic_branches(before)
    code = before[0].label_names.index("blood")
    y, x = vf._positions(before[0])
    near = (x - 9) ** 2 + (y - 18) ** 2 <= 81
    z = vv._heights(before)
    fork = after[0].record["vessel_nets"]["aorta"].parts["aorta"].points_mm[-1, 2]
    assert z[0] < fork - 20 < z[-1]
    for i, m in enumerate(after):
        blood = m.labels == code
        if z[i] > fork + 10:
            assert blood[near & (y < 17)].all()
        if z[i] < fork - 20:  # two iliac arteries, neither aorta nor cava
            assert not blood[(x - 9) ** 2 + (y - 18) ** 2 <= 9].any()
            assert len(vf._regions(blood)) == 2
        same = ~blood & (before[i].labels != code)
        assert torch.equal(m.t1_ms[same], before[i].t1_ms[same])
        assert torch.equal(m.labels[same], before[i].labels[same])
        gone, old = ~blood & (before[i].labels == code), before[i].t1_ms[before[i].labels == code]
        assert not torch.isin(m.t1_ms[gone], old.unique()).any(), "tissue where the aorta was"


@pytest.mark.parametrize("device", DEVICES)
def test_the_circle_of_willis_feeds_every_artery(device):
    layers = va.add_circle_of_willis(stack("brain", device, n=100, slices=24, dz=0.75))
    assert layers[0].record["vessel_nets_left_out"] == []
    flow = vv.vessel_flow(layers, frames=4)
    carries = flow.record["nets"]["circle_of_willis"]["carries"]
    unit = 36 * 82 / 92  # what the first carotid takes in
    top = flow.record["nets"]["circle_of_willis"]["systolic_cm_s"]
    for side in ("left", "right"):
        assert carries[f"middle_{side}"] == pytest.approx(21 / unit)
        assert top[f"middle_{side}"] == pytest.approx(79 * (4.8 / 3.1) ** 2 * 21 / unit)
        assert carries[f"anterior_{side}"] == pytest.approx(12 / unit)
        # What enters a carotid and does not leave by its arteries crosses to the back or the front.
        spare = carries[f"carotid_{side}"] - (21 + 12) / unit
        front = carries["communicating"] * (1 if side == "left" else -1)
        assert spare == pytest.approx(carries[f"communicating_{side}"] + front, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_the_daughters_carry_what_the_parent_brings_at_every_junction_and_phase(device):
    """Every net, every junction: the velocity of each frame summed over the cells of a section, which no two
    vessels share."""
    body, brain = (
        stack("abdomen", device, slices=76),
        stack("brain", device, n=100, slices=60, dz=0.75),
    )
    empty = [replace(m, labels=torch.where(m.labels == m.label_names.index("blood"), 1, m.labels).to(m.labels.dtype))
             for m in brain]  # fmt: skip
    neck = paint_nets(empty, {"common_carotid": va.carotid_net((0.0, 0.0, -10.0))})
    willis = va.add_circle_of_willis(brain)
    aorta = va.add_aortic_branches(body)
    net, vessel = aorta[0].record["vessel_nets"]["aorta"], vf.VESSELS["aorta"]
    kinds = groups_of(net)
    renal = [ends for _, ends in kinds].index(("renal_left", "renal_right"))
    waves = wave_of_groups(net, vessel, 5)
    rest = np.array([vf.waveform(vessel, (i + 0.5) / 5) for i in range(5)])
    organs = np.array([sum(net.outflow[n] for n in ends) for _, ends in kinds]) * waves.T
    above_kidneys = rest - organs[:, [e for _, e in kinds].index(("coeliac",))]
    # Heights of the parent, of the daughters, and what splits them: a sign of x for each daughter.
    cases = (
        ("aorta", aorta, 18.0, -20.0, organs[:, renal] / above_kidneys),
        ("aorta", aorta, -50.0, -110.0, 0.0),
        ("common_carotid", neck, -20.0, 8.0, 0.0),
        ("circle_of_willis", willis, -20.0, None, 0.0),
    )
    ran = 0
    for name, layers, parent, daughters, left in cases:
        flow = vv.vessel_flow(layers, frames=5, heartbeat=Heartbeat(900.0))
        assert len(torch.unique(flow.cells)) == len(flow.cells), "no cell twice"
        own = cells_of(flow, name)
        assert int(own.sum()) == len(flow.cells[own])
        layer, z = flow.cells // math.prod(flow.shape[1:]), vv._heights(layers)
        x = vf._positions(layers[0])[1].flatten()[flow.cells % math.prod(flow.shape[1:])]
        at = lambda h: int(np.abs(z - h).argmin())  # noqa: E731
        for frame in range(5):
            v = flow.velocity(frame)[2].double()
            above = float(v[own & (layer == at(parent))].sum())
            if daughters is None:
                # Into the circle by two carotids and the basilar, out by six arteries: over the closed
                # surface of the slab nothing is left.
                carries = flow.record["nets"][name]["carries"]
                out = sum(
                    carries[f"{n}_{s}"]
                    for n in ("middle", "anterior", "posterior")
                    for s in ("left", "right")
                )
                assert out == pytest.approx(
                    carries["carotid_left"] + carries["carotid_right"] + carries["basilar"]
                )
                assert above != 0
            else:
                centre = float(x[own & (layer == at(parent))].double().mean())
                here = own & (layer == at(daughters))
                parts = [float(v[here & side].sum()) for side in (x > centre, x <= centre)]
                gone = np.broadcast_to(left, 5)[frame]
                assert sum(parts) == pytest.approx(above * (1 - gone), rel=1e-2 if gone else 1e-5)
                if not gone:
                    assert min(abs(p) for p in parts) > 0.4 * abs(above), "two daughters"
            ran += 1
    assert ran == 20


def test_a_closed_carotid_is_fed_through_the_communicating_arteries():
    net = va.willis_net((64.0, 80.0, 60.0))
    closed = replace(net, inflow={"carotid_left": 1e-3, "carotid_right": 72.0, "basilar": 20.0})
    grid = stack_grid(stack("brain", n=100, slices=4, dz=0.75))
    flow = solve(closed, grid, "cpu", profile="laminar").carried()
    brought = flow["communicating"] + flow["communicating_left"] - flow["carotid_left"]
    assert brought == pytest.approx(-flow["middle_left"] - flow["anterior_left"], rel=1e-6)
    assert flow["communicating"] < 0 and flow["communicating_left"] < 0


def test_patients_differ_and_a_seed_repeats():
    axes = (64.0, 80.0, 60.0)
    for make in (
        lambda s: va.willis_net(axes, s), lambda s: va.aortic_net(1.0, s),
        lambda s: va.carotid_net((0, 0, 0), s, sex="female"),
    ):  # fmt: skip
        assert make(3).record() == make(3).record() != make(4).record()
        mean = make(None).least_mm()
        drawn = np.array([[make(s).least_mm()[n] / mean[n] for n in mean] for s in range(40)])
        assert drawn.min() > 0.4 and drawn.max() < 1.6
        moving = drawn.std(0) > 0
        assert moving.sum() >= 3 and np.abs(drawn.mean(0) - 1).max() < 0.12


@pytest.mark.parametrize("dz", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
def test_every_net_has_its_ends_at_every_thickness_of_the_layers(dz):
    """The centres of the last cells can lie a whole layer before a free end."""
    ran = 0
    for n, fov in ((96, 150.0), (128, 200.0)):
        axes = stack("brain", n=n, fov=fov, slices=2, dz=dz)[0]
        grid = replace(stack_grid([axes, axes]), shape=(round(40 / dz), n, n))
        for shift in (0.0, dz / 2):
            here = replace(grid, first_mm=(*grid.first_mm[:2], -20.0 + shift))
            side = max(here.size_mm)
            for seed in (None, 1, 2):
                nets = {
                    "circle": va.willis_net(axes.record["pial_semi_axes_mm"], seed),
                    "aorta": va.aortic_net(1.0, seed), "carotid": va.carotid_net((0.0, 0.0, 0.0), seed),
                }  # fmt: skip
                if n > 96 and seed != 1:
                    nets = {"circle": nets["circle"]}
                thin = [k for k, d in nets["circle"].least_mm().items() if d < math.sqrt(3) * side]
                if any(not k.startswith("communicating") for k in thin):
                    del nets["circle"]
                elif thin:
                    nets["circle"] = va.willis_net(
                        axes.record["pial_semi_axes_mm"], seed, left_out=tuple(thin)
                    )
                for name, net in nets.items():
                    cells = lumen(net, here, "cpu")
                    size = torch.tensor(here.size_mm, dtype=torch.float64)
                    one = torch.ones(len(cells.depth_mm), dtype=torch.float64)
                    piece = torch.zeros(len(one), dtype=torch.int64)
                    source = _sources(net, cells, size, one, piece, name)[0]
                    assert float(source.sum()) == pytest.approx(0.0, abs=1e-9)
                    ran += 1
    print("nets", ran)
    assert ran >= 12


def test_a_circle_of_willis_in_layers_of_08_mm():
    layers = stack("brain", n=128, fov=200.0, slices=62, dz=0.8)
    flow = vv.vessel_flow(va.add_circle_of_willis(layers), frames=1)
    assert flow.record["nets"]["circle_of_willis"]["carries"]["basilar"] > 0


def test_an_end_without_cells_is_named():
    net = va.carotid_net((0.0, 0.0, 0.0))
    grid = Grid((40, 64, 64), (-32.0, -32.0, -20.0), (1.0, 1.0, 1.0))
    cells = lumen(net, grid, "cpu")
    away = cells.along_mm < 55.0
    cells = Lumen(
        *(v[away] for v in (cells.at, cells.depth_mm, cells.radius_mm, cells.part, cells.along_mm))
    )
    one, size = torch.ones(int(away.sum()), dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="no cell lies at the end of"):
        _sources(net, cells, size, one, one.long(), "carotid")


def test_a_vessel_finer_than_the_cells_is_left_out_or_refused():
    layers = va.add_circle_of_willis(stack("brain", n=80, slices=8, dz=0.9))
    assert set(layers[0].record["vessel_nets_left_out"]) == {
        "communicating", "communicating_left", "communicating_right",
    }  # fmt: skip
    flow = vv.vessel_flow(layers, frames=2)
    assert "communicating" not in flow.record["nets"]["circle_of_willis"]["carries"]
    with pytest.raises(ValueError, match="cells of at most"):
        va.add_circle_of_willis(stack("brain", slices=4))


@pytest.mark.parametrize("anatomy", ["abdomen"])
def test_a_slice_shows_the_layer_of_the_slab(anatomy):
    layers = va.add_aortic_branches(stack(anatomy))
    whole = vv.vessel_flow(layers, frames=2).on_grid(0)[:, 9]
    one = vf.vessel_velocity(layers[9], frames=2)
    y, x = vf._positions(layers[0])
    own = (x > -5) & (y > 5)
    assert float(whole[:, own].abs().max()) > 30
    assert torch.allclose(one.velocity_cm_s[0][:, own], whole[:, own], atol=1e-3)
    assert "aorta" in one.record["nets"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_scan_decodes_the_velocity_in_every_branch(device):
    from spectramr_io.phase_contrast import reconstruct_velocity
    from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
    from spectramr_io.scanner_twin import ScannerCondition

    empty = [replace(m, labels=torch.where(m.labels == m.label_names.index("blood"), 1, m.labels).to(m.labels.dtype))
             for m in stack("brain", device, n=48, fov=96.0, slices=8, dz=2.0)]  # fmt: skip
    layers = paint_nets(empty, {"common_carotid": va.carotid_net((0.0, 0.0, -2.0))})
    # Slow enough to move by less than a partition between its encoding and the echo.
    slow = {"common_carotid": vf.Vessel(20.0, 20.0, (0, 0, 1))}
    flow = replace(vv.vessel_flow(layers, frames=4, speeds=slow), inflow=False)
    seen = acquire_volume_phase_contrast(
        layers, ScannerCondition(3.0, 1, coil_seed=1), flow=replace(flow, frame=0), matrix=(8, 48, 48),
        slab_mm=16.0, venc_cm_s=40.0, tr_ms=12.0, te_ms=5.0, flip_deg=15.0, dwell_us=8.0,
        noise_seed=None, dummies=600,
    )  # fmt: skip
    got = reconstruct_velocity(seen)[0]
    want, full = seen.velocity_cm_s[0], seen.blood_fraction > 0.99
    assert int(full.sum()) > 40
    error = (got - want)[:, full].pow(2).mean(1).sqrt()
    assert float(want[:, full].abs().amax(1)[0]) > 2, "the branches run across"
    assert float(error.max()) < 0.15 * float(want[:, full].norm(dim=0).max())


def test_the_history_follows_the_net():
    layers = va.add_aortic_branches(stack("abdomen"))
    flow = vv.vessel_flow(layers, frames=4, heartbeat=Heartbeat(900.0))
    y, x = (v.flatten()[flow.cells % math.prod(flow.shape[1:])] for v in vf._positions(layers[0]))
    own = cells_of(flow, "aorta") & ((x - 9) ** 2 + (y - 18) ** 2 < 81)
    layer = (flow.cells // math.prod(flow.shape[1:]))[own]
    way = flow.travel_mm.mean(0)[own]
    # The blood came in from above: the lower, the longer its way.
    means = [float(way[layer == i].median()) for i in range(flow.shape[0])]
    assert means[-1] < 2.5 * 3.0 and all(a > b for a, b in pairwise(means))


def test_the_named_cells_hold_every_net():
    """The bound of each net against 400 patients of each sex, and against the least dimensions themselves."""

    def nets(name, seed):
        if name == "circle_of_willis":
            whole = va.willis_net((64.0, 80.0, 60.0), seed).least_mm()
            return [{n: d for n, d in whole.items() if not n.startswith("communicating")}]
        make = (
            va.aortic_net if name == "aorta" else lambda s, **k: va.carotid_net((0, 0, 0), s, **k)
        )
        size = (1.0,) if name == "aorta" else ()
        return [make(*size, seed, sex=s).least_mm() for s in ("male", "female")]

    for name, bound in va.COARSEST_MM.items():
        drawn = [d for seed in range(400) for net in nets(name, seed) for d in net.values()]
        least = min(d for net in nets(name, va._LEAST) for d in net.values())
        assert least <= min(drawn) < 1.05 * least
        assert bound == va.coarsest_mm(name) == largest_cell_mm([least])
        assert 0 <= least / math.sqrt(3) - bound < 0.01


def test_a_stenosis_needs_finer_cells():
    half = Jet("basilar", 0.5)
    assert va.coarsest_mm("circle_of_willis", jets=(half,)) == largest_cell_mm([2.35 / 2])
    assert va.coarsest_mm("aorta", jets=(Jet("aorta", 0.5),)) == 2.65  # 9 mm are left
    cell, axes = va.coarsest_mm("circle_of_willis", jets=(half,)), (64.0, 80.0, 60.0)
    net = va.willis_net(axes, va._LEAST, left_out=("communicating", "communicating_left", "communicating_right"),
                        jets=(half,))  # fmt: skip
    check(net, Grid((1, 1, 1), (0.0, 0.0, 0.0), (cell,) * 3), "circle")
    with pytest.raises(ValueError, match=f"at most {cell} mm"):
        check(net, Grid((1, 1, 1), (0.0, 0.0, 0.0), (cell, cell, cell + 0.02)), "circle")


def test_refusals():
    brain, body = stack("brain", n=100, slices=4, dz=0.75), stack("abdomen", slices=4)
    aorta = va.add_aortic_branches(body)
    net = aorta[0].record["vessel_nets"]["aorta"]
    beside = VesselNet({"a": vv.Path([[9.0, 18.0, -50.0], [9.0, 18.0, 50.0]], 9.0)})
    for make, match in (
        (lambda: va.add_circle_of_willis(body), "needs a brain"),
        (lambda: va.add_aortic_branches(brain), "needs an abdomen"),
        (lambda: va.willis_net((60, 80, 60), left_out=("basilar",)), "can be left out"),
        (lambda: va.aortic_net(sex="x"), "sex"),
        (lambda: va.coarsest_mm("x"), "is not one of"),
        (lambda: va.coarsest_mm("aorta", jets=(Jet("x", 0.5),)), "x"),
        (lambda: va.carotid_net((0, 0, 0), internal=0.0), "internal"),
        (lambda: paint_nets(aorta, {"aorta": net}), "in the layers already"),
        (lambda: paint_nets(body, {"b": beside}), "runs into another vessel"),
        (lambda: vv.vessel_flow(paint_nets(body, {"b": beside}, replaces=("aorta",))), "speeds of"),
        (lambda: vv.vessel_flow(aorta, jet=Jet("aorta", 0.5)), "one of its jets"),
        (lambda: vf.vessel_velocity(aorta[1], jet=Jet("aorta", 0.5)), "one of its jets"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
