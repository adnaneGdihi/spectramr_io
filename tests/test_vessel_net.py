"""Vessels that branch and join: conservation at every cell, Poiseuille's laws, streamlines walked in small
steps by code of this file."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import flow_trace, gpu
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import Grid, VesselNet, lumen, solve
from spectramr_io.vessel_path import Path

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
NZ = 12


def grid(size=(1.0, 1.0, 1.5), nz=NZ, n=40):
    return Grid(
        (nz, n, n), tuple(-(m - 1) / 2 * s for m, s in zip((n, n, nz), size, strict=True)), size
    )


def leaning(degrees):
    a = math.radians(degrees)
    return np.array([math.sin(a), 0.0, math.cos(a)])


def fork(**kw):
    zero = np.zeros(3)
    parts = {
        "trunk": Path([[0, 0, -30], zero], 5.0),
        "left": Path([zero, 40 * leaning(35)], 3.5),
        "right": Path([zero, 40 * leaning(-30)], 3.0),
    }
    return VesselNet(parts, **({"outflow": {"left": 0.7, "right": 0.3}} | kw))


def places(flow, g):
    """``(n, 3)`` the centres of the cells in mm."""
    return flow.cells.at.cpu().numpy() * np.array(g.size_mm) + np.array(g.first_mm)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("degrees", [0, 40])
def test_a_straight_tube_has_the_parabola_of_poiseuille(degrees, device):
    axis, radius, g = leaning(degrees), 6.0, grid()
    net = VesselNet({"a": Path([-50 * axis, 50 * axis], radius)})
    for profile, mean in (("laminar", 0.5), ("plug", 1.0)):
        flow = solve(net, g, device, profile=profile)
        at, v = places(flow, g), flow.unit.cpu().numpy()
        away = np.linalg.norm(at - np.outer(at @ axis, axis), axis=1)
        middle = (np.abs(at @ axis) < 25) & (away < 0.8 * radius)
        want = 1 - (away / radius) ** 2 if profile == "laminar" else np.ones_like(away)
        # A flat profile feels the steps of a leaning wall, a parabola is at rest there.
        most, rms = (0.1, 0.03) if degrees == 0 or profile == "laminar" else (0.3, 0.12)
        assert np.abs(v.T @ axis - want)[middle].max() < most
        assert np.sqrt(np.mean((v.T @ axis - want)[middle] ** 2)) < rms
        z = flow.cells.at[:, 2].cpu().numpy()
        through = [v[2, z == i].sum() for i in range(NZ)]
        assert np.allclose(through, math.pi * radius**2 * mean, rtol=1e-7), (
            "one flow in every layer"
        )


@pytest.mark.parametrize("device", DEVICES)
def test_what_enters_a_cell_leaves_it_and_the_fork_divides_as_told(device):
    g, net = grid(), fork()
    flow = solve(net, g, device, profile="laminar")
    at, v = places(flow, g), flow.unit.cpu().numpy()
    size = np.array(g.size_mm)
    out = (flow.speed[:, 1] - flow.speed[:, 0]).cpu().numpy() * (size.prod() / size)[:, None]
    full = math.pi * 25 / 2
    inside = np.abs(at[:, 2]) < 25
    assert np.abs(out.sum(0))[inside].max() < 1e-7 * full
    # No flux through a wall, and one speed for the two cells of a face.
    assert not flow.speed[flow.next < 0].any()
    here = flow.next[0, 1] >= 0
    assert torch.equal(flow.speed[0, 1][here], flow.speed[0, 0][flow.next[0, 1][here]])
    z = flow.cells.at[:, 2].cpu().numpy()
    for i in range(NZ + 4):
        layer, x = z == i, at[:, 0]
        assert v[2, layer].sum() * size[0] * size[1] == pytest.approx(full, rel=1e-6)
        height = g.first_mm[2] + i * size[2]
        if height > 12:  # the branches are apart
            left = v[2, layer & (x > 0)].sum() * size[0] * size[1]
            assert left == pytest.approx(0.7 * full, rel=1e-6)
    assert flow.carried() == pytest.approx({"trunk": 1.0, "left": 0.7, "right": 0.3})


@pytest.mark.parametrize("device", DEVICES)
def test_the_flow_of_a_net_is_the_same_to_the_bit_every_time(device):
    """Sums without a fixed order on a GPU moved the speeds by 1e-12 from run to run."""
    of = lambda: solve(fork(), grid(), device, profile="laminar", walls=True)  # noqa: E731
    first = of()
    for _ in range(4):
        again = of()
        assert torch.equal(again.speed, first.speed) and torch.equal(again.stored, first.stored)


def test_free_ends_share_by_area_unless_told():
    assert fork(outflow={}).outflow == pytest.approx({"left": 12.25 / 21.25, "right": 9 / 21.25})
    assert fork().inflow == {"trunk": 1.0} and fork().reference == "trunk"


def test_a_loop_divides_as_the_resistances_of_its_arms():
    def arm(sign, radius):
        x = sign * 9.0
        return Path([[0, 0, -15], [x, 0, -8], [x, 0, 8], [0, 0, 15]], radius)

    net = VesselNet({
        "in": Path([[0, 0, -40], [0, 0, -15]], 4.0), "wide": arm(1, 3.0), "thin": arm(-1, 2.25),
        "out": Path([[0, 0, 15], [0, 0, 40]], 4.0),
    })  # fmt: skip
    got = solve(net, grid((0.5, 0.5, 0.75)), "cpu", profile="laminar").carried()
    assert got["wide"] + got["thin"] == pytest.approx(1.0, abs=1e-6)
    assert got["wide"] / got["thin"] == pytest.approx((3.0 / 2.25) ** 4, rel=0.08)


def crossing(flow, part, place):
    """What crosses ``part`` along its direction at the share ``place`` of its length, mm^2 of the reference axis."""
    path = flow.net.parts[part]
    length = np.linalg.norm(np.diff(path.points_mm, axis=0), axis=1).sum()
    c, i = flow.cells, list(flow.net.parts).index(part)
    own, past = (c.part == i).numpy(), (c.along_mm >= place * length).numpy()
    size, total = np.array(flow.size_mm), 0.0
    for axis in range(3):
        for side, sign in ((0, -1.0), (1, 1.0)):
            on = flow.next[axis, side].numpy()
            across = (on >= 0) & own & ~past & own[on] & past[on]
            speed = flow.speed[axis, side].numpy()[across]
            total += sign * speed.sum() * size.prod() / size[axis]
    return total


@pytest.mark.parametrize("inflow", [(36.0, 36.0, 20.0), (2.0, 70.0, 20.0), (40.0, 50.0, 2.0)])
def test_every_node_of_the_circle_of_willis_balances_and_the_loops_turn_the_right_way(inflow):
    """Kirchhoff at all seven nodes, and the flows of a network of Poiseuille resistances solved here."""
    from dataclasses import replace

    from spectramr_io.vessel_anatomy import willis_net

    sides = ("left", "right")
    net = willis_net((64.0, 80.0, 60.0))
    net = replace(
        net, inflow=dict(zip(("carotid_left", "carotid_right", "basilar"), inflow, strict=True))
    )
    flow = solve(net, Grid((8, 8, 8), (0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), "cpu", profile="laminar")

    def where(part, point):
        s, at, _ = net.parts[part].dense(0.1)
        i = np.linalg.norm(at - point, axis=1).argmin()
        return s[i] / s[-1], s[i], s[-1]

    ends = lambda p: net.parts[p].points_mm[[0, -1]]  # noqa: E731
    front = {s: where(f"anterior_{s}", ends("communicating")[k]) for k, s in enumerate(sides)}
    back = {s: where(f"posterior_{s}", ends(f"communicating_{s}")[1]) for s in sides}
    at = lambda part, place: crossing(flow, part, place)  # noqa: E731
    front_link = at("communicating", 0.5)
    whole = at("carotid_left", 0.3) + at("carotid_right", 0.3) + at("basilar", 0.5)
    residual, links = {}, {"communicating": front_link}
    first = lambda place: 0.75 * place  # noqa: E731
    for s, sign in (("left", 1.0), ("right", -1.0)):
        before, after = at(f"anterior_{s}", first(front[s][0])), at(f"anterior_{s}", 0.8)
        links[s] = back_link = at(f"communicating_{s}", 0.5)
        near, far = at(f"posterior_{s}", first(back[s][0])), at(f"posterior_{s}", 0.8)
        residual[f"carotid {s}"] = (
            at(f"carotid_{s}", 0.3) - at(f"middle_{s}", 0.5) - before - back_link
        )
        residual[f"front {s}"] = before - sign * front_link - after
        residual[f"back {s}"] = near + back_link - far
    residual["basilar tip"] = at("basilar", 0.5) - sum(
        at(f"posterior_{s}", first(back[s][0])) for s in sides
    )
    assert len(residual) == 7
    for node, value in residual.items():
        assert abs(value) < 1e-6 * whole, node

    # Nodes: carotid ends 0 1, front 2 3, back 4 5, tip 6; one resistance between two nodes.
    length = lambda p: where(p, ends(p)[1])[2]  # noqa: E731
    links_1d = [("communicating", 2, 3, length("communicating"))]
    for k, s in enumerate(sides):
        links_1d += [
            (f"anterior_{s}", k, 2 + k, front[s][1]),
            (f"communicating_{s}", k, 4 + k, length(f"communicating_{s}")),
            (f"posterior_{s}", 6, 4 + k, back[s][1]),
        ]
    total = sum(inflow)
    demand = np.zeros(7)
    demand[[0, 1, 6]] = np.array(inflow) / total * 82
    demand[[0, 1]] -= 21.0
    demand[[2, 3]] -= 12.0
    demand[[4, 5]] -= 8.0
    matrix = np.zeros((7, 7))
    for part, a, b, long in links_1d:
        g = net.parts[part].radius_mm ** 4 / long
        matrix[[a, b], [a, b]] += g
        matrix[[a, b], [b, a]] -= g
    pressure = np.linalg.pinv(matrix) @ demand
    want = {
        p: (pressure[a] - pressure[b]) * net.parts[p].radius_mm ** 4 / long
        for p, a, b, long in links_1d
    }
    scale = 82 / whole
    for got, part in ((links["communicating"], "communicating"), (links["left"], "communicating_left"),
                      (links["right"], "communicating_right")):  # fmt: skip
        print(part, round(got * scale, 2), round(want[part], 2))
        assert got * scale == pytest.approx(
            want[part], abs=0.01 * max(map(abs, want.values())) + 0.1
        )
    if inflow[0] < 10:
        assert links["communicating"] < 0 and links["left"] < 0, "the closed side is fed"


def test_the_crotch_is_rounded_and_the_rest_is_not():
    g = grid((0.5, 0.5, 0.5), 60, 80)
    cells = {f: lumen(fork(fillet=f), g, "cpu") for f in (0.01, 0.5)}
    key = lambda c: {tuple(v) for v in c.at.tolist()}  # noqa: E731
    more = np.array(sorted(key(cells[0.5]) - key(cells[0.01]))) * 0.5 + np.array(g.first_mm)
    assert not key(cells[0.01]) - key(cells[0.5]), "rounding only adds"
    assert 10 < len(more) < 0.05 * len(cells[0.5].at)
    assert np.linalg.norm(more, axis=1).max() < 15, "only near the fork"


def test_a_stenosis_narrows_the_lumen_and_speeds_the_blood_up():
    g = grid((0.5, 0.5, 1.0), 40, 60)
    path = Path([[0, 0, -40], [0, 0, 40]], 6.0)
    jet = Jet("a", 0.5, length_mm=20.0, centre_mm=40.0)
    flow = solve(VesselNet({"a": path}, jets=(jet,)), g, "cpu", profile="laminar")
    z = places(flow, g)[:, 2]
    area = lambda h: (np.abs(z - h) < 0.51).sum() / 2 * 0.25  # noqa: E731
    assert area(15.0) == pytest.approx(math.pi * 36, rel=0.03)
    assert area(0.0) == pytest.approx(math.pi * 9, rel=0.06)
    peak = flow.unit[2].numpy()[np.abs(z) < 0.51].max()
    assert peak == pytest.approx(4.0, rel=0.1)


def walked(flow, g, cell, sign, slab, step=0.0015):
    """The way of the axis while a point walks from the centre of ``cell`` to where it leaves the slab, in small
    steps through a velocity that is linear between the faces of each cell."""
    size = np.array(g.size_mm)
    speed, on = flow.speed.cpu().numpy(), flow.next.cpu().numpy()
    at, way = np.full(3, 0.5), 0.0
    for _ in range(400_000):
        low, high = speed[:, 0, cell], speed[:, 1, cell]
        v = lambda p: sign * (low + (high - low) * p) / size  # noqa: E731
        dt = step / max(np.abs(v(at)).max(), 1e-9)
        at = at + dt * v(at + dt / 2 * v(at))
        way += dt
        for a in range(3):
            if not 0 <= at[a] <= 1:
                side = int(at[a] > 1)
                cell, at[a] = on[a, side, cell], at[a] - (1 if side else -1)
                if cell < 0 or not slab[cell]:
                    return way
    return math.inf


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("onward", [False, True])
def test_the_way_through_a_fork_is_that_of_points_walked_step_by_step(onward, device):
    g, net = grid(), fork()
    flow = solve(net, g, device, profile="laminar")
    z = flow.cells.at[:, 2]
    slab = (z >= 0) & (z < NZ)
    unit, at = flow.unit.cpu().numpy(), places(flow, g)
    fast = np.linalg.norm(unit, axis=0) > 0.15
    some = np.flatnonzero(slab.cpu().numpy() & fast)[:: 29 if device == "cpu" else 211]
    near, far = flow_trace.way(
        flow, torch.as_tensor(some, device=device), slab, onward=onward
    ).cpu().numpy()  # fmt: skip
    got = (near + far) / 2
    want = [walked(flow, g, c, 1.0 if onward else -1.0, slab.cpu().numpy()) for c in some]
    late = near > 0  # at the face a cell holds blood that has just come in
    assert late.sum() > 3 and np.ptp(at[some][:, 0]) > 3
    assert np.abs(got / want - 1)[late].max() < 5e-3
    # Blood stays in a cell for its volume over the flow through it.
    size = np.array(g.size_mm)
    through = (np.abs(flow.speed.cpu().numpy()) / size[:, None, None]).sum((0, 1))[some] / 2
    assert np.allclose(far - near, 1 / through)


def test_blood_that_had_been_in_the_slab_is_seen():
    bow = Path([[-8, 0, -30], [-8, 0, 14], [0, 0, 22], [8, 0, 14], [8, 0, -30]], 3.5)
    g = grid()
    flow = solve(VesselNet({"a": bow}), g, "cpu", profile="laminar")
    z = flow.cells.at[:, 2]
    assert flow_trace.comes_back(flow, (z >= 0) & (z < NZ)) == pytest.approx(0.5, abs=0.02)
    straight = solve(fork(), g, "cpu", profile="laminar")
    z = straight.cells.at[:, 2]
    assert flow_trace.comes_back(straight, (z >= 0) & (z < NZ)) == 0.0


def test_a_net_in_pieces_takes_in_what_each_lets_out():
    two = {
        "a": Path([[-8, 0, -30], [-8, 0, 30]], 4.0), "b": Path([[8, 0, -30], [8, 0, 30]], 3.0),
    }  # fmt: skip
    net = VesselNet(two, inflow={"a": 1.0, "b": 1.0}, outflow={"a": 3.0, "b": 1.0})
    flow = solve(net, grid(), "cpu", profile="plug")
    assert flow.carried() == pytest.approx({"a": 1.0, "b": 1 / 3})


def test_refusals():
    a = Path([[0, 0, -30], [0, 0, 30]], 4.0)
    for make, match in (
        (lambda: VesselNet({}), "at least one"),
        (lambda: VesselNet({"a": a}, fillet=0.0), "fillet"),
        (lambda: fork(outflow={"left": 1.0}), "outflow must name"),
        (lambda: fork(outflow={"left": 1.0, "right": -1.0}), "must be positive"),
        (lambda: fork(jets=(Jet("up", 0.5),)), "one of the parts"),
        (lambda: fork(jets=(Jet("left", 0.5, 200.0),)), "peak_cm_s"),
        (lambda: fork(jets=(Jet("left", 0.5), Jet("left", 0.4))), "one jet"),
        (lambda: solve(fork(), grid((4.0, 4.0, 4.0)), "cpu", profile="plug"), "cells of at most"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()


@pytest.mark.parametrize(
    ("fov", "slices", "dz", "seed", "left_out"),
    [
        (200.0, 50, 1.0, 1, ("communicating_left", "communicating")),
        (220.0, 62, 0.8, 2, ("communicating_left", "communicating_right")),
        (240.0, 83, 0.6, 2, ("communicating_left",)),
    ],
)
def test_circles_of_willis_that_did_not_converge(fov, slices, dz, seed, left_out):
    """A 0 among the eigenvalues of the coarse level, rounded to 1.5e-12, passed for a small one: 2600 iterations
    ended at 1e-3."""
    from spectramr_io.vessel_anatomy import willis_net

    cell = fov / 512
    first = (-(fov + cell) / 2, -(fov + cell) / 2, -(slices // 2) * dz)
    net = willis_net((64.45669519742323, 81.9535405497863, 79.0), seed, left_out=left_out)
    flow = solve(net, Grid((slices, 512, 512), first, (cell, cell, dz)), "cpu", profile="laminar")
    print("iterations", flow.iterations)
    assert flow.iterations < 400
