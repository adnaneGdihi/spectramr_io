"""Blood followed through a net by the kernel, against the same steps taken for all streamlines at once in torch,
and what the painting of a net shares and leaves out. SIMULATED."""

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import flow_trace, gpu, net_volume, vessel_net
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume
from spectramr_io.vessel_net import Grid, VesselNet, solve
from spectramr_io.vessel_path import Path

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
GRID = Grid((8, 48, 48), (-23.5, -23.5, -7.0), (1.0, 1.0, 2.0))


def fork():
    return VesselNet({
        "trunk": Path([[0, 0, -30], [1, 0, 0]], 4.0),
        "left": Path([[1, 0, 0], [-9, 3, 28]], 3.0),
        "right": Path([[1, 0, 0], [10, -2, 28]], 2.6),
    })  # fmt: skip


def stepped(flow, cell, place, sign, inside):
    """The way of every streamline, all of them one cell further at a time."""
    rate = sign * flow.speed / flow.speed.new_tensor(flow.size_mm)[:, None, None]
    total = torch.full((cell.numel(),), math.inf, dtype=torch.float64, device=cell.device)
    passed, live = torch.zeros_like(total), torch.ones_like(cell, dtype=torch.bool)
    while live.any():
        low, high = rate[:, 0, cell], rate[:, 1, cell]
        slope, here = high - low, low + (high - low) * place
        up = here > 0
        goal, edge = torch.where(up, high, low), up.to(place)
        open_ = (goal * here > 0) & (here.abs() > 1e-12)
        ratio = torch.where(open_, slope * (edge - place) / torch.where(open_, here, 1.0), 0.0)
        flat = ratio.abs() < 1e-6
        time = torch.where(
            flat, (edge - place) / torch.where(open_, here, 1.0) * (1 - ratio / 2),
            torch.log1p(ratio.clamp_min(-1 + 1e-15)) / torch.where(flat, 1.0, slope),
        )  # fmt: skip
        first, axis = torch.where(open_, time, math.inf).min(0)
        ends = first.isinf()
        first = torch.where(ends, 0.0, first)
        grown = slope * first
        still = grown.abs() < 1e-6
        moved = torch.where(
            still, here * first * (1 + grown / 2),
            here * torch.expm1(grown) / torch.where(still, 1.0, slope),
        )  # fmt: skip
        side = up.gather(0, axis[None])[0].long()
        on = flow.next[axis, side, cell]
        place = (place + moved).clamp(0, 1).scatter(0, axis[None], 1.0 - side[None].to(place))
        ends |= on < 0
        passed = passed + first
        out = ~ends & ~inside[on] & live
        total = torch.where(out, passed, total)
        live = live & ~ends & ~out
        cell = torch.where(live, on, cell)
    return total


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_kernel_takes_the_steps_of_torch(sign, device):
    flow = solve(fork(), GRID, device, profile="laminar")
    z = flow.cells.at[:, 2]
    inside, cell = (z >= 0) & (z < 8), torch.arange(len(z), device=device)
    place = torch.rand(
        (3, len(z)), dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    ).to(device)
    got = flow_trace._follow(flow, cell, place, sign, inside)
    want = stepped(flow, cell, place, sign, inside)
    ends = want.isinf()
    assert got.device.type == device and torch.equal(got.isinf(), ends)
    assert int(ends.sum()) > 0 and int((~ends).sum()) > 1000
    assert float((got / want - 1)[~ends].abs().max()) < 1e-11


def test_a_lumen_is_made_once_for_a_net_and_a_grid():
    net, other = fork(), fork()
    first = vessel_net.lumen(net, GRID, "cpu")
    assert vessel_net.lumen(net, Grid(*vars(GRID).values()), torch.device("cpu")) is first
    finer = Grid((16, 48, 48), GRID.first_mm, (1.0, 1.0, 1.0))
    assert len(vessel_net.lumen(net, finer, "cpu").at) > 1.5 * len(first.at)
    again = vessel_net.lumen(other, GRID, "cpu")
    assert again is not first and torch.equal(again.at, first.at)


@pytest.mark.parametrize("device", DEVICES)
def test_an_erased_cell_takes_the_nearest_tissue(device):
    layers = render_volume(
        pt.PatientSpec("thorax", "healthy", 1), matrix=64, fov_mm=420.0, slices=2, slice_mm=8.0,
        field_t=3.0, device=device, oversample=1,
    )  # fmt: skip
    m = layers[0]
    code = m.label_names.index("blood")
    own = torch.arange(1.0, 64 * 64 + 1, device=device).view(64, 64)  # a cell's number
    m = replace(m, pd=own)
    y, x = torch.meshgrid(*[torch.arange(64, device=device)] * 2, indexing="ij")
    gone = ((y - 30) ** 2 + (x - 33) ** 2 < 60) | ((y - 45) ** 2 + (x - 20) ** 2 < 9)
    out = net_volume.erase([m, layers[1]], torch.stack([gone, torch.zeros_like(gone)]))
    source = out[0].pd[gone].long() - 1
    free = (~gone & (m.labels != code)).flatten()
    assert free[source].all() and torch.equal(out[0].pd[~gone], m.pd[~gone])
    at = torch.stack([y, x], -1).view(-1, 2).double()
    far = torch.cdist(at[gone.flatten()], at[free], compute_mode="donot_use_mm_for_euclid_dist")
    took = (at[gone.flatten()] - at[source]).norm(dim=1)
    assert torch.allclose(took, far.amin(1)) and len(source) > 200
    assert torch.equal(out[0].labels[gone], m.labels.flatten()[source])


def test_a_clot_in_a_wide_artery_takes_the_tissue_nearest_to_it():
    """Tissue at a corner of the box around the clot is farther than that straight above it."""
    layers = render_volume(
        pt.PatientSpec("thorax", "healthy", 1), matrix=32, fov_mm=320.0, slices=2, slice_mm=8.0,
        field_t=3.0, device="cpu", oversample=1,
    )  # fmt: skip
    names = layers[0].label_names
    labels = torch.full_like(layers[0].labels, names.index("blood"))
    above, corner, clot = (10, 15), (19, 22), (15, 15)
    labels[above] = labels[corner] = names.index("muscle")
    own = torch.arange(1.0, 32 * 32 + 1).view(32, 32)
    gone = torch.zeros((2, 32, 32), dtype=torch.bool)
    gone[:, 15, 15] = gone[:, 15, 18] = True
    out = net_volume.erase([replace(m, labels=labels, pd=own) for m in layers], gone)
    assert out[0].pd[clot] == own[above]
