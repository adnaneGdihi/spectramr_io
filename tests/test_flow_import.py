"""A velocity field of the user in the layers of a patient."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import flow_import as fi
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_volume as vv
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def stack(device="cpu", slices=8, dz=3.0):
    return render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=64, fov_mm=192.0,
        slices=slices, slice_mm=dz, field_t=3.0, device=device,
    )  # fmt: skip


def grid(step=1.5, half=(12.0, 12.0, 30.0)):
    axes = [np.arange(-h, h + step / 2, step) for h in half]
    z, y, x = np.meshgrid(*axes[::-1], indexing="ij")
    return x, y, z


def tube(speeds, *, step=1.5, radius=8.0, swirl=0.0, **where):
    """Poiseuille's flow along +z with the speeds ``speeds`` on the axis, one to a frame."""
    x, y, z = grid(step)
    gain = np.clip(1 - (x**2 + y**2) / radius**2, 0, None)
    unit = np.stack([-swirl * y / radius * gain, swirl * x / radius * gain, gain])
    v = np.asarray(speeds, dtype=float)[:, None, None, None, None] * unit
    first = (x.min(), y.min(), z.min())
    return fi.FlowField(v, (step,) * 3, first, lumen=x**2 + y**2 <= radius**2, **where)


@pytest.mark.parametrize("device", DEVICES)
def test_a_tube_keeps_its_flow_and_its_history(device):
    given = tube([20.0], shift_mm=(0.0, -20.0, 0.0))
    painted, flow = fi.place_flow(stack(device), given, frames=2)
    now = flow.at(0)
    cell = 1.5 * 1.5 * 1e-2
    through = now.through_cm_s(0)[0].cpu().numpy() * cell
    want = 20.0 * math.pi * 0.8**2 / 2
    assert np.allclose(through, want, rtol=0.04)
    code = painted[0].label_names.index("blood")
    own = torch.stack([m.labels == code for m in painted]).flatten()
    assert bool(own[flow.cells].all())
    # Blood at the height z came in by the lower face, z over its speed ago.
    y = painted[0].pd
    layer = (flow.cells // y.numel()).double()
    speed = flow.velocity_cm_s[0, 2]
    fast = speed > 8.0
    since = flow.since_s[0].mean(0)[fast]
    height = (layer[fast] + 0.5) * 3.0
    assert torch.allclose(since, height / (10 * speed[fast]), rtol=2e-2)
    assert not bool(flow.since_s[0][:, fast].isinf().any())


def test_the_history_follows_the_beat():
    """Speed on the axis a + b cos(2 pi t): the way back to the face has a closed form for the time."""
    frames = 64
    share = (np.arange(frames) + 0.5) / frames
    speeds = 12.0 + 10.0 * np.cos(2 * math.pi * share)
    beat = 0.9
    _, flow = fi.place_flow(
        stack(slices=10), tube(speeds, shift_mm=(0.0, -20.0, 0.0)), frames=4,
        heartbeat=Heartbeat(900.0),
    )  # fmt: skip
    for f in range(4):
        gain = flow.velocity_cm_s[f, 2] / (12.0 + 10.0 * math.cos(2 * math.pi * (f + 0.5) / 4))
        # In the first layer the near end of a cell is the face itself.
        near = ((gain > 0.9) & (flow.cells >= 128 * 128)).nonzero()[:, 0]
        layer = (flow.cells[near] // (128 * 128)).double()
        t = flow.since_s[f].mean(0)[near]
        now = (f + 0.5) / 4 * beat
        w = 2 * math.pi / beat
        way = (
            10 * gain[near] * (12.0 * t + 10.0 / w * (math.sin(w * now) - torch.sin(w * (now - t))))
        )
        assert torch.allclose(way, (layer + 0.5) * 3.0, atol=0.25)


def test_the_enhancement_is_that_of_a_painted_vessel():
    """The same tube as a path of the library and as an imported field."""
    from spectramr_io.vessel_flow import Vessel

    layers = stack()
    path = vv.Path([[0.0, -20.0, -30.0], [0.0, -20.0, 30.0]], 8.0)
    own = vv.vessel_flow(
        vv.paint_vessels(layers, {"own": path}), frames=1, speeds={"own": Vessel(20.0, 20.0, (0, 0, 1))}
    )  # fmt: skip
    vessel = list(own.record["vessels"]).index("own")
    mine = own.vessel == vessel
    _, flow = fi.place_flow(layers, tube([20.0], shift_mm=(0.0, -20.0, 0.0)), frames=1)
    now = flow.at(0)

    def map_of(f, some):
        blood = {
            "flip_rad": torch.full((len(f.cells),), 0.3),
            "t1_s": torch.full((len(f.cells),), 1.9),
        }
        out = torch.zeros(math.prod(f.shape), dtype=torch.float64)
        out[f.cells[some]] = f.enhancement(0, tr_s=0.006, **blood)[some]
        return out

    a, b = map_of(own, mine), map_of(now, slice(None))
    fast = torch.zeros_like(a, dtype=torch.bool)
    fast[now.cells] = now.unit[2] > 10.0
    both = (a > 0) & (b > 0) & fast
    assert int(both.sum()) > 200
    assert torch.allclose(a[both], b[both], rtol=0.05)


def test_divergence_is_reported_and_tells_a_broken_field():
    # sin x cos y, -cos x sin y has none; without the sign of y it has.
    x, y, z = grid()
    k = 2 * math.pi / 24.0
    whole = np.ones_like(x, dtype=bool)
    good = np.stack([np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y), 0 * z])[None]
    bad = good * np.array([1, -1, 1])[None, :, None, None, None]
    lumen = torch.as_tensor(whole)
    none = fi.divergence(torch.as_tensor(good), (1.5,) * 3, lumen)
    much = fi.divergence(torch.as_tensor(bad), (1.5,) * 3, lumen)
    assert none["relative"] < 1e-12
    # rms of 2 k cos cos: k times the rms speed over sqrt 2 of sin cos.
    inner = (slice(None),) + (slice(1, -1),) * 3
    want = (
        20
        * k
        * np.sin(1.5 * k)
        / (1.5 * k)
        * np.sqrt(np.mean((np.cos(k * x) * np.cos(k * y))[inner[1:]] ** 2))
    )
    assert much["rms_per_s"] == pytest.approx(want, rel=1e-9)
    _, flow = fi.place_flow(stack(), tube([30.0], swirl=0.5, shift_mm=(0, -20.0, 0)), frames=1)
    assert flow.record["divergence"]["given"]["relative"] < 0.02
    assert flow.record["divergence"]["resampled"]["relative"] < 0.05


def test_a_turn_turns_the_velocity_with_the_vessel():
    turn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # z to x
    _, flow = fi.place_flow(
        stack(), tube([20.0], rotation=turn, shift_mm=(0.0, -20.0, 0.0)), frames=1
    )
    v = flow.velocity_cm_s[0]
    assert float(v[0].max()) > 17 and float(v[1:].abs().max()) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_a_cine_decodes_every_phase(device):
    from spectramr_io.phase_contrast import reconstruct_velocity
    from spectramr_io.scanner_twin import ScannerCondition

    speeds = [30.0, 12.0]
    layers, flow = fi.place_flow(
        stack(device), tube(speeds, swirl=0.6, shift_mm=(0.0, -20.0, 0.0)), frames=2
    )
    scan: Any = {
        "matrix": (8, 64, 64), "slab_mm": 24.0, "venc_cm_s": 60.0, "tr_ms": 8.0, "te_ms": 4.0,
        "flip_deg": 10.0, "dwell_us": 4.0, "dummies": 700,
    }  # fmt: skip
    scanner = ScannerCondition(3.0, 1, coil_seed=1)
    seen = fi.acquire_imported(layers, scanner, flow, noise_seed=None, **scan)
    assert seen.kspace.shape[0] == 2 and seen.velocity_cm_s.shape[:2] == (2, 3)
    got = reconstruct_velocity(seen)
    full = seen.blood_fraction > 0.99
    error = (got - seen.velocity_cm_s)[..., full].square().mean((1, 2)).sqrt()
    # Taken from the peak speed of each phase; the rim moves with the blood across the voxels.
    assert bool((error / error.new_tensor(speeds) < 0.1).all()), error
    one, two = (fi.acquire_imported(layers, scanner, flow, noise_seed=s, **scan) for s in (1, 1))
    assert torch.equal(one.kspace, two.kspace) and not torch.equal(one.kspace, seen.kspace)


@pytest.mark.skipif(len(DEVICES) < 2, reason="no CUDA device")
def test_cuda_places_the_same_flow():
    given = tube([20.0, 5.0], swirl=0.3, shift_mm=(0.0, -20.0, 0.0))
    _, a = fi.place_flow(stack("cpu"), given, frames=3)
    _, b = fi.place_flow(stack("cuda"), given, frames=3)
    assert torch.equal(a.cells, b.cells.cpu())
    assert torch.allclose(a.velocity_cm_s, b.velocity_cm_s.cpu(), atol=1e-9)
    known = a.since_s.isfinite()
    assert float((known != b.since_s.cpu().isfinite()).double().mean()) < 1e-3
    known &= b.since_s.cpu().isfinite()
    assert torch.allclose(a.since_s[known], b.since_s.cpu()[known], atol=1e-6)


def test_a_slice_plays_the_field():
    from dataclasses import replace

    from spectramr_io import sequence_library as sl
    from spectramr_io.scanner_twin import ScannerCondition, play

    layers, flow = fi.place_flow(stack(), tube([25.0], shift_mm=(0.0, -20.0, 0.0)), frames=2)
    maps = replace(layers[4], flow=flow.slice(layers[4], 4))
    assert float(maps.flow.at(0)[2].max()) == pytest.approx(25.0, rel=0.03)
    seq = sl.parsed_sequence("gradient_echo", matrix=(64, 64), fov_mm=(192.0, 192.0),
                             slice_mm=3.0, tr_ms=20.0, te_ms=5.0, flip_deg=30.0)  # fmt: skip
    scanner = ScannerCondition(3.0, 1, coil_seed=1)
    moving, rest = (
        play(seq, m, scanner, matrix=(64, 64), noise_seed=None).signal for m in (maps, layers[4])
    )
    assert not torch.equal(moving, rest)


def test_refusals():
    v = np.zeros((1, 3, 4, 4, 4))
    v[:, 2] = 1.0
    none: Any = None
    ok = ((2.0,) * 3, (0.0,) * 3)
    for make, match in (
        (lambda: fi.FlowField(v[0, 0], *ok), "must be"),
        (lambda: fi.FlowField(v * np.nan, *ok), "not finite"),
        (lambda: fi.FlowField(v * 0, *ok), "not empty"),
        (lambda: fi.FlowField(v, (0.0, 1.0, 1.0), (0, 0, 0)), "positive"),
        (lambda: fi.FlowField(v, *ok, rotation=np.diag([1.0, 1.0, -1.0])), "mirrors"),
        (lambda: fi.FlowField(v, *ok, rotation=np.ones((3, 3))), "orthogonal"),
        (lambda: fi.place_flow(stack(), fi.FlowField(v, ok[0], (0.0, 0.0, 900.0))), "meets no cell"),
        (lambda: fi.place_flow(stack(), fi.FlowField(v, *ok), frames=0), "positive int"),
        (lambda: fi.place_flow(stack(), fi.FlowField(v * 1e6, *ok)), "in mm/s by 10"),
        (
            lambda: fi.place_flow(stack(), fi.FlowField(v, *ok), heartbeat=Heartbeat(900.0, beats_ms=(800.0, 900.0))),
            "regular beat",
        ),
        (lambda: fi.acquire_imported(none, none, none, noise_seed=1, views=2), "views"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
