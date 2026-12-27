"""The pulses blood has seen on its way through a slab, against spins followed one by one."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io.blood_flow import inflow_ratio
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.volume_flow import VolumeFlow, mz_after

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
TR, T1, FLIP = 0.006, 1.6, math.radians(15.0)
LAYERS, DZ = 16, 3.0


def column(waves, gains=(1.0,), device="cpu", **kw):
    """Straight streams along +z through ``LAYERS`` cells each, one per gain."""
    layer = torch.arange(LAYERS, dtype=torch.float64)
    cells, unit, travel = [], [], []
    for i, g in enumerate(gains):
        cells.append(layer.long() * len(gains) + i)
        unit.append(torch.tensor([[0.0], [0.0], [g]]).expand(3, LAYERS))
        travel.append(torch.stack([layer * DZ, (layer + 1) * DZ]) / g)
    cells = torch.cat(cells).to(device)
    return VolumeFlow(
        (LAYERS, 1, len(gains)), cells, torch.cat(unit, 1).float().to(device),
        torch.zeros_like(cells), waves, torch.cat(travel, 1).to(device), **kw,
    )  # fmt: skip


def enhancement(flow, frame=None, **kw):
    given = {"tr_s": TR, "flip_rad": FLIP, "t1_s": T1} | kw
    fill = lambda v: torch.full((len(flow.cells),), v, dtype=torch.float64).to(flow.unit.device)  # noqa: E731
    got = flow.enhancement(
        frame, tr_s=given["tr_s"], flip_rad=fill(given["flip_rad"]), t1_s=fill(given["t1_s"])
    )
    return got.cpu().numpy()


def steady():
    return float(mz_after(10**6, flip_rad=FLIP, tr_s=TR, t1_s=T1))


def test_the_closed_form_is_the_bloch_recursion_of_a_spoiled_echo():
    e1, mz = math.exp(-TR / T1), 1.0
    for n in range(400):
        assert mz_after(n, flip_rad=FLIP, tr_s=TR, t1_s=T1) == pytest.approx(mz, rel=1e-12)
        mz = 1 + (mz * math.cos(FLIP) - 1) * e1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("beat", [None, 900.0])
def test_the_history_is_that_of_spins_followed_one_by_one(device, beat):
    """200 000 spins on a line, carried by the waveform and excited every TR."""
    waves = np.array([15.0, 80.0, 60.0, 15.0, 15.0]) if beat else np.array([40.0])
    flow = column(waves, device=device, heartbeat=None if beat is None else Heartbeat(beat))
    frame, slab = 1 if beat else 0, LAYERS * DZ
    pulses = 700
    # Positions at the pulse that is read, and backwards from it.
    start = (np.arange(200_000) + 0.5) / 200_000 * slab
    if beat is None:
        back = 400.0 * TR * np.arange(pulses)
    else:
        fine = beat * 1e-3 / 90_000
        now = (frame + 0.5) / len(waves) * beat * 1e-3
        t = now - (np.arange(int(pulses * TR / fine) + 1) + 0.5) * fine
        speed = 10.0 * waves[np.floor((t / (beat * 1e-3)) % 1.0 * len(waves)).astype(int)]
        path = np.concatenate([[0.0], np.cumsum(speed) * fine])
        back = path[np.round(np.arange(pulses) * TR / fine).astype(int)]
    mz = np.ones_like(start)
    e1 = math.exp(-TR / T1)
    for n in range(pulses - 1, 0, -1):  # the pulse n repetitions ago, seen by who was inside
        inside = start - back[n] >= 0
        mz = np.where(inside, 1 + (mz * math.cos(FLIP) - 1) * e1, mz)
    want = mz.reshape(LAYERS, -1).mean(1) / steady()
    got = enhancement(flow, frame)
    assert np.abs(got / want - 1).max() < 2e-3
    assert got[0] > 2.0 and (np.diff(got) < 1e-9).all(), "fresh where it enters, less on its way"


def test_a_slab_of_one_layer_has_the_inflow_of_the_slice():
    v = np.array([1.0, 7.0, 25.0, 300.0, 900.0])
    z = torch.zeros(1, dtype=torch.int64)
    for speed in v:
        flow = VolumeFlow(
            (1, 1, 1), z, torch.tensor([[0.0], [0.0], [1.0]]), z, [speed],
            torch.tensor([[0.0], [5.0]], dtype=torch.float64),
        )  # fmt: skip
        want = inflow_ratio(speed * 1e-2, thickness_m=5e-3, tr_s=TR, flip_rad=FLIP, t1_s=T1)
        assert enhancement(flow)[0] == pytest.approx(float(want), rel=1e-6)


def test_rest_and_blood_that_never_was_outside_are_in_the_steady_state():
    assert (enhancement(column([0.0])) == 1.0).all()
    flow = column([50.0])
    assert (
        enhancement(replace(flow, travel_mm=torch.full_like(flow.travel_mm, math.inf))) == 1.0
    ).all()


def test_slow_streams_are_saturated_sooner():
    got = enhancement(column([40.0], gains=(1.0, 0.5, 0.1))).reshape(3, LAYERS)
    assert (got[0, 1:] > got[1, 1:]).all() and (got[1, 1:] > got[2, 1:]).all()


def test_blood_that_crossed_in_diastole_saw_more_pulses():
    waves = [100.0, 100.0, 10.0, 10.0, 10.0, 10.0]
    flow = column(waves, heartbeat=Heartbeat(1000.0))
    late, early = enhancement(flow, 5), enhancement(flow, 1)
    assert (early[2:] > late[2:]).all()
    # Without a heartbeat a frame is a steady flow at its own speed.
    held = enhancement(replace(flow, heartbeat=None), 5)
    assert np.allclose(held, enhancement(column([10.0])), rtol=1e-12)


def test_velocity_and_grid():
    flow = column([10.0, 30.0], gains=(1.0, 0.5))
    assert flow.frames == 2
    assert torch.equal(flow.on_grid(1)[2, :, 0, 1], torch.full((LAYERS,), 15.0))
    assert torch.equal(flow.on_grid(None)[2, :, 0, 0], torch.full((LAYERS,), 20.0))
    assert not flow.on_grid(1)[:2].any()


def test_refusals():
    flow = column([10.0, 30.0])
    for change, match in (
        ({"waves_cm_s": [-1.0]}, "not negative"),
        ({"frame": 2}, "frame must be"),
        ({"unit": flow.unit.double()}, "unit must be"),
        ({"cells": flow.cells * 0}, "listed twice"),
        ({"travel_mm": flow.travel_mm.flip(0)}, "malformed"),
    ):
        with pytest.raises(ValueError, match=match):
            replace(flow, **change)
