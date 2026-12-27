"""The pulses blood has seen on its way through a slab, against spins followed one by one."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io.blood_flow import inflow_ratio
from spectramr_io.heart_rhythm import END_SYSTOLE
from spectramr_io.patient_motion import Heartbeat, heart_state
from spectramr_io.volume_flow import VolumeFlow, instants
from spoiled_history import over_rested, rested

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
TR, T1, FLIP = 0.006, 1.6, math.radians(15.0)
LAYERS, DZ = 16, 3.0


def column(waves, gains=(1.0,), device="cpu", **kw):
    """Straight streams along +z through ``LAYERS`` cells each, one per gain."""
    layer = torch.arange(LAYERS, dtype=torch.float64)
    cells, unit, travel, onward = [], [], [], []
    for i, g in enumerate(gains):
        cells.append(layer.long() * len(gains) + i)
        unit.append(torch.tensor([[0.0], [0.0], [g]]).expand(3, LAYERS))
        travel.append(torch.stack([layer * DZ, (layer + 1) * DZ]) / g)
        onward.append(torch.stack([LAYERS - 1 - layer, LAYERS - layer]) * DZ / g)
    cells = torch.cat(cells).to(device)
    return VolumeFlow(
        (LAYERS, 1, len(gains)), cells, torch.cat(unit, 1).float().to(device),
        torch.zeros_like(cells), waves, torch.cat(travel, 1).to(device),
        onward_mm=torch.cat(onward, 1).to(device), **kw,
    )  # fmt: skip


def enhancement(flow, frame=None, **kw):
    given = {"tr_s": TR, "flip_rad": FLIP, "t1_s": T1} | kw
    fill = lambda v: torch.full((len(flow.cells),), v, dtype=torch.float64).to(flow.unit.device)  # noqa: E731
    got = flow.enhancement(
        frame, tr_s=given["tr_s"], flip_rad=fill(given["flip_rad"]), t1_s=fill(given["t1_s"])
    )
    return got.cpu().numpy()


def steady():
    return float(rested(flip_rad=FLIP, tr_s=TR, t1_s=T1))


def test_the_follower_of_blood_is_the_bloch_recursion_of_a_spoiled_echo():
    found = over_rested(np.arange(400), flip_rad=FLIP, tr_s=TR, t1_s=T1) * steady()
    e1, mz = math.exp(-TR / T1), 1.0
    for n in range(400):
        assert found[n] == pytest.approx(mz, rel=2e-6)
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


def rhythm_waves(rhythm):
    """The R waves of ``rhythm`` in seconds after the start of the scan."""
    waves = np.concatenate([[0.0], np.cumsum(rhythm.beats_ms)]) * 1e-3
    return waves - waves[rhythm.before] - rhythm.start * rhythm.beats_ms[rhythm.before] * 1e-3


def systole_ratio(rhythm):
    """The length of systole of every beat over that of a regular one, from the time when the state passes it."""
    waves, rr = rhythm_waves(rhythm), np.array(rhythm.beats_ms) * 1e-3
    out = []
    for wave, last in zip(waves, rr, strict=False):
        t = wave + np.arange(1e-6, last - 1e-6, 1e-5)
        early = heart_state(t, rhythm, TR).cycle % 1 < END_SYSTOLE
        out.append(early.sum() * 1e-5 / (END_SYSTOLE * rhythm.rr_ms * 1e-3))
    return np.array(out)


def followed(wave, frame, gain, beat_s, pulses=6000, fine=20, rhythm=None):
    """Spins on a line, walked back over ``pulses`` repetitions and excited where they were inside."""
    start = (np.arange(LAYERS * 40) + 0.5) / 40 * DZ
    now = (frame + 0.5) / len(wave) * beat_s
    t = now - (np.arange(pulses * fine) + 0.5) * TR / fine
    share, stroke = t / beat_s % 1, 1.0
    if rhythm is not None:  # frame then is the time in seconds
        t = t - now + frame
        first = -sum(rhythm.beats_ms[: rhythm.before]) * 1e-3
        state = heart_state(np.maximum(t, first + 1e-9), rhythm, TR)
        share = np.where(t >= first, state.cycle % 1, (t - first) / beat_s % 1)
        # In systole the volume is that of the stroke, however long systole lasts.
        late = np.searchsorted(rhythm_waves(rhythm), t, side="right") - 1
        faster = systole_ratio(rhythm)[np.clip(late, 0, len(rhythm.beats_ms) - 1)]
        pace = np.where(state.cycle % 1 < END_SYSTOLE, state.stroke / faster, state.stroke)
        stroke = np.where(t >= first, pace, 1.0)
    speed = 10.0 * gain * stroke * np.asarray(wave)[np.floor(share * len(wave)).astype(int)]
    back = np.concatenate([[0.0], np.cumsum(speed) * TR / fine])[::fine]
    mz, e1 = np.ones_like(start), math.exp(-TR / T1)
    for n in range(pulses, 0, -1):
        inside = (start - back[n] >= 0) & (start - back[n] <= LAYERS * DZ)
        mz = 1 + (np.where(inside, mz * math.cos(FLIP), mz) - 1) * e1
    return mz.reshape(LAYERS, -1).mean(1) / steady()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "wave", [[60.0, 20.0, -15.0, 5.0, 5.0], [30.0, -30.0], [100.0, -15.0, -15.0], [-20.0, -40.0]],
    ids=["turns round", "no net flow", "runs back in diastole", "always back"],
)  # fmt: skip
def test_blood_that_turns_round_has_the_history_of_spins_followed_back_and_forth(device, wave):
    gains, worst = (1.0, 0.3), 0.0
    flow = column(wave, gains=gains, device=device, heartbeat=Heartbeat(900.0))
    for frame in range(len(wave)):
        got = enhancement(flow, frame).reshape(2, LAYERS)
        want = np.stack([followed(wave, frame, g, 0.9) for g in gains])
        worst = max(worst, np.abs(got / want - 1).max())
        one_way = np.stack([followed(np.abs(wave), frame, g, 0.9) for g in gains])
        assert np.abs(one_way / want - 1).max() > 0.2, "the test can see the turn"
    assert worst < 1e-2


@pytest.mark.parametrize("wave", [[60.0, 20.0, 5.0, 5.0, 5.0], [60.0, 20.0, -15.0, 5.0, 5.0]])
def test_the_history_follows_the_real_beats_of_an_irregular_rhythm(wave):
    wave = np.repeat(wave, 4)  # so that a frame ends with systole
    beats = (900.0, 500.0, 1300.0, 700.0, 900.0, 600.0)
    rhythm = Heartbeat(900.0, beats_ms=beats, before=2, strengths=(1.0, 0.4, 1.0, 1.0, 0.7, 1.0))
    flow, gains = column(wave, gains=(1.0, 0.3), heartbeat=rhythm), (1.0, 0.3)
    times = np.arange(3400) * 1e-3
    states, which = instants(times, rhythm, len(wave), TR)
    assert len(states) > 3 * len(wave) and len({s.pace for s in states}) >= 3
    regular = column(wave, gains=(1.0, 0.3), heartbeat=Heartbeat(900.0))
    seen = 0.0
    for i in range(4, len(states), 11):
        # The middle of the frame: its first and last excitation, to half a step.
        own = times[which == i]
        now = (own[0] + own[-1]) / 2
        got = enhancement(flow, states[i]).reshape(2, LAYERS)
        want = np.stack([followed(wave, now, g, 0.9, 3000, rhythm=rhythm) for g in gains])
        assert np.abs(got / want - 1).max() < 2.5e-2
        plain = enhancement(regular, states[i].frame).reshape(2, LAYERS)
        seen = max(seen, np.abs(plain / want - 1).max())
        speed = flow.velocity(states[i])[2].numpy()
        assert np.allclose(speed, wave[states[i].frame] * states[i].pace * np.repeat(gains, LAYERS))
    assert seen > 0.15, "the test can see the rhythm"


@pytest.mark.parametrize("frames", [5, 8, 20])
def test_the_blood_of_a_systole_is_the_stroke(frames):
    """Real beats of 820 to 1000 ms: the speed over the real time of each systole is the stroke times that of a
    regular beat, however long the systole; in diastole it is scaled with the stroke alone."""
    beats = (820.0, 700.0, 950.0, 560.0, 1000.0, 700.0, 900.0, 600.0, 850.0, 950.0)
    rhythm = Heartbeat(850.0, beats_ms=beats)
    wave = np.full(frames, 50.0)
    flow = column(wave, heartbeat=rhythm)
    t = np.arange(0.0, sum(beats) * 1e-3 - 1e-3, 1e-4)
    states, which = instants(t, rhythm, frames, TR)
    speed = np.array([flow.axis_cm_s(s)[0] for s in states])[which]
    state = heart_state(t, rhythm, TR)
    whole = np.ceil(END_SYSTOLE * frames - 1e-9) / frames  # the frames that hold systole
    early = state.cycle % 1 < whole
    ratios = systole_ratio(rhythm)
    for beat, rr in enumerate(beats[:-1]):
        own = state.beat == beat
        stroke = state.stroke[own][0]
        # The rest of the last of these frames is diastole at the stroke.
        rest = (
            (rr * 1e-3 - ratios[beat] * END_SYSTOLE * 0.85)
            * (whole - END_SYSTOLE)
            / (1 - END_SYSTOLE)
        )
        want = 50.0 * stroke * (END_SYSTOLE * 0.85 + rest)
        assert speed[own & early].sum() * 1e-4 == pytest.approx(want, rel=4e-3)
        assert np.allclose(speed[own & ~early], 50.0 * stroke)
    assert ratios.min() < 0.8, "the test can see the length of systole"


def test_equal_beats_are_a_regular_beat():
    wave = [60.0, 20.0, -15.0, 5.0, 5.0]
    many = column(wave, heartbeat=Heartbeat(900.0, beats_ms=(900.0,) * 6, before=1))
    states, _ = instants(np.arange(400) * 1e-2, many.heartbeat, len(wave), TR)
    for s in states[2:9]:
        assert s.pace == pytest.approx(1.0, abs=1e-12)
        regular = enhancement(column(wave, heartbeat=Heartbeat(900.0)), s.frame)
        assert np.allclose(enhancement(many, s), regular, rtol=2e-3)


def test_a_reversal_leaves_the_other_vessels_alone():
    flow = column([40.0, 10.0], heartbeat=Heartbeat(900.0))
    two = replace(flow, waves_cm_s=[[40.0, 10.0], [40.0, -10.0]], vessel=(flow.cells >= 8).long())
    assert np.array_equal(enhancement(two, 0)[:8], enhancement(flow, 0)[:8])
    # A speed that never turns gives the same either way it is followed.
    one = np.arange(LAYERS)
    fill = [torch.full((LAYERS,), v, dtype=torch.float64) for v in (FLIP, T1)]
    got = flow._back_and_forth(torch.as_tensor(one), 0, TR, *fill).numpy()
    assert np.abs(got / enhancement(flow, 0) - 1).max() < 5e-3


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


def test_a_part_of_the_cells_keeps_its_ways_to_both_faces():
    flow = column([40.0, -10.0], heartbeat=Heartbeat(900.0))
    assert flow.only(torch.arange(LAYERS)) is flow
    own = torch.arange(3, 9)
    assert np.allclose(enhancement(flow.only(own), 1), enhancement(flow, 1)[3:9], rtol=1e-12)


def test_refusals():
    flow = column([10.0, 30.0])
    for change, match in (
        ({"waves_cm_s": [-1.0], "onward_mm": None}, "onward_mm"),
        ({"waves_cm_s": [math.nan]}, "finite"),
        ({"frame": 2}, "frame must be"),
        ({"frame": 1, "heartbeat": Heartbeat(900.0, beats_ms=(900.0,))}, "beats_ms"),
        ({"unit": flow.unit.double()}, "unit must be"),
        ({"cells": flow.cells * 0}, "listed twice"),
        ({"travel_mm": flow.travel_mm.flip(0)}, "malformed"),
    ):
        with pytest.raises(ValueError, match=match):
            replace(flow, **change)


def test_the_encodings_of_one_phase_share_its_history(monkeypatch):
    flow, made = column([40.0, 10.0], heartbeat=Heartbeat(900.0)), []
    whole = VolumeFlow._one_way
    monkeypatch.setattr(VolumeFlow, "_one_way", lambda s, *a: made.append(1) or whole(s, *a))
    first = [enhancement(flow, f) for f in (0, 1)]
    assert np.array_equal(enhancement(flow, 0), first[0]) and len(made) == 2
    for other in ({"tr_s": 2 * TR}, {"flip_rad": 2 * FLIP}):
        assert not np.array_equal(enhancement(flow, 0, **other), first[0])
    assert len(made) == 4 and not np.array_equal(*first)
    # What a new flow gives after the other flip angle; another beat or waveform is another object.
    assert np.array_equal(enhancement(flow, 0), first[0]) and len(made) == 5
    assert not np.array_equal(enhancement(replace(flow, heartbeat=Heartbeat(600.0)), 0), first[0])
    assert not np.array_equal(enhancement(replace(flow, waves_cm_s=[[20.0, 10.0]]), 0), first[0])
    with pytest.raises(ValueError, match="read-only"):
        flow.waves_cm_s[0, 0] = 1.0
    # Another dtype is computed anew; the same frame of another beat has another history.
    flip = torch.full((LAYERS,), FLIP, dtype=torch.float64)
    t1 = torch.full((LAYERS,), 1.6, dtype=torch.float64)
    before = len(made)
    for kind in (torch.float64, torch.float32, torch.float64):
        flow.enhancement(1, tr_s=TR, flip_rad=flip.to(kind), t1_s=t1.to(kind))
    assert len(made) == before + 2  # the first is the kept one
    uneven = column(
        [40.0, 10.0], heartbeat=Heartbeat(900.0, beats_ms=(900.0, 500.0, 1300.0, 900.0))
    )
    beats, _ = instants([0.1, 1.0, 1.5], uneven.heartbeat, 2, TR)
    assert [(b.frame, b.beat) for b in beats] == [(0, 0), (0, 1), (0, 2)]
    kept = [enhancement(uneven, b) for b in beats]
    assert not any(np.array_equal(kept[i], kept[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    for b, want in zip(beats, kept, strict=True):
        new = column([40.0, 10.0], heartbeat=uneven.heartbeat)
        assert np.array_equal(enhancement(uneven, b), want)
        assert np.array_equal(enhancement(new, b), want)
    many = column(list(range(1, 60)), heartbeat=Heartbeat(900.0))
    for f in range(many.frames):
        enhancement(many, f)
    assert len(many._last) == 32
