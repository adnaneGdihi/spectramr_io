"""Walls of the aorta that take up blood: every end keeps its waveform, no blood is lost, and what the walls hold is that of a person."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, divergence, through
from spectramr_io import aorta_anatomy as aa
from spectramr_io import aorta_disease as ad
from spectramr_io import gpu
from spectramr_io.net_volume import comes_back, paint_nets
from spectramr_io.vessel_flow import Vessel, waveform
from spectramr_io.vessel_net import NetFlow, VesselNet, solve
from spectramr_io.vessel_volume import vessel_flow
from spectramr_io.vessel_wall import Walls
from spectramr_io.vessel_waves import groups_of, wave_of_groups
from spectramr_io.wall_reservoir import held, part_ml
from test_aorta_published import PUBLISHED, SMALL
from test_vessel_waves import FLAT, SPEED, fork, ways
from test_vessel_waves import body as belly

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
FRAMES = 24


@cache
def whole(sex="male", age=45.0, rr_ms=None) -> VesselNet:
    return aa.whole_aorta_net(body(step=5.0, slices=3)[0].record, sex=sex, age=age, rr_ms=rr_ms)


@cache
def solved(device="cpu") -> NetFlow:
    return solve(whole(), SMALL, device, profile="plug")


def at_frame(flow: NetFlow, waves: np.ndarray, frame: int) -> NetFlow:
    w = torch.as_tensor(waves[:, frame], device=flow.speed.device)
    return replace(flow, speed=torch.tensordot(w, flow.by_wave, 1))


def own_waves(net: VesselNet, beat: Vessel) -> dict[str, np.ndarray]:
    """What each end lets out over the mean flow of the net, by the definition."""
    at = (np.arange(FRAMES) + 0.5) / FRAMES
    shape = {n: np.array([waveform(net.waves.get(n, beat), s) for s in at]) for n in net.outflow}
    return {n: net.outflow[n] * w / w.mean() for n, w in shape.items()}


@pytest.mark.parametrize("device", DEVICES)
def test_what_enters_leaves_or_lies_in_the_walls(device):
    net, flow = whole(), solved(device)
    beat = aa.aortic_speeds(net)
    waves, ends = wave_of_groups(net, beat, FRAMES), own_waves(net, beat)
    mean = waves.mean(1)[0]
    assert np.allclose(waves.mean(1), mean)
    aorta = flow.cells.part == 0
    end = float(net.parts["aorta"].places_mm[-1])
    volume = float(aorta.sum()) * 2.5**3
    entered = np.array([waveform(beat, (i + 0.5) / FRAMES) for i in range(FRAMES)]) / mean
    uptake = entered - sum(ends.values())
    assert abs(uptake.mean()) < 1e-12 and uptake.max() > 0.5
    # The first and the last layers are where the ends take their blood.
    inside = torch.ones_like(aorta)
    for i, p in enumerate(net.parts.values()):
        free = i > 0
        inside &= (flow.cells.part != i) | (flow.cells.along_mm < p.places_mm[-1] - 8 * free)
    inside &= ~aorta | (flow.cells.along_mm > 8)
    for frame in (1, 3, 7, 9, 20):
        now = at_frame(flow, waves / mean, frame)
        # mm a unit of time over the cells of the aorta: the same everywhere, and nothing in the branches.
        want = torch.where(aorta, -uptake[frame] * flow.reference_mm2 / volume, 0.0)
        assert float((divergence(now) - want)[inside].abs().max()) < 1e-7
        # Every end has its own wave.
        for name, own in ends.items():
            out = float(through(now, name, [net.parts[name].places_mm[-1] - 9.0])[0])
            assert out == pytest.approx(own[frame], abs=1e-6), name
        assert float(through(now, "aorta", [12.0])[0]) == pytest.approx(entered[frame], abs=0.06)
        assert end > 500


def test_the_arteries_of_the_arch_run_forward_between_the_beats():
    ends = own_waves(whole(), aa.aortic_speeds(whole()))
    least = {
        n: ends[n].min() / ends[n].max()
        for n in ("carotid_left", "brachiocephalic", "subclavian_left")
    }
    assert 0.25 < least["carotid_left"] < 0.35 and 0.02 < least["brachiocephalic"] < 0.2
    # The short reversal as the valve closes, and nothing after it.
    assert least["subclavian_left"] > -0.07 and abs(ends["subclavian_left"][-8:]).max() < 1e-12


def test_what_the_walls_hold_is_that_of_a_person():
    """Aortic pulse pressures of 25 to 75 mmHg, more in an old and stiff aorta, from its size and the measured speed of the pulse wave."""
    pressure = []
    for age in (25.0, 50.0, 75.0):
        net = whole(age=age, rr_ms=900.0)
        said = held(net, aa.aortic_speeds(net))
        assert net.pulse is not None
        assert 0.25 < said["share_of_stroke"] < 0.6
        assert said["ml"] == pytest.approx(said["share_of_stroke"] * 84.0, rel=0.02)  # 5.6 l/min
        # Bramwell and Hill: rho c^2 dA / A.
        rise = 1060.0 * net.pulse.speed_m_s**2 * said["ml"] / part_ml(net, "aorta") / 133.322
        assert said["pulse_pressure_mmhg"] == pytest.approx(rise)
        pressure.append(rise)
    assert 25 < pressure[0] < pressure[1] < pressure[2] < 75


def test_the_pulse_wave_alone_delays():
    net, beat = whole(rr_ms=900.0), aa.aortic_speeds(whole())
    plain, late = (wave_of_groups(net, beat, 40, k / 40) for k in (0, 3))
    np.testing.assert_allclose(late, np.roll(plain, 3, axis=1), atol=1e-9)
    # Blood on its way lies in the same walls, so the wave adds to what they hold.
    assert held(net, beat)["share_of_stroke"] > held(whole(), beat)["share_of_stroke"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_painted_net_moves_as_its_ends_ask(device):
    net = replace(fork({"right": FLAT}), reservoir=("trunk",))
    flow = vessel_flow(paint_nets(belly(device), {"y": net}), frames=8, speeds=SPEED)
    at = [(i + 0.5) / 8 for i in range(8)]
    trunk, flat = (np.array([waveform(v, s) for s in at]) for v in (SPEED["y"], FLAT))
    layers = belly(device)
    left, right = ways(flow, layers, -1), ways(flow, layers, 1)
    mean = (left + right).mean()
    assert np.allclose(right / mean, 0.3 * flat / flat.mean(), atol=0.02)
    assert np.allclose(left / mean, 0.7 * trunk / trunk.mean(), atol=0.02)
    assert 0 < flow.record["nets"]["y"]["reservoir"]["share_of_stroke"] < 0.3


SLOW = pytest.mark.xfail(
    reason="23 % below: 81 +- 6 cm/s here asks for more of the ascending flow than runs down in people (test_aorta_legs)",
    strict=True,
)
LEVELS = [
    pytest.param(
        sex, age, level, marks=[SLOW] if (sex, age, level) == ("female", 23.5, "descending") else []
    )
    for sex, age in PUBLISHED
    for level in ("ascending", "arch", "descending", "diaphragm")
]


@cache
def peaks(sex, age):
    """The mean speed of the segments of ``test_aorta_published`` at their highest over the beat, in the whole aorta."""
    net = whole(sex, age)
    flow, mark = solve(net, SMALL, "cpu", profile="plug"), aa.landmarks_mm(net.parts["aorta"])
    wide = np.interp(age, aa.AGES, aa.CALIBRES[sex]["ascending"][0])
    peak = np.pi * (wide / 20) ** 2 * PUBLISHED[sex, age]["ascending"][0]
    beat = aa.aortic_speeds(net, output_l_min=peak * float(np.mean(aa.WAVE)) * 60 / 1000)
    unit = flow.by_wave.mean(2)
    speed = [
        torch.tensordot(torch.as_tensor(w), unit, 1).norm(dim=0)
        for w in wave_of_groups(net, beat, FRAMES).T
    ]
    first = (mark["ascending"] + mark["arch"]) / 2 + 10
    cuts = [mark["junction"], first, mark["isthmus"], mark["isthmus"] + 160, mark["isthmus"] + 250]
    a, own = flow.cells.along_mm, flow.cells.part == 0
    names = ("ascending", "arch", "descending", "diaphragm")
    return {
        n: max(float(v[own & (a > lo) & (a < hi)].mean()) for v in speed)
        for n, lo, hi in zip(names, cuts, cuts[1:], strict=False)
    }


@pytest.mark.parametrize(("sex", "age", "level"), LEVELS)
def test_the_whole_aorta_is_as_fast_as_that_of_healthy_adults(sex, age, level):
    mean, sd = PUBLISHED[sex, age][level]
    assert abs(peaks(sex, age)[level] - mean) < 2 * sd


@pytest.mark.parametrize("disease", list(ad.DISEASES))
def test_a_sick_aorta_still_loses_no_blood(disease):
    sick = ad.diseased_aorta(whole(), disease, 0.6).net
    beat = aa.aortic_speeds(sick)
    flow = solve(sick, SMALL, "cpu", profile="plug")
    waves = wave_of_groups(sick, beat, FRAMES)
    assert len(waves) == len(flow.by_wave) == len(groups_of(sick)) + 1 + bool(sick.swing)
    ends = own_waves(sick, beat)
    for frame in (3, 12):
        now = at_frame(flow, waves / waves.mean(1)[0], frame)
        for name, own in ends.items():
            place = sick.parts[name].places_mm[-1] - 9.0
            assert float(through(now, name, [place])[0]) == pytest.approx(own[frame], abs=1e-6), (
                name
            )


def test_refusals_and_nets_without_a_reservoir():
    chest = aa.thoracic_net(body(step=5.0, slices=3)[0].record)
    assert "reservoir" not in chest.record() and whole().record()["reservoir"] == ["aorta"]
    for change in ({"reservoir": ("nobody",)}, {"waves": {}}):
        with pytest.raises(ValueError, match="reservoir"):
            replace(whole(), **change)
    layers = paint_nets(
        belly(slices=6), {"y": replace(fork({"right": FLAT}), reservoir=("trunk",))}
    )
    with pytest.raises(ValueError, match="reservoir"):
        vessel_flow(layers, speeds=SPEED, walls=Walls())


def test_a_slab_with_the_whole_arch_is_served_wherever_it_ends_below():
    """Beside a mouth a trace of blood leaves the slab and comes back; in a slab with the valve it was all that entered."""
    flow = solved()
    at = flow.cells.at[:, 2]
    own = flow.cells.part == 0
    valve = int(at[own][flow.cells.along_mm[own].argmin()])
    share = [comes_back(flow, at >= low) for low in range(int(at.min()) + 2, valve - 2)]
    # The few above the bound graze the mouths of the kidneys' arteries.
    assert 0 < max(share) < 0.05 and sum(s > 0.01 for s in share) <= 3
    # One that cuts the arch gets back all that goes down the body.
    arch = int(at[own].max())
    cut = (at >= valve - 5) & (at < (valve + arch) // 2)
    assert comes_back(flow, cut) == pytest.approx(0.4, abs=0.03)
