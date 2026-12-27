"""Flowing blood against spins followed one by one, and the gradient moment against its closed form."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _flow_reference import readouts, seen_sum

torch = pytest.importorskip("torch")

from spectramr_io import blood_flow as bf
from spectramr_io import gpu
from spectramr_io import patient_motion as pm
from spectramr_io import patient_twin as pt
from spectramr_io.flow_moments import echo_moments
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.sequence_blocks import Geometry, Writer
from spectramr_io.sequence_library import write_sequence
from spectramr_io.velocity_field import VelocityField

N, FOV = 32, 400.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None, snr0=50.0)


def sequence(family="gradient_echo", **kw):
    args = {"tr_ms": 10.0, "te_ms": 4.0, "flip_deg": 30.0, "dummies": 60} | kw
    if family == "balanced_ssfp":
        args = {"tr_ms": args["tr_ms"], "flip_deg": args["flip_deg"], "dummies": args["dummies"]}
    if family == "spin_echo":
        args = {"tr_ms": 500.0, "te_ms": 20.0, "dummies": 4, "dwell_us": 20.0}
    text = write_sequence(family, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, **args)
    return read_pulseq(text.encode())


def patient(device="cpu"):
    spec = pt.PatientSpec("heart", "healthy", 1)
    return pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0, device=device)


def followed(share, flip, e1, e2, positions=4000):
    """Spins spread evenly through a slice of thickness 1 that move ``share`` per pulse: each is
    followed through its own 3-D Bloch recursion since it entered, from equilibrium."""
    z = (np.arange(positions) + 0.5) / positions
    seen = np.floor(z / share).astype(int) if share > 0 else np.full(positions, 3000)
    seen = np.minimum(seen, 3000)
    m, signal = np.array([0.0, 0.0, 1.0]), []
    c, s = math.cos(flip), math.sin(flip)
    turn = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    for _ in range(seen.max() + 1):
        m = turn @ m
        signal.append(m[1])
        # relaxation over TR, and the alternation of the pulse phase of a balanced sequence
        m = np.array([0.0, -e2 * m[1], 1 + (m[2] - 1) * e1])
    steady = followed_steady(turn, e1, e2)
    return float(np.asarray(signal)[seen].mean() / steady)


def followed_steady(turn, e1, e2):
    m = np.array([0.0, 0.0, 1.0])
    for _ in range(20000):
        after = turn @ m
        m = np.array([0.0, -e2 * after[1], 1 + (after[2] - 1) * e1])
    return (turn @ m)[1]


@pytest.mark.parametrize("balanced", [False, True])
def test_inflow_is_the_mean_over_spins_followed_one_by_one(balanced):
    tr, t1, t2, flip, d = 0.01, 1.9, 0.25, math.radians(40), 0.008
    share = np.array([0.0, 0.01, 0.13, 0.5, 0.97, 1.0, 3.0])
    got = bf.inflow_ratio(
        share * d / tr, thickness_m=d, tr_s=tr, flip_rad=flip, t1_s=t1, t2_s=t2,
        balanced=balanced,
    )  # fmt: skip
    e2 = math.exp(-tr / t2) if balanced else 0.0
    want = [followed(s, flip, math.exp(-tr / t1), e2) for s in share]
    assert got == pytest.approx(want, rel=2e-3)
    assert got[0] == 1.0, "blood at rest is the steady state"
    fresh = followed(2.0, flip, math.exp(-tr / t1), e2)
    assert got[-1] == pytest.approx(fresh, rel=1e-9) and got[-1] > 2.0


def bipolar(axis, area, us, refocused):
    """One line whose gradient echo follows two lobes of moment ``+-area`` (``+ +`` around a
    refocusing pulse), back to back or ``us`` plus the pulse apart."""
    w = Writer(Geometry(matrix=(16, 16), fov_mm=(200.0, 200.0), slice_mm=10.0))
    w.pulse(90.0, 0.0, "e")
    w.move(us, "lobe", **{axis: area})
    if refocused:
        start = w.time
        w.pulse(180.0, 0.0, "r")
        gap = w.time - start
    w.move(us, "lobe", **{axis: area if refocused else -area})
    w.wait(2000, "gap")
    w.read()
    return read_pulseq(w.text("bipolar").encode()), us + (gap if refocused else 0)


@pytest.mark.parametrize("refocused", [False, True])
def test_the_moment_of_a_pair_of_lobes_is_their_area_times_their_distance(refocused):
    area, us = 300.0, 800
    with_lobes, distance = bipolar("y", area, us, refocused)
    without, _ = bipolar("y", 0.0, us, refocused)
    if not refocused:
        without, _ = bipolar("y", 1e-12, us, refocused)
    got, _ = echo_moments(with_lobes, 3.0)
    base, _ = echo_moments(without, 3.0)
    # ``int g t``: -A d for +A then -A; around a refocusing pulse the first counts negated.
    want = area * distance * 1e-6 * (1.0 if refocused else -1.0)
    assert (got - base)[0, 1] == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["gradient_echo", "balanced_ssfp", "spin_echo"])
def test_blood_at_rest_is_the_plain_play_and_the_rest_of_the_patient_is_untouched(device, family):
    seq, maps = sequence(family), patient(device)
    fine = {"matrix": (N, N), "noise_seed": None, "min_amplitude": 1e-3}
    kw = fine | {"noise_seed": 5}
    want = play(seq, maps, SCANNER, **kw).signal
    rest = bf.BloodFlow(0.0, 0.0)
    got = play(seq, replace(maps, flow=rest), SCANNER, **kw).signal
    assert torch.equal(got, want)
    moving = replace(maps, flow=bf.BloodFlow(60.0, 20.0, velocity_phase=False))
    changed = play(seq, moving, SCANNER, **fine).signal
    quiet = play(seq, maps, SCANNER, **fine).signal
    blood = play(seq, bf.blood_only(maps), SCANNER, **fine).signal
    factors = bf.blood_flow_factors(seq, moving, moving.flow)
    each = torch.as_tensor(np.repeat(factors, N), dtype=torch.complex64, device=quiet.device)
    scale = float(quiet.abs().max())
    assert torch.allclose(changed, quiet + (each - 1) * blood, rtol=0, atol=3e-6 * scale)
    if family != "spin_echo":
        assert float(factors.real.min()) > 1.2, "fresh blood is brighter"
    else:
        assert np.allclose(factors, 1), "a spin echo gets no inflow"


def test_a_velocity_loses_signal_as_a_laminar_profile_does():
    seq, maps = sequence(), patient()
    flow = bf.BloodFlow(30.0, 30.0, inflow=False)
    moments, _ = echo_moments(seq, 3.0)
    got = bf.blood_flow_factors(seq, maps, flow)
    u = moments[:, 2] * 0.6  # turns across the spread from 0 to 2 x 0.3 m/s
    want = np.exp(-1j * math.pi * u) * np.sinc(u)
    assert np.abs(got - want).max() < 2e-3
    assert np.abs(got).max() < 0.99, "the slice selection is not flow compensated"
    plug = bf.blood_flow_factors(seq, maps, replace(flow, profile="plug"))
    assert np.abs(plug - np.exp(-2j * math.pi * moments[:, 2] * 0.3)).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("way", ["play", "field", "scan"])
@pytest.mark.parametrize("family", ["gradient_echo", "spin_echo", "echo_planar"])
@pytest.mark.parametrize("leaves", [False, True])
def test_blood_is_displaced_along_the_readout(leaves, family, way, device):
    """Oblique flow in the plane against a direct sum over its cells with the first moment of every
    sample, both integrated from the text of the file, without what is out of the image by then."""
    if way == "scan" and family != "spin_echo":
        pytest.skip("scan serves a spin echo")
    options = {
        "gradient_echo": {"tr_ms": 20.0, "te_ms": 6.0, "flip_deg": 20.0},
        "spin_echo": {"tr_ms": 500.0, "te_ms": 15.0, "dwell_us": 20.0},
        "echo_planar": {"te_ms": 30.0, "dwell_us": 10.0},
    }[family]
    geometry = {"matrix": (N, N), "fov_mm": (FOV, FOV), "slice_mm": 8.0}
    dummies = {} if family == "echo_planar" else {"dummies": 0}
    t2 = {"gradient_echo": 4.0, "spin_echo": 20.0, "echo_planar": 1000.0}[family]
    k, m1, t = readouts(write_sequence(family, **geometry, **options, **dummies))
    many = {} if family == "echo_planar" else {"dummies": 300 if family == "gradient_echo" else 20}
    seq = read_pulseq(write_sequence(family, **geometry, **options, **many).encode())
    maps, (speed, along) = patient(device), (60.0, np.array([0.8, 0.6, 0.0]))
    if leaves and family == "gradient_echo":
        speed = 120.0
    keep = torch.zeros(maps.pd.shape, dtype=torch.bool, device=maps.pd.device)
    keep[20:24, slice(-6, None) if leaves else slice(30, 36)] = True
    blood = maps.label_names.index("blood")
    full = lambda value: torch.full_like(maps.pd, value)  # noqa: E731
    maps = replace(
        maps, labels=torch.where(keep, blood, 0).to(maps.labels.dtype), pd=keep.float(),
        t1_ms=full(800.0), t2_ms=full(t2), ppm=full(0.0),
    )  # fmt: skip
    flow = bf.BloodFlow(speed, speed, "laminar", tuple(along), inflow=False)
    speeds = speed * 1e-2 * bf.PROFILES["laminar"]
    if way == "field":
        v = torch.as_tensor(speed * along, dtype=torch.float32, device=keep.device)
        flow, speeds = VelocityField(v[:, None, None] * keep, inflow=False), np.array([speed * 1e-2])
    if way == "scan":
        got = scan(seq, replace(maps, flow=flow), SCANNER, noise_seed=None).kspace[0]
    else:
        kw = {"matrix": (N, N), "noise_seed": None, "min_amplitude": 1e-5}
        if family == "spin_echo":
            kw["min_amplitude"] = 1e-3
        got = play(seq, replace(maps, flow=flow), SCANNER, **kw).signal[0]
    row, col = np.nonzero(keep.cpu().numpy())
    cell = FOV / N / maps.oversample
    at = lambda i: -(N // 2 + 0.5) * FOV / N + (i + 0.5) * cell  # noqa: E731
    where = np.stack([at(col), at(row), 0.0 * row]) * 1e-3

    edge = np.array([-(N // 2 + 0.5), N // 2 - 0.5]) * FOV / N * 1e-3

    def summed(moment):
        # Every cell has every speed of the profile, 16 of them at a time.
        mixed = 0.0
        for some in np.array_split(speeds, max(1, len(speeds) // 16)):
            place = np.repeat(where, len(some), 1)
            v = along[:, None] * np.tile(some, len(row))
            mixed += seen_sum(k, moment, t, place, v, edge)
        return (mixed * np.exp(-t / (t2 * 1e-3))).ravel()

    want, middle = summed(m1), summed(np.repeat(m1[:, N // 2 : N // 2 + 1], N, 1))
    got = got.cpu().numpy().ravel()
    scale = np.vdot(want, got) / np.vdot(want, want)
    assert np.linalg.norm(got - scale * want) < 3e-3 * np.linalg.norm(got)
    assert np.linalg.norm(middle - want) > 0.1 * np.linalg.norm(want), "the test can see it"


def test_each_readout_of_a_beating_heart_takes_the_velocity_of_its_part_of_the_beat():
    seq, maps = sequence(), patient()
    beat = pm.Heartbeat(100.0, 0.0)
    flow = bf.BloodFlow(80.0, 5.0, heartbeat=beat)
    got = bf.blood_flow_factors(seq, maps, flow)
    fast = bf.blood_flow_factors(seq, maps, replace(flow, heartbeat=None, systole=True))
    slow = bf.blood_flow_factors(seq, maps, replace(flow, heartbeat=None, systole=False))
    early = pm.in_systole([e.t_excitation_s for e in seq.timeline()], beat, 0.01)
    assert early.any() and not early.all()
    assert np.array_equal(got, np.where(early, fast, slow))
    # A beat so long that every readout falls in systole.
    long = replace(flow, heartbeat=pm.Heartbeat(1e6, 0.0))
    assert np.array_equal(bf.blood_flow_factors(seq, maps, long), fast)
    mean = replace(flow, heartbeat=None).velocity()
    assert mean == pytest.approx(0.35 * 80 + 0.65 * 5)


@pytest.mark.parametrize("device", DEVICES)
def test_the_closed_form_and_the_engine_agree_on_flowing_blood(device):
    seq, maps = sequence("spin_echo"), patient(device)
    flow = replace(maps, flow=bf.BloodFlow(20.0, 20.0))
    still = [scan(seq, m, SCANNER, noise_seed=None).kspace for m in (maps, flow)]
    blood = scan(seq, bf.blood_only(maps), SCANNER, noise_seed=None).kspace
    factors = bf.blood_flow_factors(seq, flow, flow.flow)
    f = torch.as_tensor(factors, dtype=torch.complex64, device=blood.device)[None, :, None]
    assert torch.allclose(
        still[1], still[0] + (f - 1) * blood, rtol=0, atol=1e-6 * float(still[0].abs().max())
    )
    assert not torch.equal(still[0], still[1])


@pytest.mark.parametrize(
    "bad", [{"profile": "turbulent"}, {"systolic_cm_s": -1.0}, {"direction": (0, 0, 0)}]
)
def test_an_unknown_profile_or_a_negative_velocity_is_refused(bad):
    with pytest.raises(ValueError, match="BloodFlow"):
        bf.BloodFlow(**bad)
