"""An object that moves, and blood, while a sequence plays: against points that move under the Bloch equations."""

import dataclasses

import numpy as np
import pytest
import torch
from _moving_spins import signal, steady_flow
from _pulse_helpers import FOV, GRE, N, maps, on_cuda, sequence
from spectramr_io import _native, gpu
from spectramr_io.blood_flow import BloodFlow
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations, profile_scales
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.spin_physics import FlowHistory, MotionPath, SpinPhysics
from spectramr_io.velocity_field import VelocityField

T1, T2, OS, POINTS = 0.3, 0.06, 2, 24000
SCANNER = ScannerCondition(
    1.5, n_coils=1, coil_seed=None, errors=ScannerErrors(slice_profile="bloch", slice_bins=45)
)
PLAIN = dataclasses.replace(SCANNER, errors=None)
ONE_LINE = {**GRE, "matrix": (N, N), "dummies": 3}
FAMILIES = {
    "gradient_echo": ONE_LINE,
    "fast_spin_echo": {"tr_ms": 120.0, "te_ms": 20.0, "echo_train": 4, "echo_spacing_ms": 10.0, "dummies": 0},
    "balanced_ssfp": {"tr_ms": 6.0, "flip_deg": 40.0, "dummies": 4},
}  # fmt: skip


def blob(x, y):
    return np.exp(-((x - 0.012) ** 2 + (y + 0.017) ** 2) / 2 / 0.008**2)


def smooth_object(**kw):
    """A Gaussian of one tissue, whose spectrum ends well inside of the band of the cells."""
    c = ((np.arange(N * OS) + 0.5) / OS - 0.5 - N // 2) * FOV[0] / N * 1e-3
    pd = torch.tensor(blob(c[None], c[:, None]), dtype=torch.float32)
    one = torch.ones_like(pd)
    base = maps()
    return dataclasses.replace(
        base, t1_ms=1e3 * T1 * one, t2_ms=1e3 * T2 * one, pd=pd * (pd > 1e-5), adc=0 * one, ppm=0 * one, oversample=OS, **kw
    )  # fmt: skip


def cloud(low, high, n):
    """Quasi-random points of the object extruded along z from ``low`` to ``high`` m, and their weights."""
    g = 1.2207440846057596
    u = (0.5 + np.outer(np.arange(1, n + 1), [1 / g, 1 / g**2, 1 / g**3])) % 1
    x, y, z = (
        0.012 + (u[:, 0] - 0.5) * 0.064,
        -0.017 + (u[:, 1] - 0.5) * 0.064,
        low + u[:, 2] * (high - low),
    )
    w = blob(x, y) * (0.064 / 0.005) ** 2 / OS**2 * (high - low) / 0.005 / n
    keep = w > 1e-4 * w.max()
    return np.stack([x, y, z], 1)[keep], w[keep]


def flips(seq):
    z = np.linspace(-7.5, 7.5, 1025)
    table = profile_scales(seq, "bloch", z)
    selects = [p["gz"] != 0 for p in _native.sequence_pulses(seq.native)]
    return lambda i, at: (
        np.interp(at * 1e3, z, table[:, i], 0, 0) if selects[i] else np.ones_like(at)
    )


def path(kind, end=2.0):
    t = np.linspace(0, end, 201)
    zero = 0 * t
    wave = lambda size, period: size * np.sin(2 * np.pi * t / period)  # noqa: E731
    shift, turn = {
        "rest": ((zero, zero, zero), (zero, zero, zero)),
        "through": ((zero, zero, wave(2, 0.7)), (zero, zero, zero)),
        "in_plane": ((wave(3, 0.3), 20 * t, zero), (zero, zero, wave(8, 0.5))),
    }[kind]
    rows = [
        [(float(a), float(b), float(c)) for a, b, c in zip(*v, strict=True)] for v in (shift, turn)
    ]
    return MotionPath(tuple(t), tuple(rows[0]), tuple(rows[1]))


def played(seq, m, scanner=SCANNER, **physics):
    physics = SpinPhysics(**physics) if physics else None
    return play(
        seq, m, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-5, physics=physics
    ).signal


def apart(a, b):
    a, b = (np.asarray(v.cpu() if isinstance(v, torch.Tensor) else v).ravel() for v in (a, b))
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("kind", ["through", "in_plane"])
def test_an_object_that_moves_all_the_time_gives_what_its_points_do(kind):
    seq, way = sequence("gradient_echo", **ONE_LINE), path(kind)
    points, weights = cloud(-0.0125, 0.0125, POINTS)

    def at(t):
        turn, shift = way.at([t])
        return points @ turn[0].T + shift[0] * 1e-3

    want = signal(seq, 1.5, at, weights, T1, T2, flips(seq)) / N
    got = played(seq, smooth_object(), path=way)
    assert apart(got, want) < 0.02
    assert apart(played(seq, smooth_object()), want) > 3 * apart(got, want)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_path_at_rest_is_a_play_at_rest(family):
    seq = sequence(family, **FAMILIES[family])
    assert (
        apart(played(seq, smooth_object(), path=path("rest")), played(seq, smooth_object())) < 2e-4
    )


def test_a_path_that_steps_between_the_excitations_is_the_motion_of_the_scanner():
    # Long after a pulse nothing is left to see the step, which lies just before the next.
    seq = sequence("gradient_echo", **{**ONE_LINE, "tr_ms": 400.0, "dummies": 0})
    n, m = excitations(seq), smooth_object()
    shift = np.array([[0.5 * i, -0.3 * i, 0.0] for i in range(n)])
    turn = np.array([[0.0, 0.0, 0.4 * i] for i in range(n)])
    starts = np.array([e.t_excitation_s for e in seq.timeline()])
    times = np.stack([starts - 2e-3, starts + 0.39], 1).ravel()
    way = MotionPath(
        tuple(times),
        *(tuple((a, b, c) for a, b, c in np.repeat(v, 2, 0).tolist()) for v in (shift, turn)),
    )
    moved = dataclasses.replace(PLAIN, errors=ScannerErrors(motion=Motion(shift, turn)))
    assert apart(played(seq, m, PLAIN, path=way), played(seq, m, moved)) < 3e-3


def vessel(v_cm_s, **kw):
    m = smooth_object()
    field = torch.zeros(3, *m.pd.shape)
    field[2] = v_cm_s
    return dataclasses.replace(m, flow=VelocityField(field, **kw))


def flowing_points(seq, speed, count):
    """What ``count`` points a slab of 20 mm, all at ``speed`` m/s along z, give."""
    long = seq.duration_s
    low, high = -0.0075 - max(speed, 0) * long, 0.0075 + max(-speed, 0) * long
    points, weights = cloud(low, high, int(count * (high - low) / 0.02))
    velocity = np.array([0.0, 0.0, speed])
    return steady_flow(seq, 1.5, points, velocity, weights, T1, T2, flips(seq)) / N


@pytest.mark.parametrize(
    ("family", "speed", "count", "limit"),
    # The crushers leave a random sum in the reference. In the train it is 0.11, 0.06 and 0.013 for 24, 96 and 384
    # thousand points; with one echo it goes on to 0.0014 for 1.5 million.
    [
        ("gradient_echo", 0.05, 96000, 0.01),
        ("balanced_ssfp", 0.1, 24000, 0.01),
        ("fast_spin_echo", 0.05, 384000, 0.02),
    ],
)
def test_blood_that_passes_the_slice_gives_what_its_points_do(family, speed, count, limit):
    seq = sequence(family, **FAMILIES[family])
    want = flowing_points(seq, speed, count)
    got = played(seq, vessel(100 * speed), flow=FlowHistory(reach_ms=60.0))
    assert apart(got, want) < limit
    assert apart(played(seq, smooth_object()), want) > 0.1


def test_the_two_references_are_one():
    seq = sequence("fast_spin_echo", **FAMILIES["fast_spin_echo"])
    points, weights = cloud(-0.0075, 0.0075, 1000)
    velocity = np.array([0.02, -0.01, 0.05])
    want = signal(seq, 1.5, lambda t: points + velocity * t, weights, T1, T2, flips(seq))
    got = steady_flow(seq, 1.5, points, velocity, weights, T1, T2, flips(seq))
    assert apart(got, want) < 1e-9


@pytest.mark.parametrize("ti_ms", [None, 40.0])
@pytest.mark.parametrize("speed", [0.05, -0.2])
def test_blood_along_z_is_an_endless_object_that_moves_there(speed, ti_ms):
    """The window of the blood and the path of an object are written apart; with an inversion ahead too. What is
    left is their bins: 7e-3, 6e-4 and 3e-4 for 45, 90 and 180 at -0.2 m/s."""
    train = {**FAMILIES["fast_spin_echo"], "tr_ms": 160.0, "ti_ms": ti_ms}
    seq = sequence("fast_spin_echo", **train, ideal_spoiling=ti_ms is not None)
    scanner = dataclasses.replace(
        SCANNER, errors=ScannerErrors(slice_profile="bloch", slice_bins=90)
    )
    end = seq.duration_s + 0.1
    still = (0.0, 0.0, 0.0)
    way = MotionPath((0.0, end), (still, (0.0, 0.0, 1e3 * speed * end)), (still, still))
    blood = played(seq, vessel(100 * speed), scanner, flow=FlowHistory(reach_ms=60.0))
    assert apart(blood, played(seq, smooth_object(), scanner, path=way)) < 2e-3
    assert apart(blood, played(seq, smooth_object(), scanner)) > 0.1


def test_blood_at_a_crawl_is_blood_at_rest():
    seq = sequence("fast_spin_echo", **FAMILIES["fast_spin_echo"])
    assert apart(played(seq, vessel(1e-4), flow=FlowHistory()), played(seq, smooth_object())) < 3e-3


def test_the_phase_of_blood_in_the_plane_is_that_of_the_velocity_field():
    seq = sequence("gradient_echo", **{**ONE_LINE, "tr_ms": 400.0, "dummies": 0})
    m = smooth_object()
    field = torch.zeros(3, *m.pd.shape)
    field[0] = 8.0
    m = dataclasses.replace(m, flow=VelocityField(field, inflow=True))
    followed, factors = played(seq, m, PLAIN, flow=FlowHistory()), played(seq, m, PLAIN)
    assert apart(followed, factors) < 5e-3
    assert apart(followed, played(seq, smooth_object(), PLAIN)) > 0.02


def test_fast_blood_leaves_the_slice_between_the_pulses_of_a_spin_echo():
    kw = {"tr_ms": 900.0, "te_ms": 12.0, "echo_train": 4, "echo_spacing_ms": 12.0, "dummies": 0}
    seq = sequence("fast_spin_echo", **kw)
    fast, rest = played(seq, vessel(60.0), flow=FlowHistory()), played(seq, smooth_object())
    # In the 6 ms between the two pulses it goes 3.6 mm, which leaves 1.4 of the 5 mm.
    assert float(fast.norm() / rest.norm()) < 1.4 / 5.0


def test_laminar_blood_of_the_label_is_followed_and_the_rest_stays():
    m = smooth_object()
    labels = torch.zeros(m.pd.shape, dtype=torch.uint8)
    labels[:, : N * OS // 2 + 2] = 1
    m = dataclasses.replace(m, labels=labels, label_names=("tissue", "blood"))
    seq = sequence("gradient_echo", **ONE_LINE)
    still = played(seq, dataclasses.replace(m, flow=BloodFlow(1e-4, 1e-4)), flow=FlowHistory())
    assert apart(still, played(seq, m)) < 1e-3
    flows = dataclasses.replace(m, flow=BloodFlow(20.0, 20.0))
    more = [played(seq, flows, flow=FlowHistory(velocities=v)) for v in (32, 64)]
    assert apart(more[0], more[1]) < 0.02
    assert apart(more[0], still) > 0.1


def test_a_volume_moves_through_its_slab():
    thin = [dataclasses.replace(smooth_object(), slice_mm=1.25) for _ in range(8)]
    empty = dataclasses.replace(thin[0], pd=0 * thin[0].pd)
    layers = [empty] * 2 + thin[:4] + [empty] * 2
    kw = {"tr_ms": 20.0, "te_ms": 6.0, "flip_deg": 20.0, "dummies": 2, "partitions": 4}
    seq = sequence("gradient_echo", matrix=(N, N), slice_mm=10.0, **kw)
    both = [
        play_volume(
            seq, stack, PLAIN, matrix=(4, N, N), slab_mm=10.0, noise_seed=None, physics=physics
        ).signal
        for stack, physics in (
            (layers, SpinPhysics(path=MotionPath((0.0,), ((0.0, 0.0, 1.25),), ((0.0, 0.0, 0.0),)))),
            ([empty] * 3 + thin[:4] + [empty], None),
        )
    ]
    assert apart(*both) < 1e-3


@pytest.mark.skipif(not (gpu.available() and torch.cuda.is_available()), reason="no CUDA device")
@pytest.mark.parametrize("kind", ["path", "flow"])
def test_moving_spins_on_cuda_are_those_of_the_cpu(kind):
    seq = sequence("fast_spin_echo", **FAMILIES["fast_spin_echo"])
    m, physics = smooth_object(), {"path": path("in_plane")}
    device = on_cuda(m)
    if kind == "flow":
        m, physics = vessel(20.0), {"flow": FlowHistory()}
        device = dataclasses.replace(on_cuda(m), flow=VelocityField(m.flow.velocity_cm_s.cuda()))
    got = played(seq, device, **physics)
    assert got.is_cuda and apart(got, played(seq, m, **physics)) < 1e-4
