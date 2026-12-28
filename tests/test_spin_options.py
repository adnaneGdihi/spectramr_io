"""``physics=`` of ``play`` and ``play_volume``: what it leaves alone, what it repeats and what it refuses by name."""

import dataclasses
from typing import Any, cast

import numpy as np
import pytest
import torch
from _pulse_helpers import GRE, N, apart, maps, sequence
from spectramr_io.blood_flow import BloodFlow
from spectramr_io.fat_pulse import FatPulse
from spectramr_io.full_pulses import FullPulses
from spectramr_io.perfusion_kinetics import Labelling
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations, rotation, rotations
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.spin_physics import (
    BoundPool,
    CellPools,
    FlowHistory,
    LabelledBlood,
    MotionPath,
    SpinPhysics,
)

SCANNER = ScannerCondition(1.5, n_coils=2, coil_seed=1)
HERE = (0.0, 0.0, 0.0)
STEP = MotionPath((0.0, 1.0), (HERE, (1.0, 0.0, 0.0)), (HERE, HERE))


def pools(m, rate=10.0, **kw):
    """Two water pools of a half each in every cell."""
    one = torch.ones(2, *m.pd.shape)
    link = torch.zeros(2, 2, *m.pd.shape)
    link[0, 1], link[1, 0] = rate, rate
    given: dict[str, Any] = {
        "share": 0.5 * one, "t1_ms": 800.0 * one, "t2_ms": torch.stack([80 * one[0], 40 * one[0]]),
        "shift_ppm": (0.0, 1.0), "rate": link,
    }  # fmt: skip
    return CellPools(**{**given, **kw})


def run(physics, scanner=SCANNER, seed=5, m=None, seq=None, **kw):
    seq = seq or sequence(**GRE)
    return play(seq, m or maps(), scanner, matrix=(N, N), noise_seed=seed, physics=physics, **kw)


def test_options_that_are_off_leave_every_bit():
    assert torch.equal(run(SpinPhysics()).signal, run(None).signal)
    layers, seq = [maps(slice_mm=2.5)] * 2, sequence(**GRE)
    kw = {"matrix": (1, N, N), "slab_mm": 5.0, "noise_seed": 5}
    want = play_volume(seq, layers, SCANNER, **kw).signal
    assert torch.equal(play_volume(seq, layers, SCANNER, physics=SpinPhysics(), **kw).signal, want)


def test_the_seed_gives_the_noise_of_a_plain_play():
    option = SpinPhysics(pools=pools(maps()))
    first, again, other = (run(option, seed=s).signal for s in (5, 5, 6))
    assert torch.equal(first, again) and not torch.equal(first, other)
    noise = first - run(option, seed=None).signal
    plain = run(None).signal - run(None, seed=None).signal
    assert apart(noise, plain) < 1e-4


def test_a_volume_takes_the_pools_of_every_layer():
    layers, seq = [maps(slice_mm=2.5), maps(slice_mm=2.5, t2=50.0)], sequence(**GRE)
    each = tuple(pools(m, rate) for m, rate in zip(layers, (10.0, 40.0), strict=True))
    kw = {"matrix": (1, N, N), "slab_mm": 5.0, "noise_seed": None}
    both = play_volume(seq, layers, SCANNER, physics=SpinPhysics(pools=each), **kw).signal
    empty = [dataclasses.replace(m, pd=0 * m.pd) for m in layers]
    apiece = [
        play_volume(seq, stack, SCANNER, physics=SpinPhysics(pools=each), **kw).signal
        for stack in ([layers[0], empty[1]], [empty[0], layers[1]])
    ]
    assert apart(apiece[0] + apiece[1], both) < 1e-5
    with pytest.raises(ValueError, match="1 CellPools for 2 layers"):
        play_volume(seq, layers, SCANNER, physics=SpinPhysics(pools=each[:1]), **kw)


def moving_scanner():
    n = excitations(sequence(**GRE))
    shift = np.zeros((n, 3))
    shift[n // 2 :, 0] = 1.0
    return ScannerErrors(motion=Motion(shift, 0 * shift))


LATE = ScannerErrors(gradient_delay_us=(2.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("match", "physics", "scanner", "kw"),
    [
        ("use 'cells'", {"path": STEP}, {}, {"method": "tissues"}),
        ("concomitant", {"path": STEP}, {"concomitant": True}, {}),
        ("SpinPhysics\\(path", {"path": STEP}, {"errors": moving_scanner}, {}),
        ("FatPulse", {"path": STEP}, {"errors": lambda: ScannerErrors(fat_suppression=FatPulse())}, {}),
        ("moving spins", {"path": STEP}, {"errors": lambda: LATE}, {}),
        ("beside exchange", {"pools": lambda: pools(maps())}, {"errors": lambda: LATE}, {}),
        ("full pulses on moving", {"path": STEP}, {}, {"pulses": FullPulses()}),
        ("b0_spread_hz", {"path": STEP}, {"b0_spread_hz": (1.0, 0.0, 0.0)}, {}),
        ("hold no flow", {"flow": FlowHistory()}, {}, {}),
    ],
)  # fmt: skip
def test_what_is_not_served_together_is_refused_by_name(match, physics, scanner, kw):
    made = {k: v() if callable(v) else v for k, v in scanner.items()}
    options = SpinPhysics(**{k: v() if callable(v) else v for k, v in physics.items()})
    with pytest.raises(ValueError, match=match):
        run(options, dataclasses.replace(SCANNER, **made), **kw)


def test_flowing_maps_need_a_flow_history_beside_other_options():
    m = dataclasses.replace(
        maps(), flow=BloodFlow(10.0, 10.0), labels=torch.ones(N, N, dtype=torch.uint8), label_names=("tissue", "blood")
    )  # fmt: skip
    with pytest.raises(ValueError, match="FlowHistory"):
        run(SpinPhysics(pools=pools(m)), m=m)
    both = SpinPhysics(path=STEP, flow=FlowHistory())
    with pytest.raises(ValueError, match="blood in an object that moves"):
        run(both, m=m)


def test_values_that_mean_nothing_are_refused():
    m = maps()
    uneven = torch.zeros(2, 2, N, N)
    uneven[0, 1] = 10.0
    for match, make in (
        ("rate", lambda: dataclasses.replace(pools(m), rate=uneven)),
        ("turn of more than", lambda: MotionPath((0.0,), (HERE,), ((0.0, 0.0, 20.0),))),
        ("rise", lambda: MotionPath((0.0, 0.0), (HERE, HERE), (HERE, HERE))),
        ("bins", lambda: FlowHistory(bins=0)),
        ("reach_ms", lambda: FlowHistory(reach_ms=-1.0)),
        ("t1_blood_s", lambda: LabelledBlood((0.0,), 60.0, 1.0, Labelling(), 0.0)),
        ("starts_s", lambda: LabelledBlood((), 60.0, 1.0, Labelling(), 1.6)),
    ):
        with pytest.raises(ValueError, match=match):
            make()
    with pytest.raises(TypeError, match="CellPools"):
        SpinPhysics(pools=cast(Any, 3))
    with pytest.raises(TypeError, match="SpinPhysics"):
        run(STEP)


def test_rotations_are_the_rotation_of_every_row():
    turns = np.random.default_rng(3).uniform(-170.0, 170.0, (20, 3))
    want = np.stack([rotation(row) for row in turns])
    assert np.abs(rotations(turns) - want).max() < 1e-14


def test_the_record_holds_the_options_as_plain_values():
    import json

    bound = BoundPool(1, 10.0 * torch.ones(N, N), torch.zeros(N, N))
    label = LabelledBlood((0.0,), 60.0, 1.0, Labelling(), 1.6)
    record = SpinPhysics(pools(maps(), bound=bound), label, STEP, FlowHistory()).record
    assert record["simulated"] == "SIMULATED" and set(record) >= {"pools", "label", "path", "flow"}
    json.dumps(record)
