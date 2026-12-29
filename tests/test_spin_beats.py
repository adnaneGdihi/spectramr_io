"""Blood that beats, followed pulse by pulse, against points that have the velocity of the beat at every pulse."""

import dataclasses

import numpy as np
import pytest
import torch
from _moving_spins import pulse_times, steady_flow
from _pulse_helpers import N, sequence
from spectramr_io.blood_flow import BloodFlow
from spectramr_io.heart_rhythm import END_SYSTOLE, Heartbeat
from spectramr_io.spin_physics import FlowHistory
from spectramr_io.velocity_field import VelocityField
from test_spin_motion import FAMILIES, T1, T2, apart, cloud, flips, played, smooth_object

FAST, SLOW = 0.06, 0.015


def points(seq, velocity, count):
    """What points give that move along z with ``velocity`` ``(period, 3)`` m/s."""
    lengths = np.diff(pulse_times(seq), append=seq.duration_s)
    way = float(velocity[:, 2] @ lengths) + 0.002
    low, high = -0.0075 - way, 0.0075
    at, weights = cloud(low, high, int(count * (high - low) / 0.02))
    return steady_flow(seq, 1.5, at, velocity, weights, T1, T2, flips(seq)) / N


def label_flow(heartbeat):
    m = smooth_object()
    flow = BloodFlow(100 * FAST, 100 * SLOW, profile="plug", heartbeat=heartbeat)
    all_blood = torch.zeros(m.pd.shape, dtype=torch.uint8)
    return dataclasses.replace(m, flow=flow, labels=all_blood, label_names=("blood",))


def along_z(fast):
    out = np.zeros((len(fast), 3))
    out[:, 2] = np.where(fast, FAST, SLOW)
    return out


@pytest.mark.parametrize("family", ["gradient_echo", "balanced_ssfp"])
def test_every_period_has_the_velocity_of_its_part_of_the_beat(family):
    seq = sequence(family, **FAMILIES[family])
    rr = 0.4 * seq.duration_s
    fast = (pulse_times(seq) / rr + 0.2) % 1.0 < END_SYSTOLE
    assert 4 < fast.sum() < len(fast) - 4
    got = played(seq, label_flow(Heartbeat(1e3 * rr, start=0.2)), flow=FlowHistory(reach_ms=60.0))
    assert apart(got, points(seq, along_z(fast), 96000)) < 0.01
    # One period late, or the mean over the beat, is not it.
    assert apart(got, points(seq, along_z(np.roll(fast, 1)), 24000)) > 0.03
    mean = 0 * along_z(fast) + [0, 0, END_SYSTOLE * FAST + (1 - END_SYSTOLE) * SLOW]
    assert apart(got, points(seq, mean, 24000)) > 0.03


def test_every_period_has_the_frame_of_a_velocity_field():
    seq = sequence("gradient_echo", **FAMILIES["gradient_echo"])
    rr, speeds, m = 0.5 * seq.duration_s, np.array([0.015, 0.06, 0.03]), smooth_object()
    field = torch.zeros(3, 3, *m.pd.shape)
    field[:, 2] = torch.tensor(100 * speeds)[:, None, None]
    m = dataclasses.replace(m, flow=VelocityField(field, heartbeat=Heartbeat(1e3 * rr)))
    velocity = np.zeros((len(pulse_times(seq)), 3))
    velocity[:, 2] = speeds[np.floor(pulse_times(seq) / rr % 1.0 * 3).astype(int)]
    got = played(seq, m, flow=FlowHistory(reach_ms=60.0))
    assert apart(got, points(seq, velocity, 96000)) < 0.01


def test_a_gated_train_counts_its_excitations_and_not_its_pulses():
    seq = sequence("fast_spin_echo", **FAMILIES["fast_spin_echo"])
    # Two shots a beat, 200 and 320 ms after the R wave, on both sides of the end-systole at 280 ms.
    beat = Heartbeat(800.0, gate_ms=200.0, shots_per_beat=2)
    shot = np.floor(pulse_times(seq) / 0.12 + 1e-6).astype(int)
    fast = 0.2 + pulse_times(seq) - 0.24 * (shot // 2) < 0.28
    got = played(seq, label_flow(beat), flow=FlowHistory(reach_ms=60.0))
    assert apart(got, points(seq, along_z(fast), 384000)) < 0.03
