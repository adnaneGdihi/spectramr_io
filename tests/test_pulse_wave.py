"""The pulse wave: when the beat arrives, and that the mean flow stays."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io.pulse_wave import PulseWave, delayed, ways_mm
from spectramr_io.vessel_flow import Vessel, waveform
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_waves import one_wave, wave_of_groups

BEAT = Vessel(100.0, 10.0, (0, 0, 1))
NET = VesselNet(
    {
        "trunk": Path([[0, 0, 0], [0, 0, 300]], 8.0),
        "side": Path([[0, 0, 100], [90, 0, 100]], 4.0),
    },
    pulse=PulseWave(5.0, 1000.0),
)


def test_a_part_starts_where_it_leaves_its_parent():
    ways = ways_mm(NET)
    assert ways["trunk"] == 0.0
    assert ways["side"] == pytest.approx(100.0, abs=0.2)


def test_the_beat_comes_later_by_the_way_over_the_speed():
    frames, base = 40, wave_of_groups(NET, BEAT, 40)
    part, place = torch.tensor([0, 0, 1]), torch.tensor([0.0, 250.0, 25.0], dtype=torch.float64)
    out = delayed(one_wave(3, base, "cpu"), NET, BEAT, frames, part, place)
    rows = out.waves_cm_s[out.row.numpy()]
    # 250 mm at 5 m/s take 50 ms of a beat of 1 s, 125 mm 25 ms.
    for row, late in zip(rows, (0.0, 0.05, 0.025), strict=True):
        want = [waveform(BEAT, ((i + 0.5) / frames - late) % 1.0) for i in range(frames)]
        np.testing.assert_allclose(row, want, atol=100 * np.pi / 0.35 / 256)
    np.testing.assert_allclose(rows.mean(1), rows[0].mean(), rtol=0.01)


@pytest.mark.parametrize("kw", [{"speed_m_s": 0.0}, {"speed_m_s": 5.0, "rr_ms": -1.0}])
def test_what_no_artery_does_is_refused(kw):
    with pytest.raises(ValueError, match="PulseWave"):
        PulseWave(**kw)
