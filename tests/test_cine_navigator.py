"""A navigator lets the scanner read at end-expiration alone, and the heart goes on."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from spectramr_io import patient_motion as pm
from spectramr_io.cine_navigator import Navigator, navigated
from spectramr_io.cine_order import _prospective
from spectramr_io.heart_rhythm import true_waves

HEART = pm.Heartbeat(800.0, 0.1, gate_ms=10.0)
BODY = pm.Physiology(pm.Breathing(4.3, 0.2), HEART)


def heart(*args):
    got = navigated(BODY, *args)[0].heartbeat
    assert got is not None and got.triggers_s is not None
    return got


def test_the_taken_waves_are_those_of_the_window():
    _, record = navigated(BODY, Navigator(0.3), 200.0)
    taken = np.asarray(heart(Navigator(0.3), 200.0).triggers_s)
    waves = true_waves(HEART, 200.0)
    breath = pm.breathing_state(waves[waves <= 200.0], BODY.breathing)
    assert np.isin(taken, waves).all() and len(taken) == int((breath <= 0.3).sum())
    assert 0 < record["efficiency"] < 1 and record["taken"] == len(taken)
    # The window of the breath sets the efficiency: every phase of the breath is met alike.
    phase = pm.breathing_state(np.linspace(0, 4.3, 4001), BODY.breathing)
    assert record["efficiency"] == pytest.approx(float((phase <= 0.3).mean()), abs=0.05)


def test_every_line_is_read_just_after_a_taken_wave():
    got = heart(Navigator(0.2), 300.0)
    _, _, time = _prospective(32, 6, 0.004, 8, got)
    waves = np.asarray(got.triggers_s)
    late = time - waves[np.searchsorted(waves, time, side="right") - 1]
    assert late.min() >= 0.01 - 1e-9 and late.max() < 0.01 + 48 * 0.004
    read = pm.breathing_state(time, BODY.breathing)
    free = _prospective(32, 6, 0.004, 8, HEART)[2]
    assert read.max() < 0.6 * pm.breathing_state(free, BODY.breathing).max()


def test_errors_are_drawn_from_the_seed():
    one, again, other = (heart(Navigator(0.3, 0.1, s), 100.0).triggers_s for s in (1, 1, 2))
    assert one == again != other


@pytest.mark.parametrize("bad", [{"window": 0.0}, {"window": 1.5}, {"error": -1.0}])
def test_bad_navigators(bad):
    with pytest.raises(ValueError, match="Navigator"):
        Navigator(**bad)


def test_refusals():
    with pytest.raises(ValueError, match="breathes"):
        navigated(pm.Physiology(None, HEART), Navigator(), 10.0)
    with pytest.raises(ValueError, match="gate_ms"):
        navigated(pm.Physiology(BODY.breathing, pm.Heartbeat(800.0)), Navigator(), 10.0)
    with pytest.raises(ValueError, match="scan_s"):
        navigated(BODY, Navigator(), 0.0)
