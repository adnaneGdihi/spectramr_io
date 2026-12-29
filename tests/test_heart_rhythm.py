"""The beats of a heart: the regular one unchanged, the irregular ones against their closed forms."""

import math
from dataclasses import replace

import numpy as np
import pytest
from spectramr_io import _native
from spectramr_io import heart_rhythm as hr
from spectramr_io import patient_motion as pm
from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.rhythm_draws import RHYTHMS, draw_beats, draw_triggers

T = np.arange(0, 12.0, 0.0137)


def old_shares(times, h, tr_s):
    """The formula before there were irregular beats."""
    rr = h.rr_ms * 1e-3
    if h.gate_ms is None:
        return times / rr + h.start
    shot = np.arange(len(times)) % h.shots_per_beat
    return (h.gate_ms * 1e-3 + shot * tr_s) / rr


@pytest.mark.parametrize(
    "h", [pm.Heartbeat(871.3, 0.37), pm.Heartbeat(871.3, 0.37, 600.0), pm.Heartbeat(930.0, 0.1, 50.0, 7)]
)  # fmt: skip
def test_a_regular_heart_keeps_its_bits(h):
    want = old_shares(T, h, 0.0123)
    state = pm.heart_state(T, h, 0.0123)
    assert np.array_equal(state.cycle, want)
    assert np.array_equal(state.contraction, pm.contraction(want))
    assert np.array_equal(pm.in_systole(T, h, 0.0123), want % 1.0 < pm.END_SYSTOLE)
    assert np.array_equal(hr.real_times(T, h, 0.0123), T)
    assert set(state.stroke) == {1.0}
    move = pm.Physiology(pm.Breathing(4.1, 0.2), h, levels=6)
    breath = np.asarray(_native.patient_breathing(T.tolist(), 4.1, 0.2))
    rounded = np.rint(np.stack([breath, pm.contraction(want)], 1) * 5) / 5
    assert np.array_equal(pm.phases(T, move, 0.0123), rounded)


def test_a_list_of_regular_beats_is_the_regular_heart():
    one = pm.Heartbeat(900.0, 0.37)
    many = replace(one, beats_ms=(900.0,) * 20, before=2)
    a, b = pm.heart_state(T, one, 0.01), pm.heart_state(T, many, 0.01)
    np.testing.assert_allclose(b.cycle, a.cycle, atol=1e-11)
    np.testing.assert_allclose(b.contraction, a.contraction, atol=1e-10)
    np.testing.assert_allclose(b.stroke, 1.0, atol=1e-12)
    np.testing.assert_array_equal(b.beat, a.beat)


def test_the_stroke_is_the_change_of_the_drawn_blood_area():
    maps = [
        render_patient(
            PatientSpec("heart", "healthy", 1), matrix=256, fov_mm=360, field_t=1.5, phase=(0, b)
        )
        for b in (0.0, 1.0)
    ]
    radius = [m.record["lv_radii_mm"][0] for m in maps]
    assert radius[1] / radius[0] == pytest.approx(hr.EJECTION, abs=1e-12)
    h = pm.Heartbeat(900.0, 0.0, beats_ms=(900.0, 500.0, 1200.0, 900.0, 900.0))
    b = hr._beats(h)
    area = lambda c: (1 - 0.36 * c) ** 2  # noqa: E731
    want = (area(b["start"]) - area(b["peak"])) / (1 - area(1.0))
    np.testing.assert_allclose(b["stroke"], want, atol=1e-12)


def test_a_beat_follows_the_beats_before_it():
    """Two intervals of 0.9 s, one of 0.5 s, then the rest: by hand from the stated laws."""
    h = pm.Heartbeat(900.0, 0.0, beats_ms=(900.0, 500.0, 900.0, 900.0))
    b = hr._beats(h)
    systole = 0.315 - 1.7e-3 * (60 / 0.5 - 60 / 0.9)
    np.testing.assert_allclose(b["systole"], [0.315, 0.315, systole, 0.315], atol=1e-12)
    # The third beat starts before the early filling, 0.189 s long, is over: 0.185 s after end-systole.
    rest = 0.259 + (b["peak"][1] - 0.259) * 0.5 * (1 + math.cos(math.pi * 0.185 / 0.189))
    left = rest - 0.259
    np.testing.assert_allclose(b["start"], [0, 0, left, 0], atol=1e-12)
    assert b["stroke"][0] == pytest.approx(1) and b["stroke"][1] == pytest.approx(1)
    assert b["stroke"][2] == pytest.approx(1 + 0.33 * math.log(5 / 9), abs=1e-12)
    # The state is continuous over every R wave and end-systole reads END_SYSTOLE.
    waves = np.cumsum([0.9, 0.5, 0.9])
    near = [pm.heart_state(waves + e, h, 0.01).contraction for e in (-1e-9, 1e-9)]
    np.testing.assert_allclose(*near, atol=1e-6)
    end = pm.heart_state(np.r_[0, waves] + b["systole"], h, 0.01)
    np.testing.assert_allclose(end.cycle % 1, pm.END_SYSTOLE, atol=1e-12)
    np.testing.assert_allclose(end.contraction, b["peak"], atol=1e-12)


def test_most_of_a_longer_interval_is_diastole():
    beats = hr._beats(pm.Heartbeat(900.0, beats_ms=(1200.0,) * 3 + (600.0,) * 3))
    long, short = beats["systole"][2], beats["systole"][5]
    assert long - short == pytest.approx(1.7e-3 * (100 - 50))
    assert (long - short) / (1.2 - 0.6) < 0.2


def test_the_history_before_the_scan_shapes_its_first_beat():
    first = lambda *beats, before: pm.heart_state(  # noqa: E731
        [0.0], pm.Heartbeat(900.0, 0.0, beats_ms=beats, before=before), 0.01
    ).stroke[0]
    assert first(900.0, before=0) == pytest.approx(1)
    assert first(500.0, 900.0, before=1) == pytest.approx(1 + 0.33 * math.log(5 / 9), abs=1e-9)


def test_the_drawn_rhythms_have_their_published_spread():
    base = pm.Heartbeat(926.0, 0.3)
    beats = lambda name, **kw: np.asarray(draw_beats(base, name, 5, 6000.0, **kw).beats_ms)  # noqa: E731
    normal = beats("variable")
    assert normal.mean() == pytest.approx(926, abs=5) and normal.std() == pytest.approx(
        50, rel=0.05
    )
    assert np.sqrt(np.mean(np.diff(normal) ** 2)) == pytest.approx(42, rel=0.05)
    wild = beats("atrial_fibrillation")
    assert wild.mean() == pytest.approx(926, rel=0.01)
    assert 0.19 < wild.std() / wild.mean() < 0.24
    assert wild.min() >= 926 * 573 / 834 - 1e-9 and wild.max() <= 926 * 1228 / 834 + 1e-9
    assert abs(np.corrcoef(wild[1:], wild[:-1])[0, 1]) < 0.05
    h = draw_beats(base, "ectopic", 5, 6000.0, sdnn_ms=0.0)
    pairs = np.asarray(h.beats_ms)
    early = np.flatnonzero(np.isclose(pairs[:-2], 0.6 * 926)) + 1
    assert len(early) > 500
    np.testing.assert_allclose(pairs[early - 1] + pairs[early], 2 * 926)
    # What an early beat ejects and the one after its pause, as measured: their filling is in it.
    stroke = hr._beats(h)["stroke"]
    np.testing.assert_allclose(stroke[early], 23.5 / 52.9)
    after = stroke[early + 1]
    assert after.min() >= 0.84 - 1e-9 and after.max() <= 1.32 + 1e-9
    assert after.mean() == pytest.approx(1.08, abs=0.02) and after.std() > 0.1


def test_an_early_beat_can_come_no_earlier_than_the_ventricle_can_eject():
    for coupling in (0.58, 0.95):
        for seed in range(40):
            draw_beats(pm.Heartbeat(450.0 + 25 * seed), "ectopic", seed, 300.0, coupling=coupling)
    with pytest.raises(ValueError, match="coupling in"):
        draw_beats(pm.Heartbeat(900.0), "ectopic", 1, 30.0, coupling=0.4)


def test_a_longer_scan_keeps_its_beats_and_seeds_are_apart():
    base = pm.Heartbeat(900.0)
    for name in RHYTHMS:
        short, long = (draw_beats(base, name, 7, s) for s in (5.0, 60.0))
        n = len(short.beats_ms) - 2
        assert short.beats_ms[:n] == long.beats_ms[:n]
    a, b = (draw_beats(base, "variable", s, 60.0).beats_ms for s in (7, 8))
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.5 and not set(a) & set(b)


def test_a_gate_waits_for_the_wave_it_sees():
    h = pm.Heartbeat(900.0, 0.0, 400.0, 10, beats_ms=(900.0, 900.0, 500.0, 900.0, 900.0, 900.0))
    times = hr.real_times(np.arange(40) * 0.02, h, 0.02).reshape(4, 10)
    # 0.6 s after a wave the scanner is free: the beat of 0.5 s passes unused.
    np.testing.assert_allclose(times[:, 0] - 0.4, [0.0, 0.9, 1.8, 3.2], atol=1e-12)
    np.testing.assert_allclose(np.diff(times, axis=1), 0.02, atol=1e-12)
    one = replace(h, beats_ms=())
    seen = replace(one, triggers_s=(0.0, 0.9, 0.9 + 0.315, 2.7, 3.6))
    state = pm.heart_state(np.arange(40) * 0.02, seen, 0.02)
    np.testing.assert_array_equal(state.beat[::10], [0, 1, 3, 4])
    late = replace(one, triggers_s=(0.315, 1.8, 2.7, 3.6))
    wrong = pm.heart_state(np.arange(40) * 0.02, late, 0.02).cycle[::10] % 1
    np.testing.assert_allclose(wrong, [(0.315 + 0.4) / 0.9] + [0.4 / 0.9] * 3, atol=1e-9)


def test_missed_and_false_waves_are_as_frequent_as_asked():
    h = draw_beats(pm.Heartbeat(900.0, 0.4), "variable", 3, 4000.0)
    true = hr.true_waves(h, 4000.0)
    seen = np.asarray(draw_triggers(h, 3, 4000.0, missed=0.1, false=0.05).triggers_s)
    kept = np.isin(seen, true)
    assert 1 - kept.sum() / len(true) == pytest.approx(0.1, abs=0.02)
    assert (~kept).sum() / len(true) == pytest.approx(0.05, abs=0.015)
    np.testing.assert_allclose(pm.heart_state(seen[~kept], h, 0.01).cycle % 1, 0.35, atol=1e-6)
    same = draw_triggers(h, 3, 4000.0)
    assert np.array_equal(same.triggers_s, true)


def test_no_drawn_rhythm_reaches_the_strongest_contraction_and_beyond_it_is_refused():
    """The most each law can ask for by default, then what is drawn."""
    most = {}
    for name in RHYTHMS:
        for seed in range(20):
            h = draw_beats(pm.Heartbeat(550.0 + 40 * seed), name, seed, 600.0)
            if not h.regular:
                most[name] = max(most.get(name, 0), hr._beats(h)["peak"].max())
    assert most["variable"] < 1.15 and most["atrial_fibrillation"] < 1.3
    assert 1.4 < most["ectopic"] < 1.48 < hr.STRONGEST
    assert pytest.approx(1.335, abs=1e-3) == (1 - (1 - 0.36 * hr.STRONGEST) ** 2) / (1 - 0.64**2)
    with pytest.raises(ValueError, match=r"beat 1 after intervals of 900 and 300 ms"):
        pm.Heartbeat(900.0, beats_ms=(300.0, 3000.0, 900.0))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: pm.Heartbeat(900.0, beats_ms=(900.0, 100.0)), "beats_ms"),
        (lambda: pm.Heartbeat(900.0, beats_ms=(900.0,), before=1), "before"),
        (lambda: pm.Heartbeat(900.0, beats_ms=(900.0,), strengths=(1.0, 1.0)), "strengths"),
        (lambda: pm.Heartbeat(900.0, triggers_s=(1.0, 0.5)), "triggers_s"),
        (lambda: pm.Heartbeat(900.0, triggers_s=(-1.7, 0.5)), "at 0 or later"),
        (lambda: pm.heart_state([5.0], pm.Heartbeat(900.0, beats_ms=(900.0,)), 0.01), "covers"),
        (lambda: draw_beats(pm.Heartbeat(900.0), "flutter", 0, 5.0), "flutter"),
        (lambda: draw_beats(pm.Heartbeat(900.0), "variable", 0, 5.0, rate=0.1), "rate"),
        (lambda: draw_beats(pm.Heartbeat(900.0), "variable", 0, 5.0, rmssd_ms=200.0), "rmssd_ms"),
        (lambda: draw_triggers(pm.Heartbeat(900.0), 0, 5.0, missed=1.0), "missed"),
        (
            lambda: hr.real_times(
                np.arange(3.0), pm.Heartbeat(900.0, gate_ms=1.0, triggers_s=(0.0,)), 0.1
            ),
            "usable R waves",
        ),
    ],
)
def test_impossible_rhythms_are_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("listed", [{}, {"triggers_s": tuple(np.arange(20) * 0.9)}])
def test_the_echoes_of_a_train_are_one_shot_of_the_gate(listed):
    """Every readout gives the time of its excitation, so a train of 4 gives each time 4 times."""
    beat = pm.Heartbeat(900.0, gate_ms=30.0, shots_per_beat=2, **listed)
    shots = np.arange(6) * 0.05
    alone, train = (pm.heart_state(t, beat, 0.05) for t in (shots, np.repeat(shots, 4)))
    np.testing.assert_array_equal(train.cycle, np.repeat(alone.cycle, 4))
    np.testing.assert_array_equal(train.beat, np.repeat(alone.beat, 4))
    real = pm.real_times(np.repeat(shots, 4), beat, 0.05)
    np.testing.assert_array_equal(real, np.repeat(pm.real_times(shots, beat, 0.05), 4))
