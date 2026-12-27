"""A cine against the scans of its states and the clock of its readouts."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _error_problems import relative
from spectramr_io import patient_motion as pm
from spectramr_io.cine import (
    acquire_cine,
    measured_phase,
    retrospective_plan,
)
from spectramr_io.cine_errors import history_error, order_error
from spectramr_io.cine_order import rows_of
from spectramr_io.heart_rhythm import true_waves
from spectramr_io.patient_twin import PatientSpec, render_phases
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_running import play_running
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, FOV, TR = 32, 384.0, 0.006
SCANNER = ScannerCondition(1.5, 2, coil_seed=3, snr0=50.0)
BEATS = (900.0, 700.0, 1100.0, 800.0, 950.0, 600.0, 1000.0, 900.0, 850.0, 900.0)
HEART = pm.Heartbeat(900.0, 0.1, beats_ms=BEATS, before=1)
BREATH = pm.Breathing(4.0, 0.2)


@pytest.fixture(scope="module")
def seq():
    return read_pulseq(
        write_sequence(
            "balanced_ssfp", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=1e3 * TR,
            flip_deg=50.0, dummies=10,
        ).encode()
    )  # fmt: skip


def painter(device="cpu", asked=None):
    spec = PatientSpec("heart", "healthy", 3)

    def render(phases):
        if asked is not None:
            asked.append(len(phases))
        return render_phases(spec, phases, matrix=N, fov_mm=FOV, field_t=1.5, device=device)

    return render


def cine(seq, physiology, device="cpu", scanner=SCANNER, **kw):
    kw = {"frames": 6, "noise_seed": None, **kw}
    return acquire_cine(seq, painter(device), scanner, physiology, matrix=(N, N), **kw)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("mode", ["real_time", "prospective", "retrospective"])
def test_each_line_is_that_of_the_patient_in_the_state_of_its_time(seq, device, mode):
    heart = HEART if mode != "prospective" else replace(HEART, gate_ms=20.0)
    physiology = pm.Physiology(BREATH, heart, levels=5)
    got = cine(seq, physiology, device, mode=mode, frames=4, views=8)
    assert got.sampling.all() and got.kspace.shape == (4, 2, N, N)
    readout = np.argsort([round(float(e.k[N // 2][1]) * FOV * 1e-3) for e in seq.timeline()])
    rng = np.random.default_rng(1)
    for f, row in zip(rng.integers(0, 4, 5), rng.integers(0, N, 5), strict=True):
        state = physiology.rounded(np.array([[got.breath[f, row], got.contraction[f, row]]]))[0]
        maps = painter(device)([(float(state[0]), float(state[1]))])[0]
        whole = play_running(seq, [maps], SCANNER, matrix=(N, N)).signal[0]
        want = whole[:, int(readout[row])]
        assert relative(got.kspace[f, :, row].cpu(), want.cpu()) < 1e-5
    clock = pm.heart_state(got.time_s.ravel(), replace(heart, gate_ms=None), TR)
    assert np.array_equal(clock.beat.reshape(4, N), got.beat)
    assert np.allclose(clock.contraction.reshape(4, N), got.contraction)


def test_a_real_time_cine_runs_on_through_beats_and_breaths(seq):
    physiology = pm.Physiology(BREATH, HEART, levels=6)
    got = cine(seq, physiology, frames=60, acceleration=4)
    lines = N // 4
    assert (got.sampling.sum(1) == lines).all()
    assert got.sampling[:4].sum(0).tolist() == [1] * N, "four frames share out the lines"
    times = np.sort(got.time_s[got.sampling])
    assert times == pytest.approx(np.arange(60 * lines) * TR)
    assert got.frame_time_s == pytest.approx((np.arange(60) + 0.5) * lines * TR - TR / 2)
    assert got.record["beats"] >= 3 and got.record["scan_s"] == pytest.approx(60 * lines * TR)
    assert np.ptp(got.breath[got.sampling]) > 0.9
    assert (got.beat[~got.sampling] == -1).all() and np.isnan(got.time_s[~got.sampling]).all()
    assert not got.kspace[~torch.from_numpy(got.sampling)[:, None].expand(-1, 2, -1)].any()
    # Far fewer states than readouts, and the truth of a frame is the state at its middle.
    assert len(got.states) <= 36 < 60 * lines
    now = pm.heart_state(got.frame_time_s, HEART, TR).contraction
    assert np.abs(got.states[got.truth][:, 1] - now).max() <= 0.1 + 1e-9
    assert got.true_kspace().shape == (60, 2, N, N)


def test_a_patient_who_holds_still_gives_the_scan_of_one_state(seq):
    got = cine(seq, pm.Physiology(None, None), frames=3)
    assert len(got.states) == 1
    assert torch.equal(got.kspace, got.true_kspace())


def test_a_missed_wave_mixes_beats_and_a_false_one_starts_a_segment_in_mid_beat(seq):
    regular = pm.Heartbeat(900.0, 0.0)
    waves = true_waves(regular, 20.0)
    ideal = cine(seq, pm.Physiology(None, regular), mode="retrospective", frames=8)
    share = (np.arange(8) + 0.5) / 8
    off = np.abs(ideal.cycle - share[:, None])
    # A segment comes round every 8 lines: no readout is further off than half of that.
    assert np.minimum(off, 1 - off).max() <= 0.5 * 8 * TR / 0.9 + 1e-9

    missed = replace(regular, triggers_s=tuple(np.delete(waves, 2)))
    got = cine(seq, pm.Physiology(None, missed), mode="retrospective", frames=8)
    long = np.isin(got.time_s // 0.9, [1, 2])
    assert long.any() and len(np.unique(got.beat[long])) == 2, "one interval holds two beats"
    told, phase = measured_phase(got.time_s.ravel(), missed.triggers_s)
    true = pm.heart_state(got.time_s.ravel(), regular, TR).cycle % 1
    two = told == 1
    assert phase[two] == pytest.approx((true[two] + (got.time_s.ravel()[two] // 0.9 - 1)) / 2)
    assert phase[~two] == pytest.approx(true[~two])

    false = replace(regular, gate_ms=0.0, triggers_s=tuple(np.sort([*waves, 1.4])))
    gated = cine(seq, pm.Physiology(None, false), mode="prospective", frames=5, views=8)
    good = cine(
        seq, pm.Physiology(None, replace(regular, gate_ms=0.0)), mode="prospective", frames=5
    )
    assert good.cycle == pytest.approx(
        np.tile(good.cycle[:, :1] * 0 + good.cycle[:, :1], N), abs=0.06
    )
    wrong = np.abs(gated.cycle - good.cycle).max(0) > 0.3
    assert wrong.sum() == N // 4, "one segment of four is read half a beat late"


def test_noise_is_that_of_the_seed_and_of_the_stated_strength(seq):
    physiology = pm.Physiology(None, HEART, levels=3)
    clean, one, same, other = (
        cine(seq, physiology, frames=20, acceleration=2, noise_seed=s) for s in (None, 5, 5, 6)
    )
    assert torch.equal(one.kspace, same.kspace) and not torch.equal(one.kspace, other.kspace)
    noise = (one.kspace - clean.kspace)[:, :, :].permute(0, 2, 1, 3)[torch.from_numpy(one.sampling)]
    # Per real and imaginary part, as ``Played.noise_std``.
    assert float(torch.view_as_real(noise).std()) == pytest.approx(one.noise_std, rel=0.02)


def test_the_states_are_rendered_in_batches_and_each_once(seq):
    asked = []
    physiology = pm.Physiology(BREATH, HEART, levels=6)
    got = acquire_cine(
        seq, painter(asked=asked), SCANNER, physiology, matrix=(N, N), frames=30,
        noise_seed=None, batch=8,
    )  # fmt: skip
    assert max(asked) <= 8 and sum(asked) == len(got.states) + 1
    assert len(np.unique(got.states, axis=0)) == len(got.states)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mode": "gated"}, "gated"),
        ({"frames": 0}, "frames"),
        ({"mode": "retrospective", "acceleration": 2}, "reads every line"),
        ({"mode": "prospective"}, "gate_ms"),
        ({"mode": "retrospective", "physiology": pm.Physiology(None, replace(HEART, gate_ms=0.0))},
         "retrospective cine has no gate"),
        ({"mode": "prospective",
          "physiology": pm.Physiology(None, replace(HEART, gate_ms=0.0, shots_per_beat=3))},
         "shots_per_beat"),
        ({"mode": "retrospective", "start_up": True}, "start_up is for real_time"),
        ({"mode": "prospective", "physiology": pm.Physiology(BREATH, None)}, "needs a heartbeat"),
        ({"physiology": pm.Physiology(None, replace(HEART, gate_ms=0.0))}, "no gate"),
        (
            {"mode": "prospective", "frames": 40,
             "physiology": pm.Physiology(None, replace(HEART, gate_ms=0.0))}, "of a beat",
        ),
        (
            {"mode": "retrospective",
             "physiology": pm.Physiology(None, pm.Heartbeat(900.0, triggers_s=(0.1, 1.0)))},
            "give more",
        ),
    ],
)  # fmt: skip
def test_impossible_cines_are_refused(seq, change, message):
    change = {"physiology": pm.Physiology(BREATH, HEART), **change}
    with pytest.raises(ValueError, match=message):
        cine(seq, change.pop("physiology"), **change)


def test_flowing_blood_is_refused_and_told_where_to_go(seq):
    def flowing(phases):
        return [replace(m, flow=object()) for m in painter()(phases)]

    with pytest.raises(ValueError, match="play_moving .*acquire_phase_contrast"):
        acquire_cine(
            seq, flowing, SCANNER, pm.Physiology(None, HEART), frames=2, matrix=(N, N),
            noise_seed=None,
        )  # fmt: skip


def test_motion_of_the_scanner_table_is_refused(seq):
    shift = np.zeros((N + 10, 3))
    moved = replace(SCANNER, errors=ScannerErrors(motion=Motion(shift + 1.0, shift)))
    with pytest.raises(ValueError, match="motion is that of one frame"):
        cine(seq, pm.Physiology(None, HEART), scanner=moved)


def test_a_train_of_echoes_is_refused():
    train = read_pulseq(
        write_sequence(
            "fast_spin_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=500.0,
            te_ms=20.0, echo_train=4, echo_spacing_ms=10.0,
        ).encode()
    )  # fmt: skip
    with pytest.raises(ValueError, match="excitation for each line"):
        cine(train, pm.Physiology(None, HEART))


def test_a_scan_that_starts_up_comes_to_the_steady_one(seq):
    still = pm.Physiology(None, None)
    steady, start = (cine(seq, still, frames=60, start_up=v) for v in (False, True))
    off = [relative(start.kspace[f], steady.kspace[f]) for f in (0, 10, 59)]
    assert off[0] > 0.3 > off[1] > 0.01 > off[2]
    assert 1000 < start.record["settling_lines"] <= 60 * N and not steady.record["settling_lines"]
    # The patient of the first lines is that of their time, and so is the state of the spins.
    moving = pm.Physiology(BREATH, HEART, levels=3)
    got, calm = (cine(seq, moving, frames=2, start_up=v) for v in (True, False))
    assert relative(got.kspace, calm.kspace) > 0.3 and torch.equal(got.still, calm.still)


def test_the_defaults_of_a_sequence_run():
    """Its own dummies are 3 s of pulses, more than the engine of states follows."""
    own = read_pulseq(
        write_sequence(
            "balanced_ssfp", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=3.4,
            dwell_us=4.0, pulse_ms=0.6, flip_deg=50.0,
        ).encode()
    )  # fmt: skip
    assert cine(own, pm.Physiology(None, HEART, levels=3), frames=2).sampling.all()


def one_by_one(lines, frames, tr_s, views, heart):
    """The plan by its definition: for every line of every frame the nearest readout of its beat."""
    count = -(-lines // views)
    waves = np.asarray(true_waves(heart, 1e3) if heart.triggers_s is None else heart.triggers_s)
    waves = waves[waves >= 0][: count + 1]
    times = np.arange(int(np.ceil(waves[count] / tr_s)) + 1) * tr_s
    out = []
    for s in range(count):
        rows = np.arange(s, lines, count)
        mine = np.flatnonzero((times >= waves[s]) & (times < waves[s + 1]))
        share = (times - waves[s]) / (waves[s + 1] - waves[s])
        for v, row in enumerate(rows):
            read = mine[v :: len(rows)]
            for f in range(frames):
                off = np.abs(share[read] - (f + 0.5) / frames)
                out.append((f, row, read[np.minimum(off, 1 - off).argmin()]))
    return tuple(np.asarray(v) for v in zip(*out, strict=True))


@pytest.mark.parametrize("views", [6, 8, 16])
@pytest.mark.parametrize("frames", [20, 30, 50])
def test_the_plan_takes_the_nearest_readout_of_each_line(views, frames):
    ragged = pm.Heartbeat(850.0, 0.3, beats_ms=(850.0, 620.0, 1100.0) * 9, before=1)
    for heart in (pm.Heartbeat(850.0), ragged):
        frame, line, time, readout = retrospective_plan(64, frames, 0.0034, views, heart)
        want = one_by_one(64, frames, 0.0034, views, heart)
        for got, own in zip((frame, line, readout), want, strict=True):
            assert np.array_equal(got, own)
        assert np.array_equal(time, readout * 0.0034)
        assert len(np.unique(frame * 64 + line)) == 64 * frames


def test_a_readout_in_two_frames_has_one_noise(seq):
    physiology = pm.Physiology(None, pm.Heartbeat(850.0), levels=3)
    noisy, clean = (
        cine(seq, physiology, mode="retrospective", views=16, frames=30, noise_seed=v)
        for v in (1, None)
    )
    noise = (noisy.kspace - clean.kspace).permute(0, 2, 1, 3)
    twice = noisy.time_s[1:] == noisy.time_s[:-1]
    assert twice.mean() > 0.3
    same = (noise[1:] - noise[:-1]).abs().amax((2, 3)).numpy()
    assert same[twice].max() < 1e-6 < 1e-4 < same[~twice].min()


def test_the_record_says_how_far_the_heart_goes_through_the_slice(seq):
    held, breathing = (cine(seq, pm.Physiology(b, HEART), frames=40) for b in (None, BREATH))
    assert held.record["through_slice_mm"] == 0 and held.record["history_error"] == 0.015
    full = painter()([(1.0, 0.0)])[0].record["lv_centre_mm"][2]
    assert breathing.record["through_slice_mm"] == pytest.approx(-full)
    assert breathing.record["history_error"] == history_error(-full, True)
    assert history_error(4.0, False) == 0.049 and history_error(10.0, True) > 0.15


def test_the_errors_of_the_scanner_are_in_a_cine(seq):
    bend = GradientNonlinearity(x={"x3-3xy2": 2.0}, y={"x3-3xy2": 1.5}, radius_mm=100.0)
    bent = replace(SCANNER, concomitant=True, errors=ScannerErrors(gradient_nonlinearity=bend))
    given = {"frames": 2, "matrix": (N, N), "noise_seed": None}
    physiology = pm.Physiology(BREATH, HEART, levels=3)
    plain, got = (acquire_cine(seq, painter(), s, physiology, **given) for s in (SCANNER, bent))
    maps = got.maps[got.truth[1]]
    own = play_running(seq, [maps], bent, matrix=(N, N)).signal[0]
    assert relative(got.true_kspace()[1], own[:, rows_of(seq, N, FOV)[0].tolist()]) < 1e-5
    assert relative(got.kspace, plain.kspace) > 0.02


@pytest.mark.parametrize(
    ("scan", "balanced", "axis", "want"),
    [
        ((48, 3.4e-3, 1, None), True, "z", 0.0014),
        ((48, 3.4e-3, 4, None), True, "x", 0.002),
        ((96, 5e-3, 1, 8), True, "x", 0.0061),
        ((96, 8e-3, 4, None), False, "z", 0.0181),
        # Beyond what was measured: more lines, a shorter TR, a wider comb, shorter segments.
        ((128, 5e-3, 1, None), True, "x", None),
        ((96, 3.4e-3, 1, None), True, "x", None),
        ((48, 3.4e-3, 8, None), True, "z", None),
        ((48, 3.4e-3, 1, 4), True, "z", None),
    ],
)
def test_the_error_of_the_line_order_is_stated_where_it_was_measured(scan, balanced, axis, want):
    found, case = order_error(replace(SCANNER, concomitant=True, b0_axis=axis), balanced, *scan)
    assert found == want and ("not measured" in case) == (want is None)
    assert order_error(SCANNER, balanced, *scan)[0] == 0.0
    if balanced and axis == "z":
        bent = replace(SCANNER, concomitant=True)
        assert order_error(bent, balanced, *scan, 30.0)[0] is None


def test_the_record_holds_the_error_of_the_line_order(seq):
    physiology, given = pm.Physiology(None, HEART, levels=2), {"matrix": (N, N), "noise_seed": None}
    bent = replace(SCANNER, concomitant=True)
    got = acquire_cine(seq, painter(), bent, physiology, frames=2, **given).record
    assert got["offset_mm"] == 0.0
    assert got["order_error"] == 0.0014 and got["order_case"] == "measured at 48 lines, TR 3.4 ms"
