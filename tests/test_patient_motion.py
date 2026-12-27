"""Breathing and the heartbeat during a scan, against the exact rigid motion of the twin."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_motion as pm
from spectramr_io import patient_twin as pt
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import write_sequence

N, FOV = 32, 400.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None, snr0=50.0)


@pytest.fixture(scope="module")
def seq():
    return read_pulseq(
        write_sequence(
            "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=5.0, tr_ms=60.0, te_ms=5.0,
            flip_deg=20.0, dummies=4,
        ).encode()
    )  # fmt: skip


def patient(phase=(0.0, 0.0), anatomy="heart", device="cpu", **kw):
    spec = pt.PatientSpec(anatomy, "healthy", 1)
    return pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0, phase=phase,
                             device=device, **kw)  # fmt: skip


def test_the_traces_are_the_stated_functions_of_time():
    p = pm.Physiology(pm.Breathing(4.0, 0.0), pm.Heartbeat(1000.0, 0.0), levels=1001)
    t = np.linspace(0, 8, 401)
    breath, beat = pm.phases(t, p, 0.01).T
    assert breath.min() == pytest.approx(0, abs=2e-3) and breath.max() == pytest.approx(1, abs=2e-3)
    assert breath[:200] == pytest.approx(breath[200:400], abs=2e-3), "one period is 4 s"
    assert pm.contraction([0.0, 0.175, 0.35]) == pytest.approx([0, 0.5, 1])
    # Early filling ends at 0.56 of the beat, the ventricle waits, and the atrium fills the rest.
    assert pm.contraction([0.56, 0.7, 0.86, 1.0]) == pytest.approx([0.259] * 3 + [0], abs=1e-3)
    assert beat == pytest.approx(pm.contraction(t), abs=6e-4)


def test_a_gate_and_a_breath_hold_each_take_their_part_away():
    t = np.arange(64) * 0.05
    free, held, gated = (
        pm.phases(t, pm.draw_physiology(3, **kw), 0.05)
        for kw in ({}, {"breath_hold": True}, {"gated": True})
    )
    assert np.ptp(free, axis=0).min() > 0.5
    assert np.ptp(held[:, 0]) == 0 and np.array_equal(held[:, 1], free[:, 1])
    assert np.ptp(gated[:, 1]) == 0 and np.array_equal(gated[:, 0], free[:, 0])
    segmented = pm.phases(t, pm.draw_physiology(3, gated=True, shots_per_beat=8), 0.05)[:, 1]
    assert np.array_equal(segmented[:8], segmented[8:16]) and np.ptp(segmented) >= 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_patient_at_rest_is_the_plain_play_with_its_noise(seq, device):
    still = pm.Physiology()
    got = pm.play_moving(
        seq, lambda s: patient(s, device=device), SCANNER, still, matrix=(N, N), noise_seed=9
    ).signal
    want = play(seq, patient(device=device), SCANNER, matrix=(N, N), noise_seed=9).signal
    assert torch.allclose(got, want, rtol=0, atol=2e-6 * float(want.abs().max()))


def test_the_ranges_of_the_drawn_body_can_be_set():
    # What the seed 3 drew before the ranges could be set.
    u = torch.rand(4, generator=torch.Generator().manual_seed(3), dtype=torch.float64).tolist()
    body = pm.draw_physiology(3, gated=True)
    rr = 750.0 + 350.0 * u[2]
    assert body.breathing == pm.Breathing(3.5 + 2.0 * u[0], u[1])
    assert body.heartbeat == pm.Heartbeat(rr, u[3], 0.7 * rr)
    for seed in range(20):
        body = pm.draw_physiology(seed, period_s=(6.0, 7.0), rr_ms=(500.0, 600.0), start=(0.2, 0.3))
        assert 6 <= body.breathing.period_s <= 7 and 500 <= body.heartbeat.rr_ms <= 600
        assert 0.2 <= body.heartbeat.start <= 0.3
    assert pm.draw_physiology(1, rr_ms=(800.0, 800.0)).heartbeat.rr_ms == 800.0
    for wrong in ({"rr_ms": (0.0, 900.0)}, {"period_s": (5.0, 4.0)}, {"start": (0.5, 1.5)}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            pm.draw_physiology(0, **wrong)


def test_a_rest_phase_that_is_given_is_not_played_again(seq, monkeypatch):
    from spectramr_io import scanner_twin

    move = pm.draw_physiology(3)
    move = pm.replace(move, breathing=None)
    kw = {"matrix": (N, N), "noise_seed": None}
    want = pm.play_moving(seq, patient, SCANNER, move, **kw).signal
    rest = play(seq, patient(), SCANNER, **kw)
    plays, real = [], scanner_twin.play
    monkeypatch.setattr(scanner_twin, "play", lambda *a, **k: plays.append(1) or real(*a, **k))
    pm.play_moving(seq, patient, SCANNER, move, **kw)
    repeated = len(plays)
    got = pm.play_moving(seq, patient, SCANNER, move, rest=rest, **kw).signal
    assert torch.equal(got, want)
    assert len(plays) - repeated == repeated - 1


@pytest.mark.parametrize("device", DEVICES)
def test_phases_of_a_rigid_shift_agree_with_the_exact_motion(seq, device):
    """Whole cells of shift, so the shifted map is exact; 2 levels, so the shift is on or off."""
    still = patient(device=device)
    cells, step = 3, FOV / still.pd.shape[0]
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")

    def shifted(state):
        k = round(cells * state[0])
        return replace(still, **{n: torch.roll(getattr(still, n), k, 0) for n in names})

    breath = pm.Physiology(pm.Breathing(0.9, 0.0), levels=2)
    got = pm.play_moving(seq, shifted, SCANNER, breath, matrix=(N, N), noise_seed=None).signal

    from spectramr_io.scanner_errors import excitations

    events = seq.timeline()
    count = excitations(seq)
    dummies = count - len(events)
    state = pm.phases([e.t_excitation_s for e in events], breath, events[0].tr_s)[:, 0]
    assert 0.2 < state.mean() < 0.8
    move = np.zeros((count, 3))
    move[dummies:, 1] = state * cells * step
    errors = ScannerErrors(motion=Motion(move, np.zeros((count, 3))))
    want = play(seq, still, replace(SCANNER, errors=errors), matrix=(N, N), noise_seed=None).signal
    frozen = play(seq, still, SCANNER, matrix=(N, N), noise_seed=None).signal

    def off(a, b):
        return float((a - b).norm() / b.norm())

    assert off(frozen, want) > 0.05, "the shift must matter"
    assert off(got, want) < 0.02 * off(frozen, want)


def test_a_beating_heart_differs_from_a_still_one_and_gating_repairs_it(seq):
    def image(signal):
        k = signal.reshape(1, N, N).numpy()
        return np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, (1, 2))), (1, 2)))

    def error(**kw):
        p = pm.draw_physiology(5, **kw)
        got = pm.play_moving(seq, patient, SCANNER, p, matrix=(N, N), noise_seed=None).signal
        want = play(seq, patient(p.reference()), SCANNER, matrix=(N, N), noise_seed=None).signal
        return np.linalg.norm(image(got) - image(want)) / np.linalg.norm(image(want))

    free = error()
    assert free > 0.02
    assert error(breath_hold=True) < free and error(gated=True) < free
    assert error(breath_hold=True, gated=True) < 1e-5


def test_a_slab_is_the_mean_of_its_layers(seq):
    spec = pt.PatientSpec("abdomen", "fatty_liver", 1)
    slab = pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0)
    got = pm.play_moving(
        seq, lambda s: slab, SCANNER, pm.Physiology(), matrix=(N, N), noise_seed=None
    ).signal
    parts = [play(seq, m, SCANNER, matrix=(N, N), noise_seed=None).signal for m in slab.layers]
    assert torch.allclose(got, sum(parts) / 2, rtol=1e-6)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: pm.Physiology(pm.Breathing(0.0)), "period_s"),
        (lambda: pm.Physiology(heartbeat=pm.Heartbeat(800.0, gate_ms=900.0)), "gate_ms"),
        (lambda: pm.Physiology(levels=1), "levels"),
        (lambda: pm.Physiology(pm.Breathing(math.nan)), "period_s"),
    ],
)
def test_impossible_physiology_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_blood_that_leaves_the_slice_gives_no_spin_echo():
    m = patient()
    blood = m.labels == m.label_names.index("blood")
    # 10 cm/s for 30 ms is 3 mm of a slice of 8 mm.
    part = pm.blood_outflow(m, 30.0, velocity_cm_s=10.0)
    assert torch.allclose(part.pd[blood], m.pd[blood] * 5 / 8)
    assert torch.equal(part.pd[~blood], m.pd[~blood]) and torch.equal(part.t2_ms, m.t2_ms)
    assert not pm.blood_outflow(m, 100.0, velocity_cm_s=10.0).pd[blood].any()
    drawn = pm.blood_outflow(m, 30.0).record["blood"]
    assert 10 <= drawn["velocity_cm_s"] <= 30 and drawn == pm.blood_outflow(m, 30.0).record["blood"]
    with pytest.raises(ValueError, match="span_ms"):
        pm.blood_outflow(m, -1.0)


def test_the_vessels_of_a_fatty_liver_lose_their_blood_too():
    spec = pt.PatientSpec("abdomen", "fatty_liver", 1)
    slab = pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0)
    dark = pm.blood_outflow(slab, 60.0, velocity_cm_s=20.0)
    blood = slab.labels == slab.label_names.index("blood")
    assert blood.any() and len(dark.layers) == 2 and dark.slice_mm == slab.slice_mm
    assert not any(m.pd[blood].any() for m in dark.layers)
