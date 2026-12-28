"""EEG in the scanner: artefacts of the size of their laws, taken off again, and a rhythm whose fall is the BOLD signal of the same task."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import eeg_fmri as ef
from spectramr_io.functional_paradigm import DT, HRF, Rest, blocks
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.heart_rhythm import Heartbeat
from test_functional_twin import DEVICES, SCANNER, N, head, patch

VOLUMES, SLICES = 40, 4
PROTOCOL = FunctionalProtocol(VOLUMES, matrix=(N, N), dwell_us=8.0, tr_s=2.0, te_ms=30.0)
SPEC = FunctionalSpec(blocks(on_s=16, off_s=16, count=3), 1)
SETUP = ef.EegSetup(channels=3)


def record(device="cpu", setup=SETUP, seed=2):
    return ef.record_eeg(PROTOCOL, SPEC, slices=SLICES, slice_mm=5.0, heartbeat=Heartbeat(870.0), seed=seed, setup=setup, device=device)  # fmt: skip


def rms(x):
    return float(x.double().square().mean().sqrt())


def cleaned(eeg):
    out = ef.remove_gradient(eeg.signal_uv, eeg.slice_onsets_s, eeg.rate_hz)
    return ef.remove_pulse(out, eeg.r_waves_s, eeg.rate_hz)


@pytest.mark.parametrize("device", DEVICES)
def test_the_rhythm_comes_back_and_predicts_the_bold_signal(device):
    eeg = record(device)
    at = np.arange(1.0, VOLUMES * 2.0 - 1.0, DT)
    clean = cleaned(eeg)
    got = ef.alpha_course(clean, eeg.rate_hz, at) / eeg.weights[:, None]
    want = ef.alpha_course(eeg.brain_uv, eeg.rate_hz, at) / eeg.weights[:, None]
    assert float(((got - want).abs() / want).median()) < 0.13
    raw = ef.alpha_course(eeg.signal_uv, eeg.rate_hz, at) / eeg.weights[:, None]
    assert float(((raw - want).abs() / want).median()) > 0.18
    maps = head(device)
    series = functional_series(maps, SCANNER, PROTOCOL, replace(SPEC, masks=patch(maps)), noise_seed=None)  # fmt: skip
    times = series.slice_times_s[:, 0]
    times = times.cpu().numpy() if hasattr(times, "cpu") else np.asarray(times)
    course = series.courses[:, 0, 0]
    course = course.cpu().numpy() if hasattr(course, "cpu") else np.asarray(course)
    full = np.concatenate([np.full(int(1 / DT), float(got[:, 0].mean())), got.mean(0).cpu().numpy()])  # fmt: skip
    bold = ef.expected_bold(full, HRF(), times)
    assert np.corrcoef(bold[:-1], course[:-1])[0, 1] > 0.9


def test_the_parts_are_the_signal():
    eeg = record(setup=replace(SETUP, noise_uv=0.0))
    torch.testing.assert_close(eeg.signal_uv, eeg.brain_uv + eeg.gradient_uv + eeg.pulse_uv)
    assert torch.equal(record().signal_uv, record().signal_uv)
    assert not torch.equal(record(seed=3).brain_uv, eeg.brain_uv)


def test_the_gradient_artefact_is_the_slope_through_the_loop():
    eeg = record(setup=replace(SETUP, rate_hz=100000.0, channels=1))
    seq = PROTOCOL.sequence(5.0)
    start = seq.timeline()[0].t_excitation_s
    slope = np.diff(seq.gradients(1e-5, start_s=start, duration_s=0.04), axis=0) / 1e-5
    want = np.dot(slope, np.asarray(eeg.record["loops_m3"][0])) * 1e6
    got = eeg.gradient_uv[0, : len(want)].double().numpy()
    assert np.abs(got - want).max() < 0.02 * np.abs(want).max()
    size = np.linalg.norm(eeg.record["loops_m3"][0]) * np.linalg.norm(slope, axis=1).max() * 1e6
    assert np.abs(want).max() <= size * (1 + 1e-9)


def test_in_step_nothing_of_the_gradients_is_left():
    only = replace(SETUP, alpha_uv=0.0, pulse_uv=0.0, noise_uv=0.0)
    eeg = record(setup=only)
    left = ef.remove_gradient(eeg.signal_uv, eeg.slice_onsets_s, eeg.rate_hz)
    assert rms(eeg.gradient_uv) > 100 and rms(left) < 1e-3 * rms(eeg.gradient_uv)
    late = record(setup=replace(only, clock_ppm=20.0))
    assert rms(ef.remove_gradient(late.signal_uv, late.slice_onsets_s, late.rate_hz)) > 10 * rms(left)  # fmt: skip


def test_the_pulse_artefact_follows_the_heart():
    eeg = record(setup=replace(SETUP, alpha_uv=0.0, loop_cm2=0.0, noise_uv=0.0))
    assert 50 < float(eeg.pulse_uv.abs().amax()) < 200
    first = int((eeg.r_waves_s[1] + ef.PULSE_DELAY_S) * eeg.rate_hz)
    assert float(eeg.pulse_uv[0, first - 100 : first - 1].abs().amax()) < 0.1 * float(eeg.pulse_uv.abs().amax())  # fmt: skip
    left = ef.remove_pulse(eeg.signal_uv, eeg.r_waves_s, eeg.rate_hz)
    assert rms(left) < 0.2 * rms(eeg.pulse_uv)


def test_refusals():
    kw: dict[str, Any] = {
        "slices": SLICES,
        "slice_mm": 5.0,
        "heartbeat": Heartbeat(870.0),
        "seed": 1,
    }
    gated: Any = lambda **how: {**kw, "heartbeat": Heartbeat(870.0, **how)}  # noqa: E731
    lines = FunctionalProtocol(
        2, matrix=(N, N), family="gradient_echo", te_ms=30.0, line_tr_ms=60.0
    )
    for make, match in (
        (lambda: ef.EegSetup(channels=0), "needs a channel"),
        (lambda: ef.EegSetup(suppression=2.0), "suppression"),
        (lambda: ef.record_eeg(PROTOCOL, FunctionalSpec(Rest(), 1), **kw), "needs a task"),
        (lambda: ef.record_eeg(PROTOCOL, SPEC, condition=3, **kw), "no condition 3"),
        (lambda: ef.record_eeg(lines, SPEC, **kw), "use echo_planar"),
        (lambda: ef.record_eeg(PROTOCOL, SPEC, **gated(gate_ms=100.0)), "without gate_ms"),
        (lambda: ef.record_eeg(PROTOCOL, SPEC, **gated(triggers_s=(0.1,))), "without gate_ms"),
        (lambda: ef.remove_gradient(torch.zeros(1, 100), [0.0], 100.0), "three slices"),
        (lambda: ef.alpha_course(torch.zeros(1, 100), 100.0, [9.0]), "outside the recording"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
