"""The report of what a file asks of scanner and patient, and the refusal beyond limits. Research estimates."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from _family_helpers import GEOMETRY, N, times_of, written
from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_library import families, write_sequence
from spectramr_io.sequence_limits import SequenceLimits, refuse_beyond, sequence_report
from spectramr_io.sequence_safety import (
    SafeAxis,
    iec_pns,
    safe_pns,
    sequence_rf_exposure,
)
from test_sequence_library import OPTIONS

GRE = {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 25.0, "dummies": 0}
#: Invented numbers of no scanner.
AXIS = SafeAxis((0.2, 0.1, 3.0), (0.4, 0.1, 0.5), 30.0, 0.35)
SAFE = dict.fromkeys("xyz", AXIS)
MORE = {
    "dixon": {"tr_ms": 20.0, "te_ms": (4.0, 7.0), "flip_deg": 10.0, "dummies": 0},
    "fingerprinting": {
        "flip_deg": (10.0, 20.0), "tr_ms": 12.0, "te_ms": 3.0, "interleaves": 4, "dwell_us": 4.0,
    },
    "molli": {"rr_ms": 900.0, "trigger_delay_ms": 600.0, "tr_ms": 5.0, "dwell_us": 8.0, "pulse_ms": 1.0},
    "mp2rage": {
        "tr_ms": 1500.0, "ti_ms": (400.0, 1000.0), "flip_deg": (5.0, 7.0), "te_ms": 4.0,
        "echo_spacing_ms": 9.0, "dummies": 0,
    },
    "radial": {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 10.0, "dummies": 0},
    "spiral": {
        "tr_ms": 20.0, "te_ms": 3.0, "flip_deg": 10.0, "interleaves": 4, "dwell_us": 4.0, "dummies": 0,
    },
    "ultrashort_echo": {"tr_ms": 10.0, "te_us": 50.0, "flip_deg": 10.0, "dummies": 0},
    "zero_echo": {"tr_ms": 2.0, "flip_deg": 2.0, "volume": False, "dwell_us": 20.0},
}  # fmt: skip


@pytest.mark.parametrize("family", sorted(families()))
def test_every_family_is_reported(family):
    text = written(family, **{**OPTIONS, **MORE}[family])
    report = sequence_report(text)
    seq = read_pulseq(text.encode())
    # The energy against the older owner of the whole sequence.
    assert report["b1rms_ut"] == pytest.approx(sequence_rf_exposure(seq)["b1rms_ut"], rel=1e-9)
    assert report["b1rms_window_ut"] >= report["b1rms_ut"] * (1 - 1e-9)
    assert 0 < report["grad_mt_m"] <= 40.0 * math.sqrt(3) * (1 + 1e-6)
    assert 0 < report["slew_t_m_s"] <= 150.0 * math.sqrt(3) * (1 + 1e-3)
    assert report["pns_percent"] > 0 and "not a safety check" in report["status"]
    json.dumps(report)


@pytest.mark.parametrize("hardware", [None, SAFE])
def test_following_a_long_file_in_parts_changes_nothing(hardware):
    text = written("gradient_echo", **{**GRE, "tr_ms": 300.0})  # 4.8 s, three parts
    g = torch.from_numpy(read_pulseq(text.encode()).gradients(1e-5))
    g = torch.cat([torch.zeros_like(g[:1]), g])
    if hardware is None:
        want = iec_pns(g, 1e-5, reach_m=0.3)["total"].max()
    else:
        want = safe_pns(g, 1e-5, hardware)["total"].max()
    got = sequence_report(text, SequenceLimits(hardware=hardware))
    assert got["pns_percent"] == pytest.approx(float(want), rel=1e-3)
    assert got["pns_model"] == ("iec" if hardware is None else "safe")


def test_the_worst_window_is_that_of_a_search_over_every_start():
    text = written("mprage", **{**OPTIONS["mprage"], "dummies": 1})
    got = sequence_report(text, SequenceLimits(window_s=0.5))["b1rms_window_ut"]
    seq = read_pulseq(text.encode())
    ut = 1e6 / GAMMA_HZ_PER_T
    energy = np.array([
        float(((p["re"] ** 2 + p["im"] ** 2) * p["dt_s"]).sum()) * ut**2
        for p in _native.sequence_pulses(seq.native)
    ])  # fmt: skip
    times = np.array([t for t, _ in times_of(text)])
    worst = max(energy[(times >= t) & (times < t + 0.5)].sum() for t in times)
    assert got == pytest.approx(math.sqrt(worst / 0.5), rel=1e-6)


def test_a_file_beyond_its_limits_is_refused_by_name_and_one_within_is_unchanged():
    text = written("gradient_echo", **GRE)
    report = sequence_report(text)
    wide = SequenceLimits(pns_percent=1e4, b1rms_ut=100.0, b1_ut=100.0)
    assert write_sequence("gradient_echo", limits=wide, **GEOMETRY, **GRE) == text
    assert write_sequence("gradient_echo", limits=None, **GEOMETRY, **GRE) == text
    for name, key in (
        ("pns_percent", "pns_percent"),
        ("b1rms_ut", "b1rms_window_ut"),
        ("b1_ut", "b1_ut"),
    ):
        with pytest.raises(ValueError, match=f"beyond its limits: {name}"):
            limits = SequenceLimits(**{name: 0.9 * report[key]})
            write_sequence("gradient_echo", limits=limits, **GEOMETRY, **GRE)
        assert refuse_beyond(text, SequenceLimits(**{name: 1.1 * report[key]})) == report


def as_1_4(text):
    """``text`` as a file of version 1.4, whose pulses state neither their centre nor their use."""
    kept = {"[RF]": (0, 1, 2, 3, 4, 6, 9, 10), "[ADC]": (0, 1, 2, 3, 6, 7)}
    out, columns = [], None
    for line in text.split("\n[SIGNATURE]")[0].replace("minor 5", "minor 4").splitlines():
        if line.startswith("["):
            columns = kept.get(line)
        words = line.split()
        out.append(" ".join(words[i] for i in columns) if columns and len(words) > 1 else line)
    return "\n".join(out) + "\n"


def assert_alike(got: dict, want: dict) -> None:
    """The words of two reports are the same and their numbers to rounding."""
    words = {k for k, v in want.items() if isinstance(v, str)}
    assert got.keys() == want.keys() and all(got[k] == want[k] for k in words)
    for k in want.keys() - words:
        assert got[k] == pytest.approx(want[k], rel=1e-9), k


def test_a_file_that_states_no_use_is_reported_alike_and_its_pulses_are_undefined():
    text = written("gradient_echo", **GRE)
    old = as_1_4(text)
    assert_alike(sequence_report(old), sequence_report(text))
    assert [u for _, u in times_of(old)] == ["u"] * N and {u for _, u in times_of(text)} == {"e"}
    got, want = ([t for t, _ in times_of(f)] for f in (old, text))
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_every_pulse_names_its_event_its_block_and_its_samples():
    text = written("late_gadolinium", **OPTIONS["late_gadolinium"])
    seq = read_pulseq(text.encode()).native
    events, every = _native.sequence_pulse_events(seq), _native.sequence_pulses(seq)
    distinct = _native.sequence_pulses(seq, distinct=True)
    assert 1 < len(distinct) < len(every) == len(events["use"]) and set(events["use"]) == {"i", "e"}
    for p, wave in zip(every, events["wave"], strict=True):
        np.testing.assert_array_equal(p["re"], distinct[wave]["re"])
        np.testing.assert_array_equal(p["im"], distinct[wave]["im"])
    rows = [r.split() for r in text.split("[BLOCKS]\n")[1].split("\n\n")[0].splitlines()]
    assert [int(rows[b][2]) for b in events["block"]] == events["event"].tolist()


def test_a_lower_slew_rate_is_the_way_out():
    limits = SequenceLimits(pns_percent=50.0)
    with pytest.raises(ValueError, match="max_slew_t_m_s"):
        write_sequence("gradient_echo", limits=limits, **GEOMETRY, **GRE)
    write_sequence("gradient_echo", limits=limits, max_slew_t_m_s=60.0, **GEOMETRY, **GRE)


def test_the_option_is_checked():
    for name, value in {
        "pns_percent": 0.0,
        "b1_ut": math.nan,
        "window_s": -1.0,
        "reach_m": 0.0,
    }.items():
        with pytest.raises(ValueError, match=name):
            replace(SequenceLimits(), **{name: value})
    with pytest.raises(ValueError, match="mode"):
        SequenceLimits(mode="any")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_reports_as_the_cpu_does():
    text = written("gradient_echo", **GRE)
    want, got = (sequence_report(text, device=d) for d in ("cpu", "cuda"))
    assert_alike(got, want)
