"""`read_twix_pmu` on synthetic sync lines: signals, marks and times by hand, the decoder of
twixtools on the same bytes, and every layout it must refuse.

The layout and the clock were checked on real scans (syngo XA20, Zenodo 13868462); see
`core/twix_pmu.rs`.
"""

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make develop")

from spectramr_io.testing import twix as synth
from spectramr_io.testing.twix import Line, imaging, pmu_data

T0 = 26995373
END = Line(flags=("acqend",))
LEADS = ("ECG1", "ECG2", "ECG3", "ECG4")


def _packet(duration, rng, events=()):
    """Every channel at the periods of a real scan; `events` are `(sample of an ECG lead, word)`."""
    word = np.zeros(duration // 25, np.uint16)
    for at, mark in events:
        word[at] = mark
    channels = []
    for name, period in [*((n, 25) for n in LEADS), ("PULS", 50), ("RESP", 200)]:
        n = duration // period
        if n:
            values = rng.integers(0, 4096, n)
            channels.append((name, period, values, word[:: period // 25][:n]))
    return channels


def _sync(time, duration, channels):
    return Line(flags=("sync",), stamp=time, seq=pmu_data(time, duration, channels))


@pytest.fixture
def scan(tmp_path):
    rng = np.random.default_rng(3)
    packets = [
        (T0, 1000, _packet(1000, rng, [(8, 0x4000), (21, 0x2000)])),
        (T0 + 39, 1000, _packet(1000, rng, [(7, 0x4000)])),
        (T0 + 79, 175, _packet(175, rng, [(6, 0x4000)])),  # too short for RESP
    ]
    lines = [Line(flags=("sync",), seq=pmu_data(0, 0, [], name="PMUPTRFData"))]
    for k, p in enumerate(packets):
        lines += [imaging(2, 8, seed=k, stamp=p[0] + 40), _sync(*p)]
    path = tmp_path / "pmu.dat"
    synth.write_twix(path, [[*lines, END]])
    return path, packets


def test_signals_are_the_stored_words_at_their_times(scan):
    path, packets = scan
    got = native.read_twix_pmu(str(path))
    assert set(got["signals"]) == {*LEADS, "PULS", "RESP"}
    for name, signal in got["signals"].items():
        held = [(t, c) for t, _, cs in packets for c in cs if c[0] == name]
        period = held[0][1][1]
        assert signal["period_ms"] == period / 10
        assert signal["value"].dtype == signal["mark"].dtype == np.uint16
        assert np.array_equal(signal["value"], np.concatenate([c[2] for _, c in held]))
        assert np.array_equal(signal["mark"], np.concatenate([c[3] for _, c in held]))
        want = np.concatenate([t + np.arange(len(c[2])) * (period / 25) for t, c in held])
        assert np.array_equal(signal["timestamp"], want)
    assert len(got["signals"]["RESP"]["value"]) == 10
    assert got["packet_timestamp"].tolist() == [t for t, _, _ in packets]
    assert got["packet_duration_ms"].tolist() == [100.0, 100.0, 17.5]
    assert got["other_sync_lines"] == {"PMUPTRFData": 1}


def test_triggers_are_the_ecg_marks_on_the_clock_of_the_lines(scan):
    path, _ = scan
    got = native.read_twix_pmu(str(path))
    # The 0x2000 event at sample 21 is kept in `mark` and is no trigger.
    assert got["trigger_timestamp"].tolist() == [T0 + 8, T0 + 39 + 7, T0 + 79 + 6]
    assert got["tick_ms"] == 2.5
    _, attrs = native.read_twix(str(path))
    assert np.array_equal(got["line_timestamp"], attrs["line_timestamp"])
    # A coarser channel only holds the events on its grid: sample 8 of the leads, not 7.
    assert np.count_nonzero(got["signals"]["PULS"]["mark"]) == 1


def test_signals_match_twixtools(scan):
    twixtools = pytest.importorskip("twixtools", reason="oracle: pip install twixtools")
    pmu = pytest.importorskip("twixtools.pmu")
    path, _ = scan
    mdbs = twixtools.read_twix(str(path), verbose=False, parse_pmu=False, parse_geometry=False)
    want = pmu.PMU([m for m in mdbs[-1]["mdb"] if m.is_flag_set("SYNCDATA")][1:])
    got = native.read_twix_pmu(str(path))["signals"]
    assert set(got) == set(want.signal)
    for name, signal in got.items():
        assert np.array_equal(signal["value"] / 4096.0, want.signal[name])
        assert np.array_equal(signal["mark"] != 0, want.trigger[name])


def test_key_names_the_measurement(tmp_path):
    lead = [("ECG1", 25, [5, 6], [0, 0x4000])]
    first = [imaging(1, 4, seed=1), _sync(100, 50, lead), END]
    path = tmp_path / "two.dat"
    synth.write_twix(path, [first, [imaging(1, 4, seed=2), END]])
    assert native.read_twix_pmu(str(path), key="0")["trigger_timestamp"].tolist() == [101]
    with pytest.raises(ValueError, match="no PMUData packet"):
        native.read_twix_pmu(str(path))
    with pytest.raises(IndexError, match="out of range"):
        native.read_twix_pmu(str(path), key="2")


def test_a_vb_file_is_refused(tmp_path):
    path = tmp_path / "vb.dat"
    synth.write_twix(path, [[imaging(1, 4, seed=1), _sync(7, 50, [ECG]), END]], vd=False)
    with pytest.raises(NotImplementedError, match="VB"):
        native.read_twix_pmu(str(path))


def test_without_an_ecg_lead_there_are_no_triggers(tmp_path):
    path = tmp_path / "resp.dat"
    synth.write_twix(path, [[_sync(7, 200, [("RESP", 200, [9], [0x4000])]), END]])
    got = native.read_twix_pmu(str(path))
    assert got["trigger_timestamp"] is None
    assert got["line_timestamp"].shape == (0,)


ECG = ("ECG1", 25, [1, 2], [0, 0])
REFUSED = {
    "unknown magic": ([ECG, (0x01090000, 25, [1, 2], [0, 0])], "magic 0x01090000"),
    "magic of a newer syngo XA": ([(0, 25, [1, 2], [0, 0])], "magic 0x00000000"),
    "channel twice": ([ECG, ECG], "twice"),
    "period 0": ([("ECG1", 0, [1, 2], [0, 0])], "period 0"),
    "samples past the end": ([("ECG1", 1, [1, 2], [0, 0])], "period 1 "),
    "too few samples read": ([("ECG1", 50, [1, 2], [0, 0])], "magic"),
    "leads disagree": ([ECG, ("ECG2", 25, [1, 2], [0, 0x4000])], "different marks"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_unknown_layout_raises(tmp_path, case):
    channels, match = REFUSED[case]
    path = tmp_path / "bad.dat"
    synth.write_twix(path, [[imaging(1, 4, seed=1), _sync(7, 50, channels), END]])
    with pytest.raises(NotImplementedError, match=match):
        native.read_twix_pmu(str(path))
    native.read_twix(str(path))  # the k-space does not depend on it


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda b: b[:-4], "room"),  # the packet runs past its line
        (lambda b: b[:56] + b"\1" + b[57:], "swapped 1"),
        (lambda b: b[:64] + b"\x08" + b[65:], "TimeStamp"),  # another clock
        (lambda b: (len(b) - 56).to_bytes(4, "little") + b[4:] + bytes(4), "ends at byte"),
        (lambda b: b[:20], "after its scan header"),
    ],
)
def test_inconsistent_sizes_raise(tmp_path, edit, match):
    seq = edit(pmu_data(7, 50, [ECG], pad=0))
    path = tmp_path / "bad.dat"
    synth.write_twix(path, [[Line(flags=("sync",), stamp=7, seq=seq), END]])
    with pytest.raises(NotImplementedError, match=match):
        native.read_twix_pmu(str(path))


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["later", "earlier"])
@pytest.mark.parametrize(("lost", "left"), [("ECG1", "RESP"), ("RESP", "ECG1")])
def test_a_channel_missing_from_a_packet_raises(tmp_path, order, lost, left):
    both = [("ECG1", 25, [1] * 8, [0] * 8), ("RESP", 200, [3], [0])]
    packets = [both, [c for c in both if c[0] == left]]
    path = tmp_path / "hole.dat"
    synth.write_twix(path, [[*(_sync(8 * k, 200, packets[o]) for k, o in enumerate(order)), END]])
    with pytest.raises(NotImplementedError, match=f"lacks {lost}"):
        native.read_twix_pmu(str(path))


def test_a_held_mark_is_one_trigger(tmp_path):
    """Also over a packet border, with its 1-tick overlap, but not over missing packets."""
    on = 0x4000
    marks = [
        (100, [0, on, on, 0]),
        (104, [0, 0, on, on]),
        (107, [on, on, 0, on]),
        (200, [on, 0, 0, 0]),
    ]
    lines = [_sync(t, 100, [("ECG1", 25, [0] * 4, m)]) for t, m in marks]
    path = tmp_path / "held.dat"
    synth.write_twix(path, [[*lines, END]])
    assert native.read_twix_pmu(str(path))["trigger_timestamp"].tolist() == [101, 106, 110, 200]


def test_times_run_past_midnight_within_a_packet(tmp_path):
    day = 34_560_000
    lines = [_sync(t, 100, [("ECG1", 25, [0] * 4, [0] * 4)]) for t in (day - 2, 2)]
    path = tmp_path / "midnight.dat"
    synth.write_twix(path, [[*lines, END]])
    times = native.read_twix_pmu(str(path))["signals"]["ECG1"]["timestamp"]
    assert times.tolist() == [day - 2, day - 1, day, day + 1, 2, 3, 4, 5]


def test_a_period_that_changes_raises(tmp_path):
    path = tmp_path / "period.dat"
    lines = [_sync(7, 50, [ECG]), _sync(9, 50, [("ECG1", 50, [1], [0])]), END]
    synth.write_twix(path, [lines])
    with pytest.raises(NotImplementedError, match="changes its period from 25 to 50"):
        native.read_twix_pmu(str(path))
