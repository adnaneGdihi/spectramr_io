"""Blood that enters the slice of a cine: its history against closed forms, its volume, and the cine."""

import numpy as np
import pytest
import torch
from spectramr_io import patient_motion as pm
from spectramr_io.balanced_history import over_rest
from spectramr_io.blood_flow import inflow_ratio
from spectramr_io.chamber_flow import Track, chambers
from spectramr_io.cine import acquire_cine
from spectramr_io.cine_pulses import pulses_of
from spectramr_io.heart_function import HeartFunction
from spectramr_io.patient_twin import PatientSpec, render_phases, render_slices
from spectramr_io.pulseq import GAMMA_HZ_PER_T, read_pulseq
from spectramr_io.scanner_errors import ScannerErrors, profile_scales
from spectramr_io.scanner_running import play_running
from spectramr_io.scanner_steady import balanced, repetition
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_blocks import Writer
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, FOV, TR = 48, 300.0, 0.006
SPEC = PatientSpec("heart", "healthy", 3, heart=HeartFunction())
SCANNER = ScannerCondition(1.5, 2, coil_seed=3)
HEART = pm.Heartbeat(900.0, 0.1)


def painter(device="cpu", spec=SPEC, matrix=N):
    return lambda phases: render_phases(
        spec, phases, matrix=matrix, fov_mm=FOV, field_t=1.5, device=device
    )


def sequence(family, **kw):
    kw = {"matrix": (N, N), "fov_mm": (FOV, FOV), "slice_mm": 8.0, "tr_ms": 1e3 * TR, **kw}
    return read_pulseq(write_sequence(family, dummies=4, **kw).encode())


@pytest.fixture(scope="module")
def ssfp():
    return sequence("balanced_ssfp", flip_deg=50.0)


def cine(seq, device="cpu", heart=HEART, breathing=None, spec=SPEC, scanner=SCANNER, **kw):
    kw = {"frames": 12, "noise_seed": None, "inflow": True, "acceleration": 4} | kw
    return acquire_cine(
        seq, painter(device, spec), scanner, pm.Physiology(breathing, heart), matrix=(N, N), **kw
    )


def kinds(device, t2, flips, turns):
    """The relaxation, flips and steady signal of kinds of blood, as ``over_rest`` takes them."""
    on = {"dtype": torch.float64, "device": device}
    flips, turns = torch.tensor(flips, **on), torch.tensor(turns, **on)
    t1, t2 = (torch.full_like(turns, v) for v in (1.5, t2))
    return {
        "flips": flips, "e1": torch.exp(-TR / t1), "e2": torch.exp(-TR / t2), "turns": turns,
        "still": balanced(t1, t2, flips, turns, TR),
    }  # fmt: skip


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("t2", [0.25, 1e-9])
@pytest.mark.parametrize("crossing", [1, 5, 40])
def test_blood_of_one_speed_is_that_of_the_closed_form(crossing, t2, device):
    # Everything rises by the ``crossing``-th part of the slice from pulse to pulse, one parcel each.
    step, pulses = 8.0 / crossing, 100
    edges = np.arange(-pulses - 2, crossing + 1) * step - 4.0
    rising = Track(np.stack([edges, edges]), 0.0, 1.0, np.full(pulses, 1e6))
    got = over_rest(
        [rising], np.zeros(pulses), np.arange(pulses) * step, [pulses - 1],
        **kinds(device, t2, [[0.8]], [0.5]), low=-4.0, width=8.0, periodic=False,
    )  # fmt: skip
    want = inflow_ratio(
        8e-3 / crossing / TR, thickness_m=8e-3, tr_s=TR, flip_rad=0.8, t1_s=1.5, t2_s=t2,
        balanced=t2 > 1e-3,
    )  # fmt: skip
    assert abs(complex(got[0, 0, 0]) - float(want)) < 1e-4 * float(want)


def plain(tracks, level, lift, wanted, k, low, width, laps, grown=None, spoil=(0.0, 0.0)):
    """``over_rest`` parcel by parcel and pulse by pulse in double precision, ``laps`` times over."""
    k = {n: v.cpu().numpy() for n, v in k.items()}
    out = np.ones((len(wanted), len(tracks), len(k["e1"])), complex)
    fall = k["e2"] * np.exp(-2j * np.pi * k["turns"])
    for g, t in enumerate(tracks):
        m = np.zeros((t.heights.shape[1] - 1, len(fall)), complex)
        z, last = np.ones(m.shape), 0.0
        middle = t.first + (np.arange(len(m)) + 0.5) * t.one
        for i in range(laps * len(level)):
            q = i % len(level)
            row = min(int(level[q]), len(t.heights) - 2)
            at = t.heights[row] + (t.heights[row + 1] - t.heights[row]) * (level[q] - row) + lift[q]
            m, z = m * fall, 1 + (z - 1) * k["e1"]
            height = 0.5 * (at[1:] + at[:-1])
            if grown is not None and i:
                m = (
                    m
                    * np.exp(-2j * np.pi * (grown[q] + spoil[0] * last + spoil[1] * height))[
                        :, None
                    ]
                )
            last = height
            gone = middle > t.held[q]
            m[gone], z[gone] = 0, 1
            place = np.floor((0.5 * (at[1:] + at[:-1]) - low) / width).astype(int)
            inside = ~gone & (place >= 0) & (place < len(k["flips"]))
            c, s = (f(k["flips"][place[inside]]) for f in (np.cos, np.sin))
            x, zz = m[inside], z[inside]
            m[inside] = c * x.real + s * zz + 1j * x.imag
            z[inside] = c * zz - s * x.real
            if q in wanted and i >= (laps - 1) * len(level) and inside.any():
                high = low + width * len(k["flips"])
                size = np.diff(np.clip(at, low, high))[inside, None]
                rest = (size * k["still"][place[inside]]).sum(0)
                out[wanted.index(q), g] = (size * m[inside]).sum(0) / rest
    return out


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("periodic", [False, True])
def test_the_kernel_is_the_plain_recursion(periodic, device):
    rest, full = painter()([(0.0, 0.0), (0.0, 1.0)])
    share = np.arange(60) / 60
    beat, lift = pm.contraction(share), 3.0 * np.sin(2 * np.pi * share)
    both = chambers(rest, full, 1.0)
    tracks = [c.track(beat, lift, (-6.0, 6.0), 20) for c in both.values()]
    k = kinds(device, 0.05, [[0.3, 0.2], [0.9, 0.6], [0.3, 0.2]], [0.5, 0.31])
    k["e1"], k["e2"] = k["e1"] ** 5, k["e2"] ** 5  # a lap of five times the length
    k["still"] = k["still"].clone() + 0.1
    level, wanted = both["left"].level(beat), [0, 7, 31, 59]
    got = over_rest(tracks, level, lift, wanted, **k, low=-6.0, width=4.0, periodic=periodic)
    want = plain(tracks, level, lift, wanted, k, -6.0, 4.0, 12 if periodic else 1)
    assert got.shape == want.shape == (4, 2, 2)
    np.testing.assert_allclose(got.cpu().numpy(), want, rtol=2e-4)


@pytest.mark.parametrize("device", devices())
def test_the_kernel_turns_the_blood_by_the_phase_of_the_pulses_and_the_spoiler(device):
    rest, full = painter()([(0.0, 0.0), (0.0, 1.0)])
    share = np.arange(90) / 60
    beat, lift = pm.contraction(share), 3.0 * np.sin(2 * np.pi * share)
    both = chambers(rest, full, 1.0)
    tracks = [c.track(beat, lift, (-6.0, 6.0), 20) for c in both.values()]
    k = kinds(device, 0.2, [[0.3, 0.2], [0.9, 0.6], [0.3, 0.2]], [0.5, 0.31])
    k["still"] = k["still"].clone() + 0.1
    more = {"grown": np.arange(90) * 13 / 40 % 1, "spoil": (0.28, 0.475)}
    level, wanted = both["left"].level(beat), [0, 7, 61, 89]
    got = over_rest(tracks, level, lift, wanted, **k, low=-6.0, width=4.0, periodic=False, **more)
    want = plain(tracks, level, lift, wanted, k, -6.0, 4.0, 1, **more)
    np.testing.assert_allclose(got.cpu().numpy(), want, atol=3e-4 * np.abs(want).max())
    with pytest.raises(ValueError, match="does not repeat"):
        over_rest(tracks, level, lift, wanted, **k, low=-6.0, width=4.0, periodic=True, **more)


@pytest.mark.parametrize("stage", [None, "chronic"])
def test_the_chambers_hold_the_volume_of_the_record(stage):
    spec = SPEC if stage is None else PatientSpec("heart", "infarct", 3, stage=stage, heart=HeartFunction())  # fmt: skip
    rest, half, full = painter(spec=spec, matrix=128)([(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)])
    left = chambers(rest, full, 1.0)["left"]
    for maps, beat in ((rest, 0.0), (half, 0.5), (full, 1.0)):
        assert left.total(beat) == pytest.approx(maps.record["heart"]["now"]["volume_ml"], rel=2e-3)


def test_blood_keeps_the_volume_below_it_and_leaves_when_there_is_no_room():
    rest, full = painter()([(0.0, 0.0), (0.0, 1.0)])
    share = np.arange(200) / 200
    beat = pm.contraction(share)
    for name, chamber in chambers(rest, full, 1.0).items():
        t = chamber.track(beat, np.zeros(200), (-4.0, 4.0), 32)
        volume = t.first + t.one * np.arange(t.heights.shape[1])
        for row, below in zip(t.heights, chamber.below, strict=True):
            there = volume < below[-1]
            np.testing.assert_allclose(np.interp(row[there], chamber.z, below), volume[there], atol=2e-2)  # fmt: skip
        gone = volume[:-1] + 0.5 * t.one > t.held[:, None]
        assert not gone[0].any()  # room for all at end-diastole
        assert gone.any(), name  # both eject so much that blood of the slice leaves them
        inside = np.diff(np.clip(t.heights[0], -4.0, 4.0)).astype(bool).sum()
        assert inside in (32, 33)


@pytest.mark.parametrize("device", devices())
def test_blood_that_stays_changes_nothing(ssfp, device):
    still = PatientSpec("heart", "healthy", 3, heart=HeartFunction(ejection_fraction=0.05))
    scan = cine(ssfp, device, spec=still)
    moved = cine(ssfp, device)
    assert max(abs(v - 1) for v in moved.record["inflow_gain"]) > 0.05
    off = cine(ssfp, device, inflow=False)
    assert off.record["inflow_gain"] is None
    assert torch.equal(off.kspace == 0, moved.kspace == 0)
    assert np.array_equal(off.states[off.truth], moved.states[moved.truth])
    assert max(scan.record["inflow_gain"]) < max(moved.record["inflow_gain"])


@pytest.mark.parametrize("kind", ["ssfp", "spoiled"])
@pytest.mark.parametrize("start", [0.1, 0.1033])
def test_a_regular_beat_followed_pulse_by_pulse_is_the_periodic_one(ssfp, kind, start):
    """Also where its pulses do not fall on the R wave."""
    seq = ssfp if kind == "ssfp" else sequence("gradient_echo", flip_deg=20.0, te_ms=2.0)
    regular = cine(seq, heart=pm.Heartbeat(900.0, start))
    beats = pm.Heartbeat(900.0, start, beats_ms=(900.0,) * 4, before=1)
    listed = cine(seq, heart=beats)
    size = (regular.kspace - cine(seq, heart=beats, inflow=False).kspace).norm()
    assert size > 0.02 * regular.kspace.norm()
    assert (regular.kspace - listed.kspace).norm() < 1e-3 * size


@pytest.mark.parametrize("device", devices())
def test_blood_is_spoiled_as_the_file_says(device):
    """The phase cycle of the pulses changes fresh blood; ``ideal_spoiling`` leaves nothing for it to change."""
    options = {"matrix": (N, N), "fov_mm": (FOV, FOV), "slice_mm": 8.0, "tr_ms": 1e3 * TR, "te_ms": 2.0,
               "flip_deg": 20.0, "dummies": 4}  # fmt: skip
    text = write_sequence("gradient_echo", **options).encode()
    played, ideal = (read_pulseq(text, ideal_spoiling=v) for v in (False, True))
    fresh, rest = (
        [cine(q, device, inflow=v).kspace for q in (played, ideal)] for v in (True, False)
    )
    change = [f - r for f, r in zip(fresh, rest, strict=True)]
    assert 0.02 < float((change[0] - change[1]).norm() / change[1].norm()) < 0.5


def test_the_spoiler_acts_when_the_file_plays_it():
    """The moment of a repetition over it, against the gradients on a raster."""
    seq = sequence("gradient_echo", flip_deg=20.0, te_ms=2.0)
    rep, dt = repetition(seq, 1.5, (0.0, 0.0, 0.0)), 1e-6
    start = seq.timeline()[0].t_excitation_s
    wave = np.asarray(seq.gradients(dt, start_s=start, duration_s=rep.tr_s))[:, 2]
    wave, at = wave * GAMMA_HZ_PER_T, (np.arange(len(wave)) + 0.5) * dt
    assert abs(wave.sum() * dt - rep.q[2]) < 1e-3 * abs(rep.q[2])
    late = (wave * at).sum() / wave.sum() / rep.tr_s
    assert abs(1 - rep.m1[2] / (rep.q[2] * rep.tr_s) - late) < 2e-3
    assert late > 0.55


@pytest.mark.parametrize(
    ("cycles", "turns", "enough"),
    [(1.0, 0.0, False), (3.0, 0.0, True), (0.5, 1.5, False), (0.5, 2.5, True), (0.5, 5.5, True)],
)
def test_a_spoiler_must_leave_one_coherence(cycles, turns, enough, monkeypatch):
    """``cycles`` per pixel along the readout and ``turns`` across the slice of 8 mm."""
    moments = [0.0, 0.0]

    def spoiler(self, turns, us=3000, y=0.0, z=0.0, most=0.0):
        self.move(us, "the spoiler", x=moments[0], y=float(y), z=moments[1] + float(z))

    monkeypatch.setattr(Writer, "spoiler", spoiler)
    options = {"flip_deg": 20.0, "te_ms": 3.0, "tr_ms": 9.0}
    left = repetition(sequence("gradient_echo", **options), 1.5, (0.0, 0.0, 0.0)).q
    moments[:] = [cycles * N / (FOV * 1e-3) - float(left[0]), turns / 8e-3 - float(left[2])]
    seq = sequence("gradient_echo", **options)
    if enough:
        assert max(cine(seq).record["inflow_gain"]) > 1.05
    else:
        with pytest.raises(ValueError, match="more than one coherence"):
            cine(seq)
        assert cine(seq, inflow=False).kspace.abs().max() > 0


@pytest.mark.parametrize("mode", ["real_time", "prospective"])
def test_a_beat_that_is_no_whole_number_of_pulses_is_not_rounded(ssfp, mode):
    """A lap of 150 or 151 pulses would be up to 0.02 of k-space off: the gain turns from pulse to pulse."""
    gated = {"mode": mode, "acceleration": 1, "views": 4, "frames": 6}
    more = {} if mode == "real_time" else gated
    hearts = [pm.Heartbeat(903.0, 0.0, gate_ms=None if mode == "real_time" else 0.0, **listed)
              for listed in ({}, {"beats_ms": (903.0,) * 40, "before": 1})]  # fmt: skip
    regular, listed = (cine(ssfp, heart=h, **more) for h in hearts)
    assert (regular.kspace - listed.kspace).norm() < 1e-6 * regular.kspace.norm()


@pytest.mark.parametrize("rr_ms", [900.0, 901.5, 903.0, 904.5, 717.0])
def test_the_pulses_of_a_scan_lie_on_its_readouts_and_go_on_between_its_groups(rr_ms):
    """Every wait before a group is the same and one to two repetitions, also where RR is half a one off."""
    groups = np.arange(8)[:, None] * (rr_ms * 1e-3) + np.arange(24) * TR + 0.0123
    reads = groups[:, ::-1].reshape(-1)
    at, which = pulses_of(reads, TR, 5)
    np.testing.assert_allclose(at[which], reads, atol=2e-9)
    np.testing.assert_allclose(at[:6], 0.0123 + np.arange(-5, 1) * TR, atol=1e-9)
    gaps = np.diff(at)
    last = np.diff(at)[which.reshape(8, 24).min(1)[1:] - 1]
    np.testing.assert_allclose(last, last[0], atol=1e-8)
    assert TR - 1e-8 <= last[0] < 2 * TR
    assert (np.abs(gaps - TR) > 1e-7).sum() == (0 if abs(last[0] - TR) < 1e-8 else 7)


def test_both_methods_have_the_same_blood(ssfp):
    ways = [cine(ssfp, method=m) for m in ("steady", "stepped")]
    assert (ways[0].kspace - ways[1].kspace).norm() < 1e-4 * ways[0].kspace.norm()
    assert (ways[0].still - ways[1].still).norm() < 1e-4 * ways[0].still.norm()


def test_both_methods_have_the_same_blood_under_concomitant_fields(ssfp):
    bent = ScannerCondition(1.5, 2, coil_seed=3, concomitant=True)
    adds = [
        cine(ssfp, method=m, scanner=bent).kspace
        - cine(ssfp, method=m, scanner=bent, inflow=False).kspace
        for m in ("steady", "stepped")
    ]
    assert (adds[0] - adds[1]).norm() < 0.01 * adds[0].norm()


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    ("family", "more"),
    [
        ("balanced_ssfp", {}), ("gradient_echo", {"spread": True}),
        ("balanced_ssfp", {"concomitant": True}),
    ],
)  # fmt: skip
def test_gains_multiply_the_cells_of_a_steady_state(family, more, device):
    seq = sequence(family, flip_deg=50.0, **({} if family == "balanced_ssfp" else {"te_ms": 2.0}))
    maps = painter(device)([(0.0, 0.0), (0.0, 1.0)])
    if "spread" in more:
        more = {"b0_spread_hz": torch.full((3, *maps[0].pd.shape), 20.0, device=device)}
    scanner = ScannerCondition(1.5, 2, coil_seed=3, **more)
    heavy = torch.full((2, maps[0].pd.numel()), 1.0 + 0j, device=device, dtype=torch.complex64)
    heavy[1] = 0.5j
    play = lambda **kw: play_running(seq, maps, scanner, matrix=(N, N), **kw).signal  # noqa: E731
    plain, got = play(), play(gains=[heavy, heavy])
    assert got.shape == (2, 2, *plain.shape[1:])
    limit = 2e-6 * float(plain.abs().max())
    assert (got[:, 0] - plain).abs().max() < limit
    assert (got[:, 1] - 0.5j * plain).abs().max() < limit
    with pytest.raises(ValueError, match="gains are those"):
        play(gains=[heavy, heavy], start=(np.zeros(4, int), np.arange(4)))


def test_a_frame_of_all_lines_without_noise_shows_the_blood_of_its_truth(ssfp):
    slow = pm.Heartbeat(60000.0, 0.8)  # at rest during the scan, between both fillings
    scan = cine(ssfp, heart=slow, frames=2, acceleration=1)
    assert torch.allclose(scan.kspace, scan.true_kspace(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", ["prospective", "retrospective"])
def test_gated_and_breathing_cines_take_it(ssfp, mode):
    heart = pm.Heartbeat(900.0, gate_ms=20.0 if mode == "prospective" else None)
    kw = {"mode": mode, "frames": 8, "views": 6, "acceleration": 1}
    held = cine(ssfp, heart=heart, **kw)
    breath = cine(ssfp, heart=heart, breathing=pm.Breathing(4.0, 0.2), **kw)
    # The frames of a gated cine are those of a breath held out.
    assert torch.allclose(held.true_kspace(), breath.true_kspace(), rtol=0, atol=1e-6)
    assert not torch.allclose(held.kspace, breath.kspace)


def test_the_record_names_what_is_assumed(ssfp):
    record = cine(ssfp).record
    assert record["filling"]["left"] == 0.259 and record["inflow"] == "plug"
    assert cine(ssfp, inflow=False).record["inflow"] is None
    assert record["filling"]["assumed"] == {"rr_ms_of_the_rates": 925.0, "atrial": 0.14}


def test_what_inflow_does_not_have_is_refused(ssfp):
    with pytest.raises(ValueError, match="does not beat"):
        cine(ssfp, heart=None)
    with pytest.raises(ValueError, match="HeartFunction"):
        cine(ssfp, spec=PatientSpec("heart", "healthy", 3))
    with pytest.raises(ValueError, match="inflow_profile 'laminar'"):
        cine(ssfp, inflow_profile="laminar")
    with pytest.raises(ValueError, match="start_up: the inflow"):
        cine(ssfp, start_up=True)


@pytest.mark.parametrize("method", ["steady", "stepped"])
def test_a_slice_beyond_the_ventricles_is_as_without_inflow(ssfp, method):
    def beyond(phases):
        rows = [{"z_mm": 80.0, "phase": p} for p in phases]
        return render_slices(SPEC, N, FOV, 1.5, 2, "cpu", rows, op="test")

    on, off = (
        acquire_cine(
            ssfp, beyond, SCANNER, pm.Physiology(None, HEART), matrix=(N, N), frames=4,
            acceleration=4, noise_seed=None, method=method, inflow=inflow,
        )
        for inflow in (True, False)
    )  # fmt: skip
    assert on.record["inflow_gain"] == [1.0] * 4
    torch.testing.assert_close(on.kspace, off.kspace)


@pytest.mark.parametrize(
    ("profile", "bins", "holes"),
    [("small_tip", 15, True), ("bloch", 15, False), ("bloch", 31, True)],
)
def test_blood_goes_through_the_parts_of_the_slice_that_no_pulse_turns(
    monkeypatch, profile, bins, holes
):
    """Every bin has the flip angle of its own height, also above one that the slice drops."""
    seen = []

    def spy(*args, **k):
        seen.append((k["flips"][:, 0], k["low"], k["width"]))
        return over_rest(*args, **k)

    monkeypatch.setattr("spectramr_io.cine_inflow.over_rest", spy)
    seq = sequence("gradient_echo", flip_deg=20.0, te_ms=2.0)
    errors = ScannerErrors(slice_profile=profile, slice_bins=bins)
    cine(seq, scanner=ScannerCondition(1.5, 2, coil_seed=3, errors=errors), frames=2)
    flips, low, width = seen[0]
    z = low + width * (np.arange(len(flips)) + 0.5)
    want = np.radians(20.0) * profile_scales(seq, profile, z)[:, -1]
    np.testing.assert_allclose(flips.cpu(), want, atol=1e-4)
    assert bool((np.abs(want) < 1e-4 * np.radians(20.0)).any()) == holes
