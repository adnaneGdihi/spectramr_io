"""Eddy currents and delays in the velocity encoding, line by line in the order that is played, against a direct integral
of the gradients of the files made here."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
lfilter = pytest.importorskip("scipy.signal").lfilter

from spectramr_io import eddy_order, gpu, scanner_lines
from spectramr_io.cine_order import played, retrospective_plan
from spectramr_io.flow_moments import echo_moments, readout_gains
from spectramr_io.heart_rhythm import Heartbeat
from spectramr_io.phase_contrast import acquire_phase_contrast
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_sequence import read_cartesian
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_library import parsed_sequence, write_sequence
from test_gated_volume import RHYTHM, SCAN, patient
from test_phase_contrast import SCAN as SLICE
from test_phase_contrast import vessel

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
STEP = 1e-6
FAMILY = {"matrix": (6, 16), "fov_mm": (120.0, 160.0), "slice_mm": 40.0, "partitions": 2, "tr_ms": 7.0,
          "te_ms": 4.0, "flip_deg": 12.0, "dwell_us": 10.0, "pulse_ms": 1.0, "venc_cm_s": 120.0}  # fmt: skip
EDDY = ((0.03, 0.7), (0.05, 6.0), (-0.02, 90.0))
ERRORS = ScannerErrors(eddy=EDDY, gradient_delay_us=(3.0, -2.0, 4.0))


def repetitions(text):
    """Every repetition of a file: gradients ``(3, n)`` Hz/m each microsecond, that of the pulse centre, and the times of
    the samples in microseconds or None."""
    rows, section = {}, None
    for line in text.splitlines():
        if line.startswith("["):
            section = rows.setdefault(line.strip(), [])
        elif line.strip() and not line.startswith("#") and section is not None:
            section.append(line.split())
    table = {n: {r[0]: r[1:] for r in rows[n]} for n in ("[TRAP]", "[RF]", "[ADC]")}
    out = []
    for block in rows["[BLOCKS]"]:
        n = int(block[1]) * 10
        g = np.zeros((3, n))
        for axis in range(3):
            if block[3 + axis] != "0":
                top, rise, flat, fall, late = map(
                    float, table["[TRAP]"][block[3 + axis]]
                )
                u = np.arange(n) + 0.5 - late
                g[axis] = top * np.clip(
                    np.minimum(u / rise, (rise + flat + fall - u) / fall), 0, 1
                )
        if block[2] != "0":
            pulse = table["[RF]"][block[2]]
            out.append([[], float(pulse[4]) + float(pulse[5]), None])
        done = sum(v.shape[1] for v in out[-1][0])
        if block[6] != "0":
            count, dwell, late = map(float, table["[ADC]"][block[6]][:3])
            out[-1][2] = done + late + (np.arange(count) + 0.5) * dwell * 1e-3
        out[-1][0].append(g)
    return [(np.concatenate(g, 1), centre, times) for g, centre, times in out]


def integrated(plays, errors):
    """``(k, m1)`` ``(play, sample, 3)`` of repetitions played one after the other, by sums over microseconds."""
    whole = np.concatenate([g for g, *_ in plays], 1)
    for row, late in zip(whole, errors.gradient_delay_us, strict=True):
        row[:] = np.roll(row, int(late))  # the scan begins and ends without a gradient
    change, played = np.diff(whole, axis=1, prepend=0.0), whole.copy()
    for size, tau in errors.eddy:
        played -= size * lfilter(
            [1.0], [1.0, -math.exp(-STEP / (tau * 1e-3))], change, axis=1
        )
    out, begin = [], 0
    for g, centre, times in plays:
        if times is not None:
            mine = played[:, begin + round(centre) : begin + g.shape[1]]
            t = (np.arange(mine.shape[1]) + 0.5) * STEP
            sums = [
                np.pad(np.cumsum(mine * w, 1), ((0, 0), (1, 0))) * STEP
                for w in (1.0, t)
            ]
            ticks = np.arange(sums[0].shape[1])
            out.append(
                [[np.interp(times - centre, ticks, row) for row in s] for s in sums]
            )
        begin += g.shape[1]
    k, m1 = np.asarray(out).transpose(1, 0, 3, 2)
    return k, m1


def files(**kw):
    texts = [
        write_sequence(
            "phase_contrast", **FAMILY, **kw, venc_axis=axis, venc_state=state
        )
        for state, axis in (("reference", "x"), ("encoded", "x"), ("encoded", "z"))
    ]
    seqs = [
        parsed_sequence(
            "phase_contrast", **FAMILY, **kw, venc_axis=axis, venc_state=state
        )
        for state, axis in (("reference", "x"), ("encoded", "x"), ("encoded", "z"))
    ]
    return [repetitions(t) for t in texts], seqs


def library(seq, errors):
    """``(k, m1)`` ``(line, sample, 3)`` that the closed form gives a line."""
    a = read_cartesian(seq, 3.0, 20.0)
    scanner = SimpleNamespace(field_t=3.0, concomitant=False)
    k, _ = scanner_lines._played(seq, a, errors, scanner, torch.as_tensor)
    m1 = echo_moments(seq, 3.0, errors)[0][a["readouts"]]
    m1 = eddy_order.carried_moments(errors, m1, a["t"], a["readouts"])
    return k.numpy(), m1


def close(got, want, nominal):
    """Within 1 % of what the errors change."""
    change = np.abs(want - nominal).max()
    np.testing.assert_allclose(
        got, want, atol=0.01 * change + 1e-9 * np.abs(want).max()
    )


@pytest.mark.parametrize(
    "errors",
    [replace(ERRORS, eddy=()), replace(ERRORS, gradient_delay_us=(0, 0, 0)), ERRORS],
)
def test_the_moments_of_a_file_are_those_of_its_played_gradients(errors):
    for rows, seq in zip(*files(dummies=3), strict=True):
        k, m1 = integrated(rows, errors)
        got_k, got_m1 = library(seq, errors)
        mid = k.shape[1] // 2
        close(got_k, k, library(seq, ScannerErrors())[0])
        close(got_m1, m1[:, mid], echo_moments(seq, 3.0)[0])
        gains = np.stack(readout_gains(seq, 3.0, errors))
        close(gains, m1 - m1[:, mid : mid + 1], np.stack(readout_gains(seq, 3.0)))


def test_encodings_in_turn_have_the_eddy_currents_of_each_other():
    rows, seqs = files(dummies=3)
    k, m1 = integrated([r for turn in zip(*rows, strict=True) for r in turn], ERRORS)
    carried = eddy_order.in_turn(seqs, ERRORS, None)
    for e, seq in enumerate(seqs):
        alone_k, alone_m1 = library(seq, ERRORS)
        got_k, got_m1 = library(seq, eddy_order.with_carried(ERRORS, carried[e]))
        close(got_k, k[e :: len(seqs)], alone_k)
        close(got_m1, m1[e :: len(seqs), k.shape[1] // 2], alone_m1)


def test_real_beats_have_the_eddy_currents_of_the_lines_read_before():
    rows, seqs = files(dummies=2)
    beat, step, views = (
        Heartbeat(300.0, start=0.3, beats_ms=(300.0, 250.0, 370.0) * 4),
        3 * 7e-3,
        5,
    )
    lines, _ = played("retrospective", None, np.zeros(1), step, (12, views, beat))
    frame, line, _, readout = retrospective_plan(12, 2, step, views, beat)
    np.testing.assert_array_equal(lines[readout], line)
    assert len(lines) > 2 * 24
    plays = [r[d] for d in range(2) for r in rows] + [
        r[2 + n] for n in lines for r in rows
    ]
    k, m1 = integrated(plays, ERRORS)
    carried = eddy_order.in_turn(seqs, ERRORS, lines)
    for e, seq in enumerate(seqs):
        alone_k, alone_m1 = library(seq, ERRORS)
        for f in range(2):
            mine = np.zeros((12, *carried[e].shape[1:]))
            mine[line[frame == f]] = carried[e][readout[frame == f]]
            got_k, got_m1 = library(seq, eddy_order.with_carried(ERRORS, mine))
            at = np.empty(12, int)
            at[line[frame == f]] = readout[frame == f] * 3 + e
            close(got_k, k[at], alone_k)
            close(got_m1, m1[at, k.shape[1] // 2], alone_m1)


def quick(layers, alone=False):
    """``layers`` that are steady after few repetitions and forget one before the next; ``alone`` the blood."""
    code = layers[0].label_names.index("blood")
    return [
        replace(
            m, t1_ms=torch.full_like(m.t1_ms, 30.0), t2_ms=torch.full_like(m.t2_ms, 8.0),
            pd=torch.where(m.labels == code, m.pd, 0.0) if alone else m.pd,
        )
        for m in layers
    ]  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("way", ["slice", "closed", "played", "interleaved"])
def test_blood_turns_by_the_moment_that_is_played_in_every_sample(way, device):
    """Blood alone, of one velocity ``v``: with its velocity phase every sample is ``exp(-2 pi i M . v)`` times that
    without, whatever the coils and the place. ``M`` is that of the integral made here."""
    errors = ScannerErrors(eddy=((0.05, 5.0),), gradient_delay_us=(2.0, 0.0, -3.0))
    scanner = ScannerCondition(3.0, 1, coil_seed=1, errors=errors)
    family = {
        "tr_ms": 60.0,
        "te_ms": 4.0,
        "flip_deg": 12.0,
        "dummies": 6,
        "dwell_us": 10.0,
        "pulse_ms": 1.0,
    }
    scans = []
    for on in (True, False):
        if way == "slice":
            maps, _ = vessel((10.0, -20.0, 40.0), device=device)
            maps = quick([replace(maps, flow=replace(maps.flow, velocity_phase=on))])[0]
            scan = acquire_phase_contrast(
                maps,
                scanner,
                matrix=(32, 32),
                venc_cm_s=120.0,
                noise_seed=None,
                min_amplitude=1e-6,
                **family,
            )
            shape, v = (
                {
                    "matrix": (32, 32),
                    "slice_mm": float(maps.slice_mm),
                    "fov_mm": maps.fov_mm,
                },
                (10, -20, 40),
            )
        else:
            layers, flow = patient(device, profile="plug", inflow=False)
            # One velocity for all cells: that of the lumen keeps the flow, layer by layer.
            one = flow.unit.new_tensor([0.2, -0.3, 0.9])[:, None]
            flow = replace(flow, unit=one.expand_as(flow.unit).clone())
            layers, maps = quick(layers, alone=True), layers[0]
            how = {"closed": {}, "played": {"method": "played", "min_amplitude": 1e-6}}
            how = how.get(way, {"order": "interleaved"})
            v = flow.velocity(0)[:, 0].tolist()
            flow = replace(flow, velocity_phase=on, frame=0)
            scan = acquire_volume_phase_contrast(
                layers, scanner, flow=flow, **(SCAN | family | how)
            )
            shape = {
                "matrix": (24, 24),
                "slice_mm": 48.0,
                "partitions": 4,
                "fov_mm": maps.fov_mm,
            }
        scans.append(scan.kspace[0, :, 0].flatten(1, -2).cpu().numpy())
    rows = [
        repetitions(write_sequence(
            "phase_contrast", venc_axis="z", venc_state=state, venc_cm_s=120.0, **family, **shape
        ))
        for state in ("reference", "encoded")
    ]  # fmt: skip
    # A slab has its blood in place in the middle of the velocity encoding, a slice at the excitation.
    late = scan.record.get("velocity_at_s", 0.0)
    assert (late > 0) == (way != "slice")

    def moment(rows, errors):
        k, m1 = integrated(rows, errors)
        return m1 - late * k

    if way == "interleaved":
        m1 = moment([r for turn in zip(*rows, strict=True) for r in turn], errors)
        m1 = np.stack([m1[::2], m1[1::2]])
    else:
        m1 = np.stack([moment(r, errors) for r in rows])
    nominal = np.stack([moment(r, ScannerErrors()) for r in rows])
    turned, plain = scans
    strong = np.abs(plain) > 0.02 * np.abs(plain).max()
    got = (turned / np.where(strong, plain, 1.0))[strong]
    want, written = (
        np.exp(-2j * np.pi * (m @ np.asarray(v)) * 1e-2)[strong] for m in (m1, nominal)
    )
    assert strong.sum() > 100 and np.abs(v).max() > 30
    assert np.abs(got - want).max() < 0.02 * np.abs(want - written).max()


def test_the_order_is_named_and_changes_eddy_currents_alone():
    layers, flow = patient()
    one = replace(flow, frame=0)
    plain, eddy = (
        ScannerCondition(3.0, 1, coil_seed=1, errors=e)
        for e in (None, ScannerErrors(eddy=((0.01, 5.0),)))
    )
    got = {
        (name, order): acquire_volume_phase_contrast(
            layers, s, flow=one, order=order, **SCAN
        )
        for name, s in (("plain", plain), ("eddy", eddy))
        for order in ("segmented", "interleaved")
    }
    assert torch.equal(
        got["plain", "segmented"].kspace, got["plain", "interleaved"].kspace
    )
    assert not torch.equal(
        got["eddy", "segmented"].kspace, got["eddy", "interleaved"].kspace
    )
    assert {o: s.record["order"] for (_, o), s in got.items()} == {o: o for _, o in got}
    with pytest.raises(ValueError, match="unknown order 'random'"):
        acquire_volume_phase_contrast(layers, plain, flow=one, order="random", **SCAN)
    with pytest.raises(ValueError, match="use method 'closed'"):
        acquire_volume_phase_contrast(
            layers, eddy, flow=one, order="interleaved", method="played", **SCAN
        )


def test_the_background_of_encodings_in_turn_is_about_twice_that_of_a_file():
    """The velocity that tissue at rest decodes to, across the phase-encoded axis, at 5 ms: the reviewer of this model
    found 6.6 cm/s at 10 cm for one encoding after the other and 13.6 for encodings in turn, at 1 %."""
    family = FAMILY | {"dummies": 40}
    texts = [
        write_sequence("phase_contrast", venc_axis="z", venc_state=s, **family)
        for s in ("reference", "encoded")
    ]
    rows, errors = [repetitions(t) for t in texts], ScannerErrors(eddy=((0.01, 5.0),))
    alone = [integrated(r, errors)[0] for r in rows]
    turns = integrated([r for turn in zip(*rows, strict=True) for r in turn], errors)[0]
    alone, turns = alone[1] - alone[0], turns[1::2] - turns[::2]
    ratio = np.abs(turns[:, 8, 2]).mean() / np.abs(alone[:, 8, 2]).mean()
    assert 1.5 < ratio < 2.5
    seqs = [
        parsed_sequence("phase_contrast", venc_axis="z", venc_state=s, **family)
        for s in ("reference", "encoded")
    ]
    carried = eddy_order.in_turn(seqs, errors, None)
    ks = [
        library(s, eddy_order.with_carried(errors, c))[0]
        for s, c in zip(seqs, carried, strict=True)
    ]
    np.testing.assert_allclose(
        (ks[1] - ks[0])[..., 2], turns[..., 2], atol=0.01 * np.abs(turns).max()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_over_real_beats_every_phase_has_tissue_of_its_own(device):
    layers, flow = patient(device, heartbeat=RHYTHM)
    eddy = ScannerCondition(
        3.0, 1, coil_seed=1, errors=ScannerErrors(eddy=((0.05, 60.0),))
    )
    still = replace(flow, velocity_phase=False, inflow=False)
    scan = acquire_volume_phase_contrast(layers, eddy, flow=still, views=4, **SCAN)
    assert scan.record["order"] == "interleaved"
    first = scan.kspace[0]
    assert max(float((p - first).norm() / first.norm()) for p in scan.kspace[1:]) > 1e-5


@pytest.mark.parametrize("way", ["slice", "closed", "played"])
def test_a_motion_of_zeros_is_no_motion(way):
    if way == "slice":
        maps, _ = vessel()
        shots = SLICE["dummies"] + 32
        run = lambda s: acquire_phase_contrast(maps, s, venc_cm_s=150.0, **SLICE)  # noqa: E731
    else:
        layers, flow = patient()
        shots = 96 + 6
        kw = SCAN | {"tr_ms": 60.0, "dummies": 6, "method": way}
        layers = quick(layers)
        run = lambda s: acquire_volume_phase_contrast(  # noqa: E731
            layers, s, flow=replace(flow, frame=0), **kw
        )
    nothing = ScannerErrors(motion=Motion(np.zeros((shots, 3)), np.zeros((shots, 3))))
    plain = ScannerCondition(3.0, 1, coil_seed=1)
    got, want = run(replace(plain, errors=nothing)), run(plain)
    assert torch.equal(got.kspace, want.kspace)
    assert got.record["velocity_frame"] == "patient_at_rest"
