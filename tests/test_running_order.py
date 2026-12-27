"""Lines played in the order of the scan, against a Bloch simulation on a fine raster with a memory of its own."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from _error_problems import relative
from spectramr_io import patient_motion as pm
from spectramr_io.cine import acquire_cine
from spectramr_io.cine_order import ORDERS, played
from spectramr_io.patient_twin import PatientSpec, render_phases
from spectramr_io.pulseq import GAMMA_HZ_PER_T, read_pulseq
from spectramr_io.running_order import play_ordered
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_factor import concomitant_hz
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_running import play_running
from spectramr_io.scanner_twin import ScannerCondition, object_coils
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, FOV, TR = 16, 360.0, 3.4e-3
SCANNER = ScannerCondition(1.5, 2, coil_seed=3, snr0=50.0)
HEART = pm.Physiology(None, pm.Heartbeat(400.0), levels=3)
EDDY = ScannerErrors(eddy=((0.02, 0.4), (0.01, 6.0)))
SLOW = ScannerErrors(eddy=((0.01, 60.0), (0.01, 100.0)))
LOW = {"concomitant": True, "field_t": 0.064, "b0_axis": "x"}


@pytest.fixture(scope="module")
def seq():
    return sequence("balanced_ssfp", tr_ms=1e3 * TR, dwell_us=8.0, pulse_ms=0.6, flip_deg=50.0)


def sequence(kind, **given):
    text = write_sequence(kind, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, dummies=4, **given)
    return read_pulseq(text.encode())


def painter(field_t=1.5, device="cpu"):
    def render(phases):
        spec = PatientSpec("heart", "healthy", 3)
        maps = render_phases(spec, phases, matrix=N, fov_mm=FOV, field_t=field_t, device=device)
        # Short relaxation, so that the scan forgets its start within a second.
        return [replace(m, t1_ms=m.t1_ms * 0 + 120.0, t2_ms=m.t2_ms * 0 + 60.0) for m in maps]

    return render


def scan(seq, maps, scanner, rows, reads, laps, offset_mm):
    """``(read, coil, N)`` of the scan ``rows`` played ``laps`` times from rest; ``reads`` of the last one."""
    dt, events = 5e-6, seq.timeline()
    n = round(TR / dt)
    one = [seq.gradients(dt, start_s=e.t_excitation_s, duration_s=TR)[: n + 1] * GAMMA_HZ_PER_T
           for e in events[:-1]]  # fmt: skip
    # The last line is the first but one, turned over.
    one.append(one[1] * np.array([1.0, -1.0, 1.0]))
    keep = (maps.pd != 0).flatten()
    at = positions(maps.pd.shape, (N, N), maps.fov_mm, device="cpu") * 1e-3
    where = torch.stack([
        at[0].expand(maps.pd.shape).flatten(), at[1].expand(maps.pd.shape).flatten(),
        torch.full((maps.pd.numel(),), 1e-3 * offset_mm),
    ]).double()[:, keep]  # fmt: skip
    t1, t2, pd, ppm = (getattr(maps, k).flatten()[keep].double()
                       for k in ("t1_ms", "t2_ms", "pd", "ppm"))  # fmt: skip
    hz, e1, e2 = ppm * 42.577 * maps.field_t, torch.exp(-1e3 * TR / t1), torch.exp(-1e3 * TR / t2)
    weight = object_coils(scanner, maps, (N, N)).flatten(1)[:, keep].to(torch.complex128) * pd
    extra = [torch.zeros(n + 1, where.shape[1])] * N
    if scanner.concomitant:
        field = GAMMA_HZ_PER_T * maps.field_t, "xyz".index(scanner.b0_axis)
        extra = [concomitant_hz(torch.tensor(g), where, *field) for g in one]
    terms = [(a, tau * 1e-3) for a, tau in scanner.errors.eddy] if scanner.errors else []
    lags = [np.zeros(3) for _ in terms]
    m, z = torch.zeros(where.shape[1], dtype=torch.complex128), torch.ones(where.shape[1])
    z = z.double()
    c, s, out = math.cos(math.radians(50.0)), math.sin(math.radians(50.0)), {}
    for i in range(laps * len(rows)):
        row, j = rows[i % len(rows)], i - (laps - 1) * len(rows)
        m, z = torch.complex(c * m.real + s * z, m.imag), c * z - s * m.real
        g = one[row].copy()
        for k, (amplitude, tau) in enumerate(terms):
            keeps, change = math.exp(-dt / tau), np.diff(one[row], axis=0)
            for step in range(n):
                g[step] -= amplitude * lags[k]
                lags[k] = keeps * lags[k] + change[step] * tau / dt * (1 - keeps)
            g[n] -= amplitude * lags[k]
        # The concomitant field is that of the gradients as they are, eddy currents included.
        bent = (
            concomitant_hz(torch.tensor(g), where, *field)
            if terms and scanner.concomitant
            else extra[row]
        )
        rate = torch.tensor(g) @ where + bent + hz
        turns = torch.cat([rate[:1] * 0, (0.5 * dt * (rate[1:] + rate[:-1])).cumsum(0)])
        if j in reads:
            t = torch.tensor(events[row].sample_times_s - events[row].t_excitation_s)
            low = (t / dt).long()
            share = (t / dt - low)[:, None]
            angle = -2 * math.pi * (turns[low] * (1 - share) + turns[low + 1] * share)
            out[j] = (weight * m) @ torch.polar(torch.exp(-1e3 * t[:, None] / t2), angle).T
            # The slice, 8 mm thick, is not quite refocused.
            through = np.concatenate([[0.0], np.cumsum(0.5 * dt * (g[1:, 2] + g[:-1, 2]))])
            out[j] *= torch.tensor(
                np.sinc(8e-3 * np.interp(t.numpy(), dt * np.arange(n + 1), through))
            )
        # The phase of the pulse alternates.
        m = m * torch.polar(e2, -2 * math.pi * (turns[-1] + 0.5))
        z = 1 + (z - 1) * e1
    return torch.stack([out[j] for j in reads]) / (maps.oversample**2 * N)


def comb():
    return [r for f in range(12) for r in range(f % 4, N, 4)]


def segments():
    return [r for i in range(4) for r in list(range(i, N, 4)) * 3]


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("order", [comb, segments])
@pytest.mark.parametrize(
    ("change", "offset_mm"),
    [
        (LOW, 0.0),
        ({"errors": EDDY}, 0.0),
        ({"errors": SLOW}, 0.0),
        ({**LOW, "errors": EDDY}, 0.0),
        ({**LOW, "errors": EDDY}, 50.0),
    ],
)
def test_lines_remember_those_before_them(seq, device, order, change, offset_mm):
    rows, scanner = order(), replace(SCANNER, **change)
    maps = painter(scanner.field_t, device)([(0.0, 0.0)])[0]
    still = painter(scanner.field_t)([(0.0, 0.0)])[0]
    reads = [3, 8, 17, 30, len(rows) - 1]
    want = scan(seq, still, scanner, rows, reads, 6, offset_mm)
    late = 5 * len(rows)
    given = {"matrix": (N, N), "state": [0] * len(reads), "offset_mm": offset_mm}
    got, _ = play_ordered(
        seq, [maps], scanner, rows=rows * 6, pulse=[late + r for r in reads], **given
    )
    assert relative(got.cpu(), want) < 1.2e-3
    # Read after other lines they are others.
    back = rows[::-1]
    other, _ = play_ordered(
        seq,
        [maps],
        scanner,
        rows=back * 6,
        pulse=[late + back.index(rows[r]) for r in reads],
        **given,
    )
    assert relative(other.cpu(), want) > 5e-3


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    ("mode", "given"),
    [("real_time", {"acceleration": 4}), ("prospective", {"views": 4}), ("retrospective", {"views": 4})],
)  # fmt: skip
def test_without_a_memory_both_methods_agree(seq, device, mode, given):
    beat = pm.Heartbeat(400.0, gate_ms=10.0 if mode == "prospective" else None)
    kw = {"frames": 5, "matrix": (N, N), "noise_seed": 2, "mode": mode, "batch": 2, **given}
    a, b = (
        acquire_cine(seq, painter(device=device), SCANNER, replace(HEART, heartbeat=beat), method=m, **kw)
        for m in ("steady", "stepped")
    )  # fmt: skip
    assert len(a.states) > 1
    assert relative(b.kspace.cpu(), a.kspace.cpu()) < 1e-4
    assert relative(b.still.cpu(), a.still.cpu()) < 1e-4
    assert (a.record["method"], b.record["method"]) == ("steady", "stepped")
    assert b.record["order_error"] == 0.0


def test_a_cine_at_low_field_needs_the_order_of_its_lines(seq):
    scanner = replace(SCANNER, **LOW)
    kw = {"frames": 4, "matrix": (N, N), "noise_seed": None, "acceleration": 2}
    with pytest.raises(ValueError, match="acquire_cine\\(method='stepped'\\)"):
        acquire_cine(seq, painter(0.064), scanner, HEART, **kw)
    got = acquire_cine(seq, painter(0.064), scanner, HEART, method="stepped", **kw)
    rows = [r for f in range(4) for r in range(f % 2, N, 2)]
    line = {
        (f, r): i for i, (f, r) in enumerate(zip(np.repeat(range(4), N // 2), rows, strict=True))
    }
    apart, _ = play_ordered(
        seq, got.maps, scanner, matrix=(N, N), rows=rows, pulse=range(len(rows)),
        state=got_states(got, line),
    )  # fmt: skip
    for (f, r), i in line.items():
        assert relative(got.kspace[f, :, r], apart[i]) < 1e-5


def got_states(got, line):
    """The state of the lines, by their contraction."""
    seen = [got.contraction[f, r] for f, r in line]
    return [int(np.abs(got.states[:, 1] - round(2 * v) / 2).argmin()) for v in seen]


def test_the_order_of_the_pulses_holds_those_that_no_frame_takes():
    beat = pm.Heartbeat(100.0, gate_ms=10.0)
    _, row, time = ORDERS["prospective"](8, 2, 0.005, 4, beat)
    rows, pulse = played("prospective", row, time, 0.005, None)
    assert len(row) == 16 and len(rows) > 16 and pulse[-1] == len(rows) - 1
    assert (rows[pulse] == row).all() and (np.diff(pulse) >= 1).all()
    # The line before a wait is played on.
    assert (rows[pulse[7] : pulse[8]] == row[7]).all() and pulse[8] - pulse[7] > 1
    beat = pm.Heartbeat(100.0)
    _, row, time = ORDERS["retrospective"](8, 5, 0.005, 4, beat)
    rows, pulse = played("retrospective", row, time, 0.005, (8, 4, beat))
    assert (rows[pulse] == row).all() and len(rows) > pulse.max()


def test_what_the_stepped_method_does_not_play_is_refused(seq):
    kw = {"frames": 2, "matrix": (N, N), "noise_seed": None}
    with pytest.raises(ValueError, match="'leap' is not one of"):
        acquire_cine(seq, painter(), SCANNER, HEART, method="leap", **kw)
    with pytest.raises(ValueError, match="start_up: the stepped method"):
        acquire_cine(seq, painter(), SCANNER, HEART, method="stepped", start_up=True, **kw)
    spoiled = sequence("gradient_echo", tr_ms=8.0, te_ms=3.0, flip_deg=12.0)
    with pytest.raises(ValueError, match="only a balanced sequence"):
        acquire_cine(spoiled, painter(), SCANNER, HEART, method="stepped", **kw)
    with pytest.raises(ValueError, match="remembers the eddy currents"):
        play_running(seq, painter()([(0.0, 0.0)]), replace(SCANNER, errors=EDDY), matrix=(N, N))
