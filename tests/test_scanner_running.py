"""A scan that runs on, against a Bloch recursion of its own and the engine that plays every pulse."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _bloch_lines import lines, materials, shots
from _error_problems import relative
from spectramr_io import repetition_errors
from spectramr_io.patient_twin import PatientSpec, render_patient, render_phases
from spectramr_io.pulseq import read_pulseq
from spectramr_io.repetition_errors import Waveform
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_factor import concomitant_hz
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_running import play_running
from spectramr_io.scanner_states import play_states
from spectramr_io.scanner_steady import balanced, coherences, repetition
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, FOV = 32, 360.0
SCANNER = ScannerCondition(1.5, 2, coil_seed=3, snr0=50.0)
SSFP = ("balanced_ssfp", {"tr_ms": 3.4, "dwell_us": 4.0, "pulse_ms": 0.6, "flip_deg": 50.0})
GRE = ("gradient_echo", {"tr_ms": 8.0, "te_ms": 3.0, "flip_deg": 12.0})


def sequence(kind, given, ideal=False, **more):
    text = write_sequence(
        kind, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, **{"dummies": 20, **given, **more}
    )
    return read_pulseq(text.encode(), ideal_spoiling=ideal)


def heart(device="cpu", **kw):
    spec = PatientSpec("heart", "healthy", 3)
    return render_patient(spec, matrix=N, fov_mm=FOV, field_t=1.5, device=device, **kw)


def run(seq, maps, scanner=SCANNER, **kw):
    return play_running(seq, [maps], scanner, matrix=(N, N), **kw)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    ("kind", "ideal", "off", "steady", "start"),
    [(SSFP, False, False, 0.003, 1e-4), (SSFP, False, True, 0.003, 1e-4),
     (GRE, True, False, 1e-4, 1e-4), (GRE, False, True, 0.01, 0.01)],
)  # fmt: skip
def test_every_frame_is_that_of_its_time_and_the_late_ones_are_steady(
    device, kind, ideal, off, steady, start
):
    seq, maps = sequence(*kind, ideal), heart()
    grid = torch.zeros(maps.pd.shape)
    grid[:, N:], grid[:N] = 60.0, grid[:N] - 35.0
    scanner = replace(SCANNER, b0_hz=grid if off else 0.0)
    kinds, which = materials(maps, scanner.b0_hz)
    tr, te = kind[1]["tr_ms"] * 1e-3, float(seq.timeline()[0].te_s)
    count = int(16 / tr) // 2 * 2
    seen = shots(kind[0], *kinds, kind[1]["flip_deg"], tr, te, count, ideal=ideal)
    late = seen[:, -300:].mean(1, keepdim=True).expand(-1, N)

    here = replace(scanner, b0_hz=grid.to(device) if off else 0.0)
    line = np.arange(3 * N) % N
    got = run(seq, heart(device), here, start=(0 * line, line))
    want = lines(maps, scanner, (N, N), seq, kinds, which, late)
    assert relative(got.signal[0].cpu(), want) < steady
    assert got.balanced == (kind is SSFP)
    for frame in (0, 2):
        at = slice(20 + frame * N, 20 + (frame + 1) * N)
        want = lines(maps, scanner, (N, N), seq, kinds, which, seen[:, at])
        own = got.first[frame * N : (frame + 1) * N].permute(1, 0, 2).cpu()
        assert relative(own, want) < start, frame
    # The start is what the engine plays pulse by pulse.
    played = play(seq, maps, scanner, matrix=(N, N), noise_seed=None, method="tissues").signal
    own = got.first[:N].permute(1, 0, 2).cpu()
    assert relative(own, played.unflatten(1, (N, N))) < max(start, 1e-3)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("kind", [SSFP, GRE])
def test_errors_of_the_scanner_are_those_of_a_long_play(device, kind):
    """Slice profile, B1, a late gradient and a spread of the field, once the engine has run long enough:
    short T1 makes that few pulses."""
    seq = sequence(*kind, dummies=60)
    maps = short(heart(device))
    b1 = torch.ones_like(maps.pd)
    b1[:, N:] = 0.8
    errors = ScannerErrors(slice_profile="bloch", gradient_delay_us=(2.0, 0.0, 0.0), slice_bins=9)
    spread = torch.zeros((3, *maps.pd.shape), device=maps.pd.device)
    spread[0, :N] = 8.0
    for scanner in (
        replace(SCANNER, errors=errors, b1_scale=b1), replace(SCANNER, b0_spread_hz=spread)
    ):  # fmt: skip
        want = play(seq, maps, scanner, matrix=(N, N), noise_seed=None)
        got = run(seq, maps, scanner)
        assert relative(got.signal[0].cpu(), want.signal.unflatten(1, (N, N)).cpu()) < 5e-3
        assert got.noise_std == pytest.approx(float(want.noise_std[0]))


def short(maps, t1=40.0, t2=15.0):
    return replace(maps, t1_ms=maps.t1_ms * 0 + t1, t2_ms=maps.t2_ms * 0 + t2)


BENT = GradientNonlinearity(x={"x3-3xy2": 2.0}, y={"x3-3xy2": 1.5}, radius_mm=100.0)
FULL = {"eddy": ((0.01, 1.0),), "slice_profile": "bloch", "slice_bins": 9}


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    ("kind", "change", "close"),
    [
        (SSFP, {"concomitant": True}, 2e-4),
        (GRE, {"concomitant": True}, 2e-4),
        (SSFP, {"errors": ScannerErrors(gradient_nonlinearity=BENT)}, 2e-4),
        (GRE, {"errors": ScannerErrors(gradient_nonlinearity=BENT)}, 2e-4),
        (GRE, {"errors": ScannerErrors(**FULL, gradient_delay_us=(2.0, 0.0, 0.0))}, 1e-3),
        # Every line has another concomitant phase per repetition, and remembers that of the one before.
        (SSFP, {"concomitant": True, "field_t": 0.55, "b0_axis": "x"}, 3e-3),
        (GRE, {"concomitant": True, "field_t": 0.064, "b0_axis": "x"}, 5e-4),
    ],
)  # fmt: skip
def test_bent_and_late_gradients_are_those_of_a_long_play(device, kind, change, close):
    seq, maps = sequence(*kind, dummies=60), short(heart(device))
    maps = replace(maps, field_t=change.get("field_t", 1.5))
    scanner = replace(SCANNER, **change)
    low = {"min_amplitude": 1e-3} if kind is SSFP and "errors" in change else {}
    want, plain = (
        play(seq, maps, v, matrix=(N, N), noise_seed=None, **low).signal.unflatten(1, (N, N)).cpu()
        for v in (scanner, replace(SCANNER, field_t=scanner.field_t))
    )
    got = run(seq, maps, scanner).signal[0].cpu()
    assert relative(got, want) < close < 0.01 < relative(want, plain)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("axis", ["x", "z"])
def test_a_slice_off_the_isocentre_with_the_field_of_its_eddy_currents(device, axis):
    """The concomitant field is that of the gradients as they are, eddy currents included."""
    seq = sequence(*GRE, ideal=True, dummies=20)
    maps = replace(short(heart(device), 20.0, 8.0), field_t=0.064)
    errors = ScannerErrors(eddy=((0.01, 1.0), (0.01, 8.0)), gradient_nonlinearity=BENT)
    scanner = replace(SCANNER, field_t=0.064, b0_axis=axis, concomitant=True, errors=errors)
    want = play(seq, maps, scanner, matrix=(N, N), noise_seed=None, offset_mm=50.0).signal
    want = want.unflatten(1, (N, N)).cpu()
    assert relative(run(seq, maps, scanner, offset_mm=50.0).signal[0].cpu(), want) < 3e-3
    assert relative(run(seq, maps, scanner).signal[0].cpu(), want) > 0.1
    with pytest.raises(ValueError, match="offset_mm must be finite"):
        run(seq, maps, scanner, offset_mm=float("nan"))


def test_an_eddy_current_of_the_phase_encoding_reaches_into_the_readout():
    """Of 5 ms, ideally spoiled, so the engine can follow it."""
    seq, maps = sequence(*GRE, ideal=True, dummies=60), short(heart())
    scanner = replace(SCANNER, errors=ScannerErrors(eddy=((0.02, 5.0),)))
    want = play(seq, maps, scanner, matrix=(N, N), noise_seed=None).signal.unflatten(1, (N, N))
    got = run(seq, maps, scanner).signal[0]
    assert relative(got, want) < 6e-3
    # The first line comes after dummies without a phase encoding: a jump of half of k-space.
    assert relative(got[:, 0], want[:, 0]) < 0.05


def test_a_periodic_eddy_current_leaves_no_moment():
    seq = sequence(*GRE)
    rep = repetition(seq, 1.5, (0.0, 0.0, 0.0))
    wave = Waveform(seq, rep, (0.0, 0.0, 0.0))
    times = np.linspace(0.0, rep.tr_s, 50)
    for tau in (1e-4, 1e-3, 0.1):
        more = np.abs(wave.eddy([(0.01, tau)], times))
        assert more.max() > 0.01 and more[:, -1].max() < 1e-6 * more.max()


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(("tr_ms", "n"), [(3.4, 48), (3.4, 64), (3.4, 128), (5.0, 112)])
def test_lines_may_differ_in_the_shape_of_their_gradients(device, tr_ms, n):
    """Large phase encodings have longer ramps and small ones a plateau. A few cells weigh every line alike."""
    text = write_sequence(
        "balanced_ssfp", matrix=(n, n), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=tr_ms, dwell_us=4.0,
        pulse_ms=0.6, flip_deg=50.0, dummies=80,
    )  # fmt: skip
    seq = read_pulseq(text.encode())
    whole = Waveform(seq, repetition(seq, 1.5, (0.0, 0.0, 0.0)), (0.0, 0.0, 0.0)).whole
    ky = np.abs(np.arange(n) - n // 2)[:, None] / (n // 2)
    lobes = np.abs(np.abs(whole[..., 1]) - ky * np.abs(whole[0, :, 1]))
    assert lobes.max() > 5e-3 * np.abs(whole).max()
    if device == "cpu" and n > 48:
        return  # minutes on the CPU
    spec = PatientSpec("heart", "healthy", 3)
    maps = short(render_patient(spec, matrix=n, fov_mm=FOV, field_t=1.5, device=device), t2=10.0)
    cells = torch.randperm(maps.pd.numel(), generator=torch.Generator().manual_seed(1))[:40]
    few = torch.zeros(maps.pd.numel())
    few[cells] = 1.0
    maps = replace(maps, pd=few.reshape(maps.pd.shape).to(device))
    bent = ScannerCondition(1.5, 1, coil_seed=3, snr0=50.0, concomitant=True)
    want, plain = (
        play(seq, maps, v, matrix=(n, n), noise_seed=None).signal.unflatten(1, (n, n)).cpu()
        for v in (bent, replace(bent, concomitant=False))
    )
    got = play_running(seq, [maps], bent, matrix=(n, n)).signal[0].cpu()
    off = ((got - want).abs().square().sum((0, 2)) / want.abs().square().sum((0, 2))).sqrt()
    assert float(off.max()) < 1e-4 < 0.01 < relative(want, plain)


def test_a_start_with_bent_fields_is_refused():
    with pytest.raises(ValueError, match="start_up"):
        run(sequence(*GRE), heart(), replace(SCANNER, concomitant=True),
            start=(np.zeros(4, int), np.arange(4)))  # fmt: skip


def test_states_played_together_are_those_played_alone_and_dummies_do_not_matter():
    maps = render_phases(
        PatientSpec("heart", "healthy", 3), [(0.0, 0.0), (0.5, 0.4), (0.0, 1.0)],
        matrix=N, fov_mm=FOV, field_t=1.5,
    )  # fmt: skip
    seq = sequence(*SSFP)
    together = play_running(seq, maps, SCANNER, matrix=(N, N)).signal
    for one, own in zip(maps, together, strict=True):
        assert relative(run(seq, one).signal[0], own) < 1e-6
    assert relative(run(sequence(*SSFP, dummies=0), maps[0]).signal[0], together[0]) < 1e-6
    # And they are far from what a scan of 20 dummies gives, the reason for all this.
    early = play_states(seq, maps, SCANNER, matrix=(N, N)).signal.unflatten(2, (N, N))
    assert relative(early, together) > 0.3


def test_the_fixed_point_repeats_itself():
    """One more repetition of the matrix of rotation and relaxation leaves it where it is."""
    t1, t2 = (torch.tensor(v, dtype=torch.float64) for v in ([1.0, 1.5, 0.3], [0.045, 0.24, 0.08]))
    flip, turns, tr = torch.tensor(0.9, dtype=torch.float64), torch.tensor([0.5, 0.31, 0.02]), 0.004
    m = balanced(t1, t2, flip, turns.double(), tr)
    # Mz from the pulse: x' = x c + z s with x', and z = the relaxed one.
    before = m * torch.exp(-tr / t2 - 2j * np.pi * turns.double())
    z = (m.real - before.real * torch.cos(flip)) / torch.sin(flip)
    after = z * torch.cos(flip) - before.real * torch.sin(flip)
    torch.testing.assert_close(1 + (after - 1) * torch.exp(-tr / t1), z)
    torch.testing.assert_close(before.imag, m.imag)


def test_without_a_step_of_phase_the_coherences_sum_to_the_closed_form():
    rep = repetition(sequence(*SSFP), 1.5, (0.0, 0.0, 0.0))
    t1, t2 = torch.tensor([1.0], dtype=torch.float64), torch.tensor([0.06], dtype=torch.float64)
    orders, amps = coherences(rep, t1, t2, torch.tensor([0.8], dtype=torch.float64))
    turns = 0.137
    total = (amps[:, 0] * torch.exp(-2j * np.pi * orders * turns)).sum()
    want = balanced(t1, t2, torch.tensor(0.8), torch.tensor(turns), rep.tr_s)[0]
    assert abs(total - want) < 1e-4 * abs(want)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"errors": ScannerErrors(motion=Motion(np.ones((N + 20, 3)), np.zeros((N + 20, 3))))},
         "motion"),
        ({"field_t": 3.0}, "field_t"),
        ({"errors": ScannerErrors(eddy=((0.01, 1.0),))}, "stepped"),
    ],
)  # fmt: skip
def test_what_it_does_not_have_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        run(
            sequence(*(SSFP if message == "stepped" else GRE)),
            heart(),
            replace(SCANNER, **change),
        )


def test_the_concomitant_phase_is_summed_in_blocks_of_a_bounded_size(monkeypatch):
    seq, maps = sequence(*SSFP), heart()
    whole = run(seq, maps, replace(SCANNER, concomitant=True)).signal
    sizes = []

    def watched(g, r, *rest):
        sizes.append(g[..., 0].numel() * r.shape[-1])
        return concomitant_hz(g, r, *rest)

    monkeypatch.setattr(repetition_errors, "_VALUES", 1 << 18)
    monkeypatch.setattr(repetition_errors, "concomitant_hz", watched)
    assert relative(run(seq, maps, replace(SCANNER, concomitant=True)).signal, whole) < 1e-6
    assert len(sizes) > 10 and max(sizes) <= 1 << 18


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_balanced_scan_at_low_field_with_b0_across_is_refused(axis):
    """Its lines remember the concomitant phase of those before."""
    maps, across = heart(), replace(SCANNER, concomitant=True, b0_axis=axis)
    for field in (0.064, 0.3):
        with pytest.raises(ValueError, match=f"at {field} T with B0 across the bore"):
            run(sequence(*SSFP), replace(maps, field_t=field), replace(across, field_t=field))
    run(sequence(*SSFP), replace(maps, field_t=0.55), replace(across, field_t=0.55))
    run(sequence(*GRE), replace(maps, field_t=0.3), replace(across, field_t=0.3))
    along = replace(across, field_t=0.3, b0_axis="z")
    run(sequence(*SSFP), replace(maps, field_t=0.3), along, offset_mm=20.0)
    with pytest.raises(ValueError, match="with the slice -50 mm off the isocentre"):
        run(sequence(*SSFP), replace(maps, field_t=0.3), along, offset_mm=-50.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_errors_of_the_scanner_take_a_bounded_memory():
    """8.3 GiB at this size when the phase of every line and cell is summed at once."""
    n, shape = 128, {"fov_mm": (FOV, FOV), "slice_mm": 8.0, "dummies": 2}
    seq = read_pulseq(write_sequence(SSFP[0], matrix=(n, n), **shape, **SSFP[1]).encode())
    maps = render_patient(
        PatientSpec("heart", "healthy", 3), matrix=n, fov_mm=FOV, field_t=1.5, device="cuda"
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    errors = ScannerErrors(gradient_nonlinearity=BENT)
    scanner = replace(SCANNER, n_coils=8, concomitant=True, errors=errors)
    play_running(seq, [maps], scanner, matrix=(n, n))
    assert torch.cuda.max_memory_allocated() - before < 1.5 * 2**30


@pytest.mark.parametrize("device", devices())
def test_the_kinds_of_matter_are_solved_in_blocks(device, monkeypatch):
    """Maps of the flip angle make a kind of every cell; blocks and kept orders change nothing."""
    from spectramr_io import scanner_steady

    seq = read_pulseq(write_sequence("gradient_echo", matrix=(32, 32), fov_mm=(200.0, 200.0),
                                     slice_mm=5.0, tr_ms=9.0, te_ms=3.0, flip_deg=15.0).encode())  # fmt: skip
    rep = repetition(seq, 1.5, (0.0, 0.0, 0.0))
    t1 = torch.linspace(0.3, 1.5, 50, dtype=torch.float64, device=device)
    kinds = t1, t1 / 10, t1 / 5
    orders, whole = scanner_steady.coherences(rep, *kinds)
    monkeypatch.setattr(scanner_steady, "_BYTES", 1 << 22)
    few, some = scanner_steady.coherences(rep, *kinds, lambda order: abs(order) < 3)
    assert sorted(few.tolist()) == [-2, -1, 0, 1, 2] and len(orders) > 100
    want = whole[[orders.tolist().index(v) for v in few.tolist()]]
    assert float((some - want).abs().max()) < 1e-12
