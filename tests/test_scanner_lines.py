"""The closed form of a volume with scanner errors, rigid motion and concomitant fields against the
sequence engine, one after another and together. SIMULATED data."""

import dataclasses
import functools

import numpy as np
import pytest
import torch
from _error_problems import relative
from _twin_helpers import sequence
from spectramr_io import scanner_lines
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_volume import play_volume
from test_scanner_closed import NZ, SLICE, N, devices, fields, layers, volume_gre

SEQ = volume_gre()
T = excitations(SEQ)
KW = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None, "offset_mm": 3.0}
BEND = GradientNonlinearity(x={"x3-3xy2": 6.0, "xz": 3.0}, y={"xy": -4.0}, z={"z3": 5.0})


def walk():
    g = np.random.default_rng(0)
    return Motion(*(np.cumsum(g.normal(0, s, (T, 3)), 0) for s in (0.3, 0.2)))


def step():
    shift, turn = np.zeros((2, T, 3))
    shift[T // 2 :], turn[T // 2 :] = (3.0, -2.0, 4.0), (4.0, 3.0, -6.0)
    return Motion(shift, turn)


ERRORS = {
    "delay": {"gradient_delay_us": (8.0, -5.0, 6.0)},
    "eddy": {"eddy": ((0.02, 30.0), (0.01, 2.0)), "eddy_merge_per_m": 1e-3},
    "step": {"motion": step()},
    "walk": {"motion": walk()},
    "bend": {"gradient_nonlinearity": BEND},
}
EVERY = {k: v for name in ("delay", "step", "bend") for k, v in ERRORS[name].items()}


def scene(device, name, field_t=3.0):
    stack, scanner = layers(device), fields(device)
    for m in stack:
        m.field_t = field_t
    errors = {**ERRORS, "all": EVERY}.get(name)
    return stack, dataclasses.replace(
        scanner, field_t=field_t, concomitant=name in ("concomitant", "all"),
        errors=None if errors is None else ScannerErrors(**errors),
    )  # fmt: skip


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("name", [*ERRORS, "concomitant", "all"])
def test_every_error_is_that_of_the_engine(device, name):
    stack, scanner = scene(device, name, 0.02 if name in ("concomitant", "all") else 3.0)
    # The concomitant phase grows with the square of the distance from the isocentre.
    kw = KW | {"offset_mm": 60.0 if scanner.concomitant else 3.0}
    # A pose per excitation sets every way of a coherence apart: far too many for 1e-6.
    least = 1e-4 if name == "walk" else 1e-6
    want = play_volume(SEQ, stack, scanner, min_amplitude=least, **kw).signal.cpu()
    got = scan_volume(SEQ, stack, scanner, **kw)
    plain = dataclasses.replace(scanner, errors=None, concomitant=False)
    clean = scan_volume(SEQ, stack, plain, **kw).signal.cpu()
    assert relative(clean, want) > 0.01, "the error does nothing here"
    assert relative(got.signal.cpu(), want) < 3e-3
    assert 0 < got.states < 60 and got.dropped < 3e-3


def test_a_scanner_without_errors_takes_the_same_path_bit_for_bit():
    stack, scanner = scene("cpu", "none")
    still = ScannerErrors(motion=Motion(np.zeros((T, 3)), np.zeros((T, 3))))
    want = scan_volume(SEQ, stack, scanner, **KW)
    got = scan_volume(SEQ, stack, dataclasses.replace(scanner, errors=still), **KW)
    assert want.states == got.states == 0
    assert torch.equal(want.signal, got.signal)


def test_both_paths_agree_where_nothing_errs():
    stack, scanner = scene("cpu", "none")
    tiny = ScannerErrors(gradient_delay_us=(1e-9, 0.0, 0.0))
    want = scan_volume(SEQ, stack, scanner, **KW).signal
    got = scan_volume(SEQ, stack, dataclasses.replace(scanner, errors=tiny), **KW)
    assert got.states > 0 and relative(got.signal, want) < 5e-4


@pytest.mark.parametrize("name", ["none", "step"])
def test_some_lines_are_those_of_the_whole_scan(name):
    stack, scanner = scene("cpu", name)
    whole = scan_volume(SEQ, stack, scanner, **KW)
    lines = [40, 35, 41]  # near the centre, where the signal is
    some = scan_volume(SEQ, stack, scanner, lines=lines, **KW)
    want = whole.signal.unflatten(1, (-1, N))[:, lines]
    assert some.samples == [N] * 3 and relative(some.signal.unflatten(1, (-1, N)), want) < 3e-3
    np.testing.assert_array_equal(some.k.reshape(3, N, 3), whole.k.reshape(-1, N, 3)[lines])
    with pytest.raises(ValueError, match="indices"):
        scan_volume(SEQ, stack, scanner, lines=[NZ * N], **KW)
    with pytest.raises(ValueError, match="noise"):
        scan_volume(SEQ, stack, scanner, lines=lines, **(KW | {"noise_seed": 1}))


def test_the_played_trajectory_is_that_of_the_engine():
    stack, scanner = scene("cpu", "all", 0.02)
    from spectramr_io._native import sequence_lines
    from spectramr_io.scanner_twin import play

    still = dataclasses.replace(
        scanner,
        concomitant=False,
        errors=ScannerErrors(**{n: v for n, v in EVERY.items() if n == "gradient_delay_us"}),
        b0_hz=0.0, b1_scale=1.0,
    )  # fmt: skip
    played = play(SEQ, stack[0], still, matrix=(N, N), noise_seed=None)
    row = sequence_lines(SEQ.native, 0.02, [8e-6, -5e-6, 6e-6], [], True)
    np.testing.assert_allclose(row["q"].reshape(-1, 3), played.k_played, atol=1e-6)
    # The nodes carry the moment to the first run of samples.
    before = int(row["before"][5, 0])
    nodes = row["nodes"][5, :before]
    centre = (nodes[:, :1] * nodes[:, 1:]).sum(0)
    t = row["mid_s"][5, 0]
    times = played.t_s.reshape(-1, N)[5]
    want = [np.interp(t, times, row["q"][5, :, a]) for a in range(3)]
    np.testing.assert_allclose(centre, want, atol=1e-2)


def test_a_spin_echo_volume_moves_too():
    echo = sequence(ny=N, nx=N, tr_ms=3000)
    stack, scanner = scene("cpu", "none")
    turn = np.linspace(0.0, 4.0, excitations(echo))[:, None] * [[0.0, 0.0, 1.0]]
    scanner = dataclasses.replace(scanner, errors=ScannerErrors(motion=Motion(turn, turn)))
    kw = {"matrix": (1, N, N), "slab_mm": SLICE, "noise_seed": None}
    want = play_volume(echo, stack[:1], scanner, min_amplitude=1e-6, **kw).signal
    assert relative(scan_volume(echo, stack[:1], scanner, **kw).signal, want) < 3e-3


def test_an_expansion_that_does_not_hold_elsewhere_is_chosen_on_more(monkeypatch):
    asked, plain = [], scanner_lines._expanded

    def poor(factor, cells, more, *, until):
        asked.append(more)
        *chosen, error = plain(factor, cells, more)
        return *chosen, error if more >= until else 1.0

    monkeypatch.setattr(scanner_lines, "_expanded", functools.partial(poor, until=2))
    scan_volume(SEQ, *scene("cpu", "delay"), **KW)
    assert asked == [1, 2]
    monkeypatch.setattr(scanner_lines, "_expanded", functools.partial(poor, until=9))
    with pytest.raises(ValueError, match="away from where it was chosen"):
        scan_volume(SEQ, *scene("cpu", "delay"), **KW)


def test_what_it_cannot_serve_is_refused_by_name(monkeypatch):
    echo = sequence(ny=N, nx=N, tr_ms=3000)
    for name in ("delay", "bend"):
        stack, scanner = scene("cpu", name)
        with pytest.raises(ValueError, match="spin echo"):
            scan_volume(echo, stack[:1], scanner, matrix=(1, N, N), slab_mm=SLICE, noise_seed=None)
    monkeypatch.setattr(scanner_lines, "MAX_TERMS", 2)
    with pytest.raises(ValueError, match="2 transforms leave"):
        scan_volume(SEQ, *scene("cpu", "step"), **KW)
