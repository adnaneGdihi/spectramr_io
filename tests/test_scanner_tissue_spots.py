"""A play by tissue where a few cells see an unusual field: it is that of the cells, or refused.
SIMULATED data."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import cells
from _sequence_helpers import CRUSH, PULSE, RAMP, Builder
from spectramr_io import scanner_tissue_fit as fit
from spectramr_io import scanner_tissue_sum as total
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_tissue_check import CHECKED
from spectramr_io.scanner_twin import play
from spectramr_io.sequence_library import write_sequence
from test_scanner_tissue import DEVICES, echo_lines, head, moved, patient, put

FAMILIES = {
    "echo_planar": {"te_ms": 40.0},
    "balanced_ssfp": {"tr_ms": 6.0, "flip_deg": 50.0, "dummies": 10},
    "gradient_echo": {"tr_ms": 30.0, "te_ms": 5.0, "flip_deg": 40.0, "dummies": 12},
    "fast_spin_echo": {
        "tr_ms": 2000.0, "te_ms": 40.0, "echo_train": 4, "echo_spacing_ms": 10.0, "dummies": 1,
    },
    "inversion_recovery": {"tr_ms": 1500.0, "te_ms": 20.0, "ti_ms": 400.0, "dummies": 1},
}  # fmt: skip


def lines(family, n):
    text = write_sequence(
        family, matrix=(n, n), fov_mm=(224.0, 224.0), slice_mm=5.0, **FAMILIES[family]
    )
    return read_pulseq(text.encode())


def spot(n, x, y, sigma):
    """1 at ``(x, y)`` m, falling off over ``sigma`` cells."""
    far, up = np.meshgrid(cells(n), cells(n), indexing="xy")
    size = sigma * 0.224 / (2 * n)
    out = np.exp(-((far - x) ** 2 + (up - y) ** 2) / (2 * size**2))
    return torch.from_numpy(out.astype(np.float32))


def compared(seq, maps, scanner, n, device="cpu", **more):
    """``(difference over the largest sample, fit_error)``, or ``None`` where it is refused."""
    maps, scanner = put(maps, device), put(scanner, device)
    kw = {"matrix": (n, n), "noise_seed": None} | more
    truth = play(seq, maps, scanner, **kw).signal
    try:
        got = play(seq, maps, scanner, method="tissues", **kw)
    except ValueError as e:
        assert "do not span" in str(e)
        return None
    return float((got.signal - truth).abs().max() / truth.abs().max()), got.fit_error


def hot(n, height, x, y, sigma):
    return dataclasses.replace(head(n), b0_hz=head(n).b0_hz + height * spot(n, x, y, sigma))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "family, n, height, sigma",
    [
        ("echo_planar", 32, 150.0, 1.0),
        ("balanced_ssfp", 32, 150.0, 1.0),
        ("gradient_echo", 64, 600.0, 1.5),
    ],
)
def test_a_hot_spot_of_a_few_cells(device, family, n, height, sigma):
    seq = lines(family, n)
    for x, y in [(0.02, 0.01), (-0.03, 0.02), (0.045, -0.02), (0.03, 0.045)]:
        off, bound = compared(seq, patient(n), hot(n, height, x, y, sigma), n, device)
        assert off < 4e-4 and off < bound + 1e-4 and bound <= CHECKED


@pytest.mark.parametrize("device", DEVICES)
def test_a_few_cells_of_another_chemical_shift(device):
    n = 32
    seq = lines("echo_planar", n)
    for x, y in [(0.02, 0.01), (0.0, -0.05), (0.045, -0.02)]:
        maps = patient(n)
        few = (spot(n, x, y, 1.0) > 0.3) & (maps.pd > 0)
        assert 4 <= int(few.sum()) <= 12
        maps.ppm = torch.where(few, -1.3, maps.ppm)
        off, _ = compared(seq, maps, head(n), n, device)
        assert off < 4e-4


@pytest.mark.parametrize("device", DEVICES)
def test_cells_the_fit_did_not_see_are_found_and_then_fitted(device, monkeypatch):
    """The choice of cells is made blind to the spot: the check must see it all the same."""
    n = 32
    seq, scanner = lines("echo_planar", n), hot(n, 150.0, 0.02, 0.01, 1.0)
    unusual = scanner.b0_hz - head(n).b0_hz > 20.0
    index = torch.nonzero(patient(n).pd.flatten() > 0).flatten()
    seen = (~unusual.flatten()[index]).to(device)
    choice, sizes = fit._choice, fit._SIZES

    def blind(*args):
        rows, samples, picked = choice(*args)
        return rows, samples, picked[seen[picked]]

    monkeypatch.setattr(fit, "_choice", blind)
    monkeypatch.setattr(fit, "_SIZES", sizes[:1])
    assert compared(seq, patient(n), scanner, n, device) is None
    monkeypatch.setattr(fit, "_SIZES", sizes)
    assert compared(seq, patient(n), scanner, n, device)[0] < 4e-4


def late_echo(n, echo, dwell=400, fov=0.224):
    """A spin echo whose static fields refocus at sample ``echo`` of ``n``, not where k is 0."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / fov
    for i in range(n):
        ky = (i - n // 2) / fov
        b.pulse(90.0)
        b.grad(1000, x=half, z=CRUSH)
        b.wait(50 + RAMP + int((echo + 0.5) * dwell) - PULSE)
        b.pulse(180.0, 90.0)
        b.grad(1000, y=ky, z=CRUSH)
        b.read(n, dwell, fov)
        b.grad(1000, y=-ky, z=5 * CRUSH)
        b.wait(250_000)
    return b.sequence()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("echo", [16.5, 26.5])
def test_an_echo_between_two_samples_in_a_few_cells_of_fast_decay(device, echo):
    """The signal of these cells is there for a sample or two only, which the fit and its check have
    to look at."""
    n = 32
    seq, maps, bump = late_echo(n, echo), patient(n), spot(n, 0.02, 0.01, 1.2)
    spread = ((5.0 + 1500.0 * bump) * (maps.pd > 0)).expand(3, -1, -1).contiguous()
    wide = dataclasses.replace(head(n), b0_spread_hz=spread)
    off, bound = compared(seq, maps, wide, n, device)
    assert off < 2e-4 and off < bound
    short = 1.0 / (1 / 60.0 + bump / 0.3)
    off, bound = compared(seq, maps, head(n), n, device, t2_prime_ms=short.to(device))
    assert off < 2e-4 and off < bound


def searched(seed, count, n, device="cpu"):
    """Random spots: ``[(family, height, sigma, x, y, result of compared)]``."""
    g, out = np.random.default_rng(seed), []
    names = list(FAMILIES)
    plays = {name: lines(name, n) for name in names}
    for i in range(count):
        name = names[i % len(names)]
        height = float(g.choice([-1, 1]) * np.exp(g.uniform(np.log(30), np.log(800))))
        sigma, r, turn = g.uniform(0.4, 4.0), 0.08 * np.sqrt(g.uniform()), g.uniform(0, 2 * np.pi)
        at = (float(r * np.cos(turn)), float(r * np.sin(turn)), float(sigma))
        out.append(
            (name, height, *at, compared(plays[name], patient(n), hot(n, height, *at), n, device))
        )
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_no_random_spot_is_accepted_beyond_the_limit(device):
    tried = searched(0, 30, 16, device)
    served = [t[-1] for t in tried if t[-1] is not None]
    assert len(served) >= 25
    assert max(off for off, _ in served) < CHECKED


@pytest.mark.parametrize("device", DEVICES)
def test_the_parts_of_a_long_play_are_held_against_one_largest_sample(device, monkeypatch):
    n = 16
    seq = echo_lines(n)
    errors = ScannerErrors(gradient_delay_us=(3.0, -2.0, 1.0), motion=moved(seq))
    scanner = dataclasses.replace(head(n), errors=errors)
    whole = compared(seq, patient(n), scanner, n, device)
    monkeypatch.setattr(total, "_TOGETHER", 64)
    off, bound = compared(seq, patient(n), scanner, n, device)
    # Against the samples of its own part a weak part would be off by far more.
    assert off < 2e-4 and bound < 5 * whole[1] + 1e-4


def test_what_the_play_reports_and_what_it_does_not_read():
    n = 16
    seq = lines("gradient_echo", n)
    kw = {"matrix": (n, n), "noise_seed": None}
    got = play(seq, patient(n), head(n), method="tissues", **kw)
    assert got.merged == 0.0 and 0.0 < got.fit_error <= CHECKED
    whole = play(seq, patient(n), head(n), **kw)
    assert whole.merged is None and whole.fit_error is None
    late = ScannerErrors(eddy=((0.004, 10.0),), eddy_merge_per_m=1.0)
    with pytest.raises(ValueError, match="play by tissue: eddy_merge_per_m=1.0 .* method='cells'"):
        play(seq, patient(n), dataclasses.replace(head(n), errors=late), method="tissues", **kw)


def test_a_slice_profile_with_eddy_currents_is_refused_like_the_rest():
    n = 16
    errors = ScannerErrors(eddy=((0.004, 10.0),), slice_profile="bloch")
    scanner = dataclasses.replace(head(n), errors=errors)
    with pytest.raises(ValueError, match="play by tissue: a slice profile .* use method='cells'"):
        play(
            lines("gradient_echo", n), patient(n), scanner, matrix=(n, n), noise_seed=None,
            method="tissues",
        )  # fmt: skip
