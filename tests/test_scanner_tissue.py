"""The twin played by tissue against the twin played cell by cell, which the tests of the engine hold
against closed forms. SIMULATED data."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import HEAD, blob_maps, cells, gradient_lines, selective, volume_lines
from spectramr_io import scanner_tissue_check as check
from spectramr_io import scanner_tissue_sum
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import GradientNonlinearity, Motion, ScannerErrors
from spectramr_io.scanner_errors import excitations as count
from spectramr_io.scanner_twin import play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import write_sequence

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 16


def echo_lines(n=N, tr=30.0):
    """A gradient echo of short TR, whose crushers leave a state per repetition."""
    text = write_sequence(
        "gradient_echo", matrix=(n, n), fov_mm=(224.0, 224.0), slice_mm=5.0, tr_ms=tr, te_ms=5.0,
        flip_deg=40.0, dummies=12,
    )  # fmt: skip
    return read_pulseq(text.encode())


def patient(n=N):
    """A head of grey and white matter around fluid, whose long T2 keeps states alive over many
    repetitions, in a rim of fat."""
    maps = blob_maps(n)
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    r = torch.from_numpy(np.hypot(x / 0.075, y / 0.09))
    kind = (r < 0.95).long() + (r < 0.85) + (r < 0.65) + (r < 0.25)
    of = lambda *v: torch.tensor(v, dtype=torch.float32)[kind]  # noqa: E731
    maps.pd = of(0.0, 0.9, 0.8, 0.7, 1.0)
    maps.t1_ms, maps.t2_ms = (
        of(1.0, 380.0, 1300.0, 850.0, 4000.0),
        of(1.0, 60.0, 90.0, 70.0, 2000.0),
    )
    maps.ppm = of(0.0, -3.4, 0.0, 0.0, 0.0)
    return maps


def head(n=N):
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    b0 = 12 * np.cos(30 * x) * np.sin(20 * y)
    return dataclasses.replace(
        HEAD, n_coils=3, coil_seed=2, b0_hz=torch.from_numpy(b0.astype(np.float32))
    )


def moved(seq, *, shift=True, turn=True):
    """The object turns and shifts halfway through the scan, and back near its end."""
    n = count(seq)
    away = (np.arange(n) >= n // 2) & (np.arange(n) < n - n // 8)
    d, r = np.zeros((n, 3)), np.zeros((n, 3))
    d[away, :2], r[away, 2] = (0.4 * shift, -3.0 * shift), 2.0 * turn
    return Motion(d, r)


def put(value, device):
    changes = {k: v.to(device) for k, v in vars(value).items() if isinstance(v, torch.Tensor)}
    return dataclasses.replace(value, **changes)


def off(seq, maps, scanner, device="cpu", *, run=play, n=N, **kw):
    """Largest difference of the two methods over the largest sample."""
    layers = [put(m, device) for m in maps] if isinstance(maps, list) else put(maps, device)
    kw = {"matrix": (n, n), "noise_seed": None, "min_amplitude": 1e-4} | kw
    a = run(seq, layers, put(scanner, device), method="cells", **kw)
    if scanner.errors is not None:  # a setting of the cells
        plain = dataclasses.replace(scanner.errors, eddy_merge_per_m=0.05)
        scanner = dataclasses.replace(scanner, errors=plain)
    b = run(seq, layers, put(scanner, device), method="tissues", **kw)
    assert b.signal.device.type == device and b.signal.shape == a.signal.shape
    np.testing.assert_array_equal(b.k, a.k)
    np.testing.assert_allclose(b.noise_std, a.noise_std)
    return float((b.signal - a.signal).abs().max() / a.signal.abs().max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("motion", [{}, {"turn": False}, {"shift": False}, None])
def test_a_moving_patient_of_long_t2_at_short_tr(device, motion):
    seq = echo_lines()
    errors = ScannerErrors(motion=None if motion is None else moved(seq, **motion))
    scanner = dataclasses.replace(head(), errors=errors)
    # At 1e-4 the cells leave out coherences worth 2.4e-4 of the largest sample.
    assert off(seq, patient(), scanner, device, min_amplitude=2e-5) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_gradient_errors(device):
    seq, fine = (
        echo_lines(tr=60.0),
        1e-3,
    )  # 1/m: moments closer than this are one state for the cells
    late = ScannerErrors(
        gradient_delay_us=(3.0, -2.0, 1.0), motion=moved(seq), eddy_merge_per_m=fine
    )
    assert off(seq, patient(), dataclasses.replace(head(), errors=late), device) < 3e-4
    # The cells play cuts the lagging waveform into straight pieces, this one does not.
    lag = ScannerErrors(eddy=((0.004, 10.0),), eddy_merge_per_m=fine)
    assert off(seq, patient(), dataclasses.replace(head(), errors=lag), device) < 5e-4


@pytest.mark.parametrize("device", DEVICES)
def test_a_slice_profile(device):
    errors = ScannerErrors(slice_profile="bloch")
    assert (
        off(selective(N, 70.0), patient(), dataclasses.replace(head(), errors=errors), device)
        < 1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_spread_of_the_field_in_a_voxel(device):
    seq, maps = echo_lines(tr=60.0), patient()
    spread = torch.full((3, 2 * N, 2 * N), 20.0) * maps.pd
    scanner = dataclasses.replace(head(), b0_spread_hz=spread)
    assert off(seq, maps, scanner, device) < 1e-4
    prime = torch.full_like(maps.pd, 40.0).to(device)
    assert off(seq, maps, head(), device, t2_prime_ms=prime) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_a_volume(device):
    n, nz, slab = 8, 4, 40.0
    seq, stack = volume_lines(nz, n, slab * 1e-3), []
    for i in range(nz):
        maps = blob_maps(n, d=(0.004 * (i - 2), 0.0))
        maps.slice_mm = slab / nz
        stack.append(maps)

    def nodding(n):
        turn = np.zeros((n, 3))
        turn[n // 2 :, 0] = 3.0
        errors = ScannerErrors(gradient_delay_us=(2.0, 0.0, 0.0), motion=Motion(0.5 * turn, turn))
        return dataclasses.replace(HEAD, n_coils=2, coil_seed=1, b0_hz=20.0, errors=errors)

    scanner = nodding(nz * n)
    kw = {"matrix": (nz, n, n), "slab_mm": slab, "run": play_volume}
    assert off(seq, stack, scanner, device, **kw) < 1e-4
    assert off(seq, stack, scanner, device, lines=[1, 9, 20], **kw) < 1e-4
    text = write_sequence(
        "gradient_echo", matrix=(n, n), partitions=nz, fov_mm=(224.0, 224.0), slice_mm=slab,
        tr_ms=30.0, te_ms=5.0, flip_deg=20.0, dummies=8,
    )  # fmt: skip
    # Its spoiler turns many times across a layer.
    assert off(read_pulseq(text.encode()), stack, nodding(nz * n + 8), device, **kw) < 2e-4


@pytest.mark.parametrize("device", DEVICES)
def test_the_noise_is_that_of_the_cells_and_a_play_repeats_bit_for_bit(device):
    n = 8
    seq, maps = echo_lines(n, 60.0), put(patient(n), device)
    scanner = put(dataclasses.replace(head(n), errors=ScannerErrors(motion=moved(seq))), device)

    def run(method, seed):
        return play(seq, maps, scanner, matrix=(n, n), noise_seed=seed, method=method).signal

    noise = [run(m, 7) - run(m, None) for m in ("cells", "tissues")]
    assert float((noise[0] - noise[1]).abs().max() / noise[0].abs().max()) < 1e-4
    assert torch.equal(run("tissues", 7), run("tissues", 7))


def test_chosen_readouts():
    seq = echo_lines(tr=60.0)
    some = [i % 3 == 0 for i in range(N)]
    assert off(seq, patient(), head(), readouts=some) < 1e-4
    got = play(
        seq, patient(), head(), matrix=(N, N), noise_seed=None, readouts=some, method="tissues"
    )
    assert not got.signal.reshape(3, N, N)[:, [not v for v in some]].any()


def test_cells_is_the_default_and_other_names_are_refused():
    seq, maps = gradient_lines(8), blob_maps(8)
    kw = {"matrix": (8, 8), "noise_seed": 3}
    assert torch.equal(
        play(seq, maps, HEAD, **kw).signal, play(seq, maps, HEAD, method="cells", **kw).signal
    )
    with pytest.raises(ValueError, match="method must be one of"):
        play(seq, maps, HEAD, method="fast", **kw)


def test_what_it_does_not_serve_is_refused_by_name(monkeypatch):
    seq, maps = gradient_lines(8), blob_maps(8)

    def run(scanner=HEAD, maps=maps, seq=seq, **errors):
        scanner = dataclasses.replace(scanner, errors=ScannerErrors(**errors) if errors else None)
        return play(seq, maps, scanner, matrix=(8, 8), noise_seed=None, method="tissues")

    with pytest.raises(ValueError, match="concomitant fields"):
        run(dataclasses.replace(HEAD, concomitant=True))
    with pytest.raises(ValueError, match="nonlinear gradients"):
        run(gradient_nonlinearity=GradientNonlinearity(x={"x2-y2": 5.0}))
    many = blob_maps(8)
    many.t1_ms = torch.linspace(300, 3000, 256).reshape(16, 16)
    with pytest.raises(ValueError, match="more than 64"):
        run(maps=many)
    ramp = torch.linspace(0.9, 1.1, 16).expand(16, 16).contiguous()
    turn = np.zeros((8, 3))
    turn[4:, 2] = 5.0
    with pytest.raises(ValueError, match="B1 map"):
        run(dataclasses.replace(HEAD, b1_scale=ramp), motion=Motion(0 * turn, turn))
    monkeypatch.setattr(check, "CHECKED", 0.0)
    with pytest.raises(ValueError, match="a sample may be off by"):
        play(echo_lines(8), patient(8), head(8), matrix=(8, 8), noise_seed=None, method="tissues")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("held", [1, 2 * 3 * 4 * 5, 1 << 20])
def test_the_coherences_of_a_readout_add_up_in_blocks_of_any_size(held, device):
    draw = torch.Generator().manual_seed(0)
    readout = np.repeat([0, 2, 3, 6], [1, 7, 2, 4])
    samples = torch.randn(3, len(readout), 5, dtype=torch.complex64, generator=draw).to(device)
    out = torch.ones(3, 8, 5, dtype=torch.complex64, device=device)
    scanner_tissue_sum._add_up(out, samples, readout, held)
    for i in range(8):
        want = 1.0 + samples[:, torch.from_numpy(readout == i).to(device)].sum(1)
        torch.testing.assert_close(out[:, i], want)


def test_what_is_held_against_the_largest_sample_is_the_error_of_a_whole_readout():
    assert check.accepted(5.0, 1e4, 7) == 5e-4
    with pytest.raises(
        ValueError, match="7 images .* off by 2.0e-03 of the largest, more than 1e-03"
    ):
        check.accepted(20.0, 1e4, 7)
