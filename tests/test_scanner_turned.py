"""A played scan of an object that turns while older coherences live: what a cell returns depends on
the moment in the object's frame. Against spins on fine points (Bloch, no coherences), and the two
methods against each other. SIMULATED data."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import FOV, HEAD, cells
from _fine_spins import signal
from _sequence_helpers import RAMP, Builder
from _twin_helpers import uniform_maps
from spectramr_io import sequence_entries
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations, rotation
from spectramr_io.scanner_twin import play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import write_sequence

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
METHODS = ["cells", "tissues"]
N, NZ, LAYER = 16, 4, 10.0
TURNED = (  # the axis, degrees, the stored moment, the moment read out in the object's frame
    ((1, 0, 0), 30.0, (0.0, 16.0, 90.0), (0.0, 0.0, 0.0)),
    ((1, 0, 0), 30.0, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0)),
    ((0, 1, 0), 30.0, (0.0, 0.0, 100.0), (4.0, 0.0, 20.0)),
    ((0, 1, 0), 3.0, (16.0, 0.0, 130.0), (0.0, 4.0, 60.0)),
    ((0, 0, 1), 30.0, (16.0, 0.0, 0.0), (0.0, 4.0, 0.0)),
)


def moving(n_excitations, turn, first, shift=(0.0, 0.0, 0.0), **kw):
    """Turned by ``turn`` degrees about x, y, z and shifted from excitation ``first`` on."""
    r, d = np.zeros((2, n_excitations, 3))
    r[first:], d[first:] = turn, shift
    return dataclasses.replace(HEAD, errors=ScannerErrors(motion=Motion(d, r)), **kw)


def stimulated(stored, after):
    """90, ``stored``, 90, a wait far longer than T2, 90, ``after`` at sample ``N // 2``: a readout sees
    what was stored along z and nothing else. Moments in cycles/m along x, y, z."""
    b, half = Builder(), (N / 2 + 0.5 + RAMP / 20 / 2) / FOV
    b.pulse(90.0, use="e")
    b.grad(3000, *(float(v) for v in stored))
    b.pulse(90.0, use="e")
    b.wait(400_000)
    b.pulse(90.0, use="e")
    b.grad(3000, float(after[0]) - half, float(after[1]), float(after[2]))
    b.read(N, 20, FOV)
    return b.sequence()


def block(device="cpu"):
    """``NZ`` layers, one of them with a rectangle of cells of one tissue, and the cells' centres."""
    empty = uniform_maps(N, N, t1=1e6, t2=20.0, pd=0.0, adc=0.0, slice_mm=LAYER)
    full = dataclasses.replace(empty, pd=empty.pd.clone())
    full.pd[10:18, 12:22] = 1.0
    layers = [full if i == 1 else empty for i in range(NZ)]
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm")
    layers = [
        dataclasses.replace(m, **{n: getattr(m, n).to(device) for n in names}) for m in layers
    ]
    y, x = np.meshgrid(cells(N)[10:18], cells(N)[12:22], indexing="ij")
    return layers, np.stack(
        [x.ravel(), y.ravel(), np.full(x.size, (1 - NZ // 2) * LAYER * 1e-3)], 1
    )


def through(points, layer_m, count=24):
    """Every point as ``count`` Gauss-Legendre points across its layer, and their weights."""
    at, weight = np.polynomial.legendre.leggauss(count)
    out = np.repeat(points, count, 0)
    out[:, 2] += np.tile(at, len(points)) * layer_m / 2
    return out, np.tile(weight / 2, len(points))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("axis", "deg", "stored", "asked"), TURNED)
def test_a_stored_coherence_is_seen_as_the_turned_cell_holds_it(
    axis, deg, stored, asked, method, device
):
    turn = np.array(axis) * deg
    seq = stimulated(stored, rotation(turn) @ (np.array(stored) + asked))
    layers, centres = block(device)
    scanner = moving(3, turn, 2)
    got = play_volume(
        seq, layers, scanner, matrix=(NZ, N, N), slab_mm=NZ * LAYER, noise_seed=None, method=method
    ).signal[0].cpu().numpy()[-N:]  # fmt: skip
    points, weights = through(centres, LAYER * 1e-3)
    still = (np.eye(3), np.zeros(3))
    poses, of = [still, (rotation(turn), np.zeros(3))], [0, 0, 1]
    want = signal(seq, 3.0, points, weights, 1e3, 0.02, poses, of)[-1] / (4 * N * np.sqrt(NZ))
    inside = np.abs(want).max() / (len(centres) / (4 * N * np.sqrt(NZ)))
    assert inside > 0.1  # of the object's magnetisation: there is something to see
    np.testing.assert_allclose(got, want, rtol=0, atol=3e-4 * np.abs(want).max())


@pytest.mark.parametrize("method", METHODS)
def test_a_coherence_comes_back_from_beyond_the_band_with_the_object(method):
    # Stored at 100/m along x, where the cells resolve 71/m, and turned by 90 degrees: the moment that
    # undoes it lies along y, so as written the coherence ends beyond the band.
    seq = stimulated((100.0, 0.0, 0.0), (0.0, 100.0, 0.0))
    layers, centres = block()
    got = play_volume(
        seq, layers, moving(3, (0.0, 0.0, 90.0), 2), matrix=(NZ, N, N), slab_mm=NZ * LAYER,
        noise_seed=None, method=method,
    ).signal[0].numpy()[-N:]  # fmt: skip
    whole = len(centres) / (4 * N * np.sqrt(NZ))
    # Half of the magnetisation is stored, half of that comes back; T2 decay from pulse to sample.
    t = 1e-6 * (50 + 3000 + RAMP + (N // 2 + 0.5) * 20)
    want = 0.5 * np.exp(-t / 0.02) * np.exp(-3.1e-3 / 0.02)
    assert abs(got[N // 2]) / whole == pytest.approx(want, rel=2e-3)


def sharp(n, device):
    """Four tissues in an ellipse with sharp edges, at two cells per pixel."""
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    r = torch.from_numpy(np.hypot(x / 0.075, y / 0.09))
    kind = (r < 0.95).long() + (r < 0.85) + (r < 0.65) + (r < 0.25)
    of = lambda *v: torch.tensor(v, dtype=torch.float32)[kind].to(device)  # noqa: E731
    maps = uniform_maps(n, n)
    maps.pd = of(0.0, 0.9, 0.8, 0.7, 1.0)
    maps.t1_ms, maps.t2_ms = of(1, 380, 1300, 850, 4000), of(1, 60, 90, 70, 2000)
    maps.ppm = of(0.0, -3.4, 0.0, 0.0, 0.0)
    maps.adc = of(0.0, 0.1e-3, 0.8e-3, 0.7e-3, 3.0e-3)
    return maps


def spoiled(n, partitions, slab_mm, **kw):
    return read_pulseq(write_sequence(
        "gradient_echo", matrix=(n, n), fov_mm=(224.0, 224.0), slice_mm=slab_mm, te_ms=5.0,
        **({"partitions": partitions} if partitions > 1 else {}), **kw,
    ).encode())  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("deg", [1.0, 3.0, 12.0, 30.0])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_methods_agree_on_a_sharp_object_that_turns_at_a_short_repetition_time(
    axis, deg, device
):
    n, slab = 8, 40.0
    seq = spoiled(n, NZ, slab, tr_ms=30.0, flip_deg=20.0, dummies=8)
    layers = [dataclasses.replace(sharp(n, device), slice_mm=slab / NZ)] * NZ
    count = excitations(seq)
    scanner = moving(count, np.eye(3)[axis] * deg, count // 2, n_coils=2, coil_seed=1)
    a, b = (
        play_volume(
            seq, layers, scanner, matrix=(NZ, n, n), slab_mm=slab, noise_seed=None, method=m
        ).signal
        for m in METHODS
    )
    assert float((a - b).abs().max() / a.abs().max()) < 3e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rf_spoil", [0.0, 117.0])
def test_the_methods_agree_on_a_slice_turned_in_its_plane(rf_spoil, device):
    n = 16
    seq = spoiled(n, 1, 5.0, tr_ms=30.0, flip_deg=40.0, dummies=12, rf_spoil_deg=rf_spoil)
    count = excitations(seq)
    scanner = moving(count, (0.0, 0.0, 30.0), count // 2, n_coils=2, coil_seed=1)
    a, b = (
        play(seq, sharp(n, device), scanner, matrix=(n, n), noise_seed=None, method=m).signal
        for m in METHODS
    )
    assert float((a - b).abs().max() / a.abs().max()) < 3e-4


def test_a_smooth_object_that_nods_matches_fine_spins():
    """Every coherence of a short gradient echo at once: the object holds nothing beyond the band, so
    points between the cells' centres are not needed in plane."""
    n, nz, slab, s = 8, 2, 24.0, 0.021
    seq = spoiled(n, nz, slab, tr_ms=30.0, flip_deg=30.0, dummies=4)
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    maps = uniform_maps(n, n, t1=600.0, t2=100.0, adc=0.0, slice_mm=slab / nz)
    maps.pd = torch.from_numpy(np.exp(-(x**2 + y**2) / (2 * s**2)).astype(np.float32))
    count = excitations(seq)
    turn, shift = (6.0, -4.0, 9.0), (1.0, 2.0, 0.5)
    fine = cells(n, 12)
    y, x = np.meshgrid(fine, fine, indexing="ij")
    flat = np.exp(-(x**2 + y**2) / (2 * s**2)).ravel() / 36
    points, weights = [], []
    for i in range(nz):
        z = np.full(x.size, (i - nz // 2) * slab / nz * 1e-3)
        p, w = through(np.stack([x.ravel(), y.ravel(), z], 1), slab / nz * 1e-3)
        points.append(p)
        weights.append(w * np.repeat(flat, 24))
    poses = [(np.eye(3), np.zeros(3)), (rotation(np.array(turn)), np.array(shift) * 1e-3)]
    of = [int(i >= count // 2) for i in range(count)]
    want = signal(
        seq, 3.0, np.concatenate(points), np.concatenate(weights), 0.6, 0.1, poses, of
    ).ravel() / (4 * n * np.sqrt(nz))  # fmt: skip
    for method in METHODS:
        got = play_volume(
            seq, [maps] * nz, moving(count, turn, count // 2, shift), matrix=(nz, n, n), slab_mm=slab,
            noise_seed=None, method=method, min_amplitude=1e-6,
        ).signal[0].numpy()  # fmt: skip
        assert np.abs(got - want).max() < 3e-5 * np.abs(want).max(), method


def echoes(tr=8.0):
    """An unspoiled gradient echo of short TR, whose coherences outlive many turns."""
    text = write_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(224.0, 224.0), slice_mm=5.0, tr_ms=tr, te_ms=4.0,
        flip_deg=60.0, dummies=30, rf_spoil_deg=0.0,
    )  # fmt: skip
    return read_pulseq(text.encode())


@pytest.mark.parametrize("device", DEVICES)
def test_a_turning_play_reports_what_merged_ways_and_unseen_coherences_leave(device):
    seq = echoes()
    count = excitations(seq)
    maps = uniform_maps(N, N, t1=1000.0, t2=100.0, pd=1.0, adc=0.0)
    maps = dataclasses.replace(
        maps, **{n: getattr(maps, n).to(device) for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    )
    run = lambda least, **turn: play(  # noqa: E731
        seq, maps, moving(count, **turn), matrix=(N, N), noise_seed=None, min_amplitude=least
    )
    turn = {"turn": (0.0, 0.0, 20.0), "first": count // 2}
    coarse, fine = run(1e-3, **turn), run(1e-7, **turn)
    assert 0.0 < coarse.merged <= 5e-4 and 0.0 < coarse.dropped <= 1e-3
    assert fine.merged <= 1e-6 and fine.dropped <= 1e-7
    # Many of them add up in a sample: neither is a bound on the play.
    off = float((coarse.signal - fine.signal).abs().max() / fine.signal.abs().max())
    assert max(coarse.merged, coarse.dropped) < off < 5e-3
    shifted = run(1e-3, turn=(0.0, 0.0, 0.0), first=count // 2, shift=(3.0, 0.0, 0.0))
    assert shifted.merged is None


def test_a_play_without_room_for_its_amplitudes_says_so():
    said = pytest.raises(
        ValueError, match="9651 states of 16384 cells need 7.1 GiB .* min_amplitude"
    )
    with said, sequence_entries._room_for({"held": 9651}, 16384, 2):
        raise torch.cuda.OutOfMemoryError("out of memory")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_play_larger_than_the_device_is_refused_by_name():
    seq = echoes()
    count = excitations(seq)
    maps = uniform_maps(4 * N, 4 * N, t1=1000.0, t2=100.0, pd=1.0, adc=0.0)
    maps = dataclasses.replace(
        maps, **{n: getattr(maps, n).cuda() for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    )
    scanner = moving(count, (0.0, 0.0, 20.0), count // 2)
    play(seq, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-2)
    torch.cuda.empty_cache()
    room = (torch.cuda.memory_reserved() + 32 * 2**20) / torch.cuda.get_device_properties(
        0
    ).total_memory
    torch.cuda.set_per_process_memory_fraction(room)
    try:
        with pytest.raises(ValueError, match="states of 16384 cells need .* raise min_amplitude"):
            play(seq, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-7)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
