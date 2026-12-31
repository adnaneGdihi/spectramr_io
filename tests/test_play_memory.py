"""A play whose amplitudes do not fit, or may not take all the room, goes through the cells in shares. SIMULATED data."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from _error_problems import blob_maps, relative
from spectramr_io import gpu, play_memory, sequence_entries
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence

HAVE_CUDA = torch.cuda.is_available() and gpu.available()
needs_cuda = pytest.mark.skipif(not HAVE_CUDA, reason="needs a CUDA device")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]
N = 32
SEQ = parsed_sequence(
    "gradient_echo", matrix=(N, N), fov_mm=(224.0, 224.0), slice_mm=5.0, dwell_us=20.0,
    tr_ms=8.0, te_ms=4.0, flip_deg=20.0,
)  # fmt: skip


def problem(device, *, turns, size=N):
    maps = blob_maps(size, t1=1000.0, t2=100.0)
    maps.t1_ms = maps.t1_ms + 50.0 * (torch.arange(2 * size) // 8)  # more tissues than one
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    count = excitations(SEQ)
    still = [(0.0, 0.0, 0.0)] * count
    turned = [(0.0, 0.0, 12.0 * (i >= count // 2)) for i in range(count)]
    errors = ScannerErrors(motion=Motion(still, turned)) if turns else None
    return maps, ScannerCondition(3.0, 2, coil_seed=1, errors=errors)


def samples(device, **kw):
    maps, scanner = problem(device, **kw)
    return play(
        SEQ, maps, scanner, matrix=(N, N), noise_seed=5, min_amplitude=1e-2, method="cells"
    ).signal


@needs_cuda
@pytest.mark.parametrize("turns", [True, False])
def test_shares_change_the_samples_by_rounding_only(turns, monkeypatch):
    calls, entry = [], play_memory.shares

    def seen(at, same, held, layers, work, allocate):
        # The workspace as if it were that of the largest share, so that the limit bounds the amplitudes alone.
        space = max(work(n) for n in range(1, len(at) + 1, 64))
        out = entry(at, same, held, layers, lambda _: space, allocate)
        followed = len(at) if same is None else len(same[0])
        calls.append((len(out[0]), followed, 24 * held * (layers + 1), space))
        return out

    monkeypatch.setattr(sequence_entries, "shares", seen)
    monkeypatch.setattr(play_memory, "_LEAST", 1)
    whole = samples("cuda", turns=turns)
    count, followed, each, space = calls.pop()
    assert count == 1 and followed > 3
    limit = space + (each + 64) * (followed // 3)
    with play_memory.play_memory(limit / 2**30):
        some = samples("cuda", turns=turns)
    assert calls[0][0] >= 3
    assert relative(some.cpu(), whole.cpu()) < 1e-6


def test_a_limit_on_the_cpu_takes_threads_away_and_no_bits(monkeypatch):
    used, entry = [], play_memory.threads_within
    monkeypatch.setattr(
        sequence_entries, "threads_within", lambda *a: used.append((a, entry(*a))) or used[-1][1]
    )
    whole = samples("cpu", turns=True)
    (held, width, height, size, _), unlimited = used.pop()
    assert unlimited is None and width * height == 4096
    # The sums of two blocks, and the amplitudes of one.
    limit = 8 * size * 2 + 48 * held * 2048
    with play_memory.play_memory((limit + 1) / 2**30):
        assert torch.equal(samples("cpu", turns=True), whole)
    assert used[0][1] == 1


@pytest.mark.parametrize("device", DEVICES)
def test_a_limit_below_the_smallest_share_is_refused(device):
    with (
        play_memory.play_memory(1e-4),
        pytest.raises(ValueError, match="play_memory allows; raise min_amplitude"),
    ):
        samples(device, turns=True)


def test_the_limit_ends_with_its_block():
    with pytest.raises(RuntimeError), play_memory.play_memory(1.0):
        assert play_memory._LIMIT.get() == 2**30
        raise RuntimeError
    assert play_memory._LIMIT.get() is None


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "1"])
def test_only_a_positive_size_is_a_limit(bad):
    with pytest.raises(ValueError, match="positive"), play_memory.play_memory(bad):
        pass


@pytest.mark.parametrize("most", [1, 3, 7])
def test_cells_of_one_tissue_stay_together(most):
    at = torch.tensor([4, 5, 8, 9, 11, 20, 21], dtype=torch.int32)
    of = torch.tensor([2, 0, 1, 2, 0, 3, 1], dtype=torch.int32)
    rep = torch.tensor([5, 8, 4, 20], dtype=torch.int32)
    found = {}
    for some, tissue in play_memory._cut(at, (rep, of), most):
        assert tissue is not None
        tissues, index = tissue
        assert len(tissues) <= most and some.dtype == index.dtype == torch.int32
        found.update(zip(some.tolist(), tissues[index.long()].tolist(), strict=True))
    assert found == dict(zip(at.tolist(), rep[of.long()].tolist(), strict=True))


def test_shares_shrink_until_they_fit(monkeypatch):
    at, asked = torch.arange(4096, dtype=torch.int32), []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2**33, 2**34))
    for name in ("memory_reserved", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda _: 0)

    def allocate(cells, space):
        asked.append(cells)
        if cells > 1000:
            raise torch.cuda.OutOfMemoryError("full")
        return space

    parts, space = play_memory.shares(at, None, 100, 1, lambda n: 10 * n, allocate)
    assert asked[0] == 4096 and asked == sorted(asked, reverse=True) and 256 <= asked[-1] <= 1000
    assert torch.equal(torch.cat([p[0] for p in parts]), at) and space == 10 * asked[-1]


@needs_cuda
def test_a_play_that_does_not_fit_whole_fits_in_shares():
    maps, scanner = problem("cuda", turns=True, size=4 * N)
    scanner = dataclasses.replace(scanner, n_coils=1)
    run = lambda: play(  # noqa: E731
        SEQ, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-7, method="cells"
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    whole, most = run().signal, torch.cuda.max_memory_allocated()
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(0.7 * most / total)
    try:
        parts = run().signal
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    assert relative(parts.cpu(), whole.cpu()) < 1e-6
