"""The status record of a device that two streams report to. The consumer's stream may be far
behind the prefetcher's, so a clear queued on one must not reach what the other folded."""

from __future__ import annotations

import contextlib
import threading
import warnings

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
RESCALE = {"percentiles": (0.5, 99.5), "out_min_max": (0, 1), "in_min_max": None, "masked": False}


def _constant(name="flat"):
    """Folds a warning: the host rescales no constant image."""
    from spectramr_io import gpu_stage

    x = torch.full((1, 1, 6, 5, 4), 0.25, device="cuda")
    return gpu_stage.stage("RescaleIntensity", {"input": x, "file_id": [name]}, RESCALE)


def _bad(name="bad"):
    """Folds an error: a z-score of a constant image."""
    from spectramr_io import gpu_stage

    x = torch.full((1, 1, 6, 5, 4), 0.25, device="cuda")
    opts = {"masked": False, "zero_std": "refuse"}
    return gpu_stage.stage("ZNormalization", {"input": x, "file_id": [name]}, opts)


def _backlog():
    """About a second of work on the current stream."""
    a = torch.randn(4096, 4096, device="cuda")
    for _ in range(60):
        a = a @ a * 1e-4
    return a


@pytest.fixture(autouse=True)
def _clean():
    torch.cuda.synchronize()
    with warnings.catch_warnings(), contextlib.suppress(ValueError):
        warnings.simplefilter("ignore")
        gpu.check()
    yield
    torch.cuda.synchronize()


def test_a_late_clear_does_not_erase_the_other_streams_error():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _constant()
    side.synchronize()
    held = _backlog()
    with pytest.warns(RuntimeWarning, match="not possible"):
        gpu.check()
    assert not torch.cuda.current_stream().query(), "the consumer must still be behind"
    with torch.cuda.stream(side):
        _bad()
    side.synchronize()
    del held
    torch.cuda.synchronize()
    with torch.cuda.stream(side):  # the next copy is what a poll reads
        _constant("again")
    with pytest.raises(ValueError, match="bad"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpu.check()


def test_a_warning_already_shown_is_not_shown_again():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _constant()
    side.synchronize()
    held = _backlog()
    with pytest.warns(RuntimeWarning):
        gpu.check()
    from spectramr_io import gpu_stage

    with torch.cuda.stream(side):
        x = torch.rand((1, 1, 6, 5, 4), device="cuda")
        gpu_stage.stage("RescaleIntensity", {"input": x, "file_id": ["fine"]}, RESCALE)
    side.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gpu.check()
    del held


def test_a_result_checked_elsewhere_is_forgotten_on_its_own_stream():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        first = _bad("first")
    side.synchronize()
    held = _backlog()
    with pytest.raises(ValueError, match="first"):
        first.check()
    with torch.cuda.stream(side):
        _bad("second")
    side.synchronize()
    with pytest.raises(ValueError, match="second"):
        gpu.check()
    del held


def test_errors_of_two_streams_are_raised_together_in_call_order():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _bad("one")
    _bad("two")
    with pytest.raises(ValueError, match="one.*two"):
        gpu.check()
    gpu.check()


def _on_a_thread(stream, work):
    """``work`` on a thread of its own, as a background prefetcher issues it."""

    def run():
        with torch.cuda.stream(stream):
            work()
        stream.synchronize()

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_an_error_folded_while_a_warning_is_read_is_kept(monkeypatch):
    from spectramr_io import gpu_status

    side, read, threads = torch.cuda.Stream(), gpu_status._read, []

    def slow(host):
        found = read(host)
        if found is not None and not threads:
            threads.append(_on_a_thread(side, lambda: _bad("next")))
            threads[0].join(0.5)  # the fold is queued before the clear; its landing may wait
        return found

    with torch.cuda.stream(side):
        _constant()
    side.synchronize()
    monkeypatch.setattr(gpu_status, "_read", slow)
    with pytest.warns(RuntimeWarning, match="not possible"):
        gpu.check()
    threads[0].join()
    with pytest.raises(ValueError, match="next"):
        gpu.check()


def test_no_error_of_a_background_thread_is_lost_to_a_polling_check():
    side, seen, raised = torch.cuda.Stream(), [], threading.Event()

    def work():
        for i in range(150):
            _constant(f"w{i}")
            _bad(f"e{i}")
            assert raised.wait(20), f"the error of call {i} was lost"
            raised.clear()

    failures = []

    def guarded():
        try:
            work()
        except AssertionError as exc:
            failures.append(exc)

    thread = _on_a_thread(side, guarded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while thread.is_alive():
            try:
                gpu.check(block=False)
            except ValueError as exc:
                seen.append(str(exc))
                raised.set()
    assert not failures
    assert [f"e{i}" in text for i, text in enumerate(seen)] == [True] * 150


def test_two_threads_never_share_a_call_id():
    from spectramr_io import gpu_status

    ids: list[int] = []

    def work():
        ids.extend(gpu_status.reserve("a/b", (), "cuda")[2] for _ in range(4000))

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(ids)) == len(ids) == 32000
