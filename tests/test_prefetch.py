"""``spectramr_io.prefetch.DevicePrefetcher``: order, errors in order, close on exit, host keys,
and the host batch held until its copy completes."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("spectramr_io")
from spectramr_io import pin_batch
from spectramr_io.prefetch import DevicePrefetcher

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the prefetcher needs CUDA")


@pytest.mark.parametrize("bad", [["a"], "a", {1}, None])
def test_host_keys_must_be_a_set_of_str(bad):
    with pytest.raises(ValueError, match="host_keys"):
        DevicePrefetcher([], "cuda", host_keys=bad)


def test_the_package_exports_the_prefetcher():
    import spectramr_io

    assert spectramr_io.DevicePrefetcher is DevicePrefetcher


@cuda
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("depth", [1, 3])
def test_the_prefetcher_yields_every_batch_in_order_bitwise(depth, background):
    host = [
        pin_batch({"x": torch.full((64, 64), float(i)), "i": torch.tensor(i)}) for i in range(5)
    ]
    got = list(DevicePrefetcher(host, "cuda", depth=depth, background=background))
    assert len(got) == 5
    for i, b in enumerate(got):
        assert b["x"].is_cuda and torch.equal(b["x"].cpu(), host[i]["x"]) and b["i"].item() == i


def test_the_prefetcher_refuses_a_non_cuda_device():
    with pytest.raises(ValueError, match="not CUDA"):
        DevicePrefetcher([], "cpu")


@pytest.mark.parametrize("depth", [0, -1, 1.5, True, "2"])
def test_the_prefetcher_refuses_a_depth_that_is_not_a_positive_int(depth):
    with pytest.raises(ValueError, match="int >= 1"):
        DevicePrefetcher([], "cuda", depth=depth)


def test_the_prefetch_depth_defaults_to_two_and_reads_back():
    assert DevicePrefetcher([], "cuda").depth == 2


class _BoomError(Exception):
    pass


@cuda
@pytest.mark.parametrize("background", [False, True])
def test_a_source_error_is_raised_in_order_after_the_earlier_batches(background):
    pulled = []

    def source():
        for i in range(10):
            pulled.append(i)
            if i == 3:
                raise _BoomError("batch 3")
            yield {"x": torch.full((8,), float(i))}

    got = []
    with pytest.raises(_BoomError):
        for b in DevicePrefetcher(source(), "cuda", depth=2, background=background):
            got.append(b["x"][0].item())
    assert got == [0.0, 1.0, 2.0] and pulled == [0, 1, 2, 3]


@cuda
@pytest.mark.parametrize("background", [False, True])
def test_leaving_the_loop_closes_the_source(background):
    closed = []

    def gen():
        try:
            for i in range(10):
                yield {"x": torch.full((8,), float(i))}
        finally:
            closed.append(True)

    src = gen()  # held here, so only the prefetcher's own close can finish it
    it = iter(DevicePrefetcher(src, "cuda", depth=2, background=background))
    next(it), next(it)
    it.close()
    assert closed == [True]


@cuda
def test_host_keys_stay_on_the_host_through_the_prefetcher():
    host = [{"x": torch.ones(4), "has_target": torch.tensor([True])} for _ in range(3)]
    for b in DevicePrefetcher(host, "cuda", depth=2, host_keys={"has_target"}):
        assert b["x"].is_cuda and not b["has_target"].is_cuda


@cuda
def test_the_host_batch_is_held_until_its_event_completes(monkeypatch):
    import gc
    import weakref

    done = [False]
    real = torch.cuda.Event.query
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: done[0] and real(self))
    refs = []

    def source():
        for i in range(4):
            t = torch.full((8,), float(i))
            refs.append(weakref.ref(t))
            yield {"x": t}
            del t

    it = iter(DevicePrefetcher(source(), "cuda", depth=1))
    next(it), next(it)
    gc.collect()
    assert refs[0]() is not None  # its event reports incomplete
    done[0] = True
    next(it)
    gc.collect()
    assert refs[0]() is None
    it.close()


@cuda
@pytest.mark.parametrize("background", [False, True])
def test_on_device_runs_on_the_side_stream_and_its_batch_is_handed_over(background):
    side = torch.cuda.Stream()
    streams = []

    def on_device(batch, host):
        streams.append(torch.cuda.current_stream())
        busy = torch.ones(2048, 2048, device="cuda")
        for _ in range(20):  # keeps the side stream behind the consumer
            busy = busy @ busy / 2048
        return {"y": batch["x"] * 2 + busy[0, 0] * 0}

    host = [{"x": torch.full((256, 256), float(i))} for i in range(6)]
    got = []
    options = {"stream": side, "on_device": on_device, "background": background}
    for b in DevicePrefetcher(host, "cuda", depth=2, **options):
        got.append(b["y"] + 1)
        del b
        torch.full((256, 256), -1.0, device="cuda")  # would land in a block freed too early
    assert streams == [side] * 6
    assert [g.unique().tolist() for g in got] == [[2.0 * i + 1] for i in range(6)]


@cuda
@pytest.mark.parametrize("background", [False, True])
def test_an_on_device_error_is_raised_in_order(background):
    def on_device(batch, host):
        assert not host["i"].is_cuda
        if host["i"].item() == 2:
            raise _BoomError("batch 2")
        return batch

    got = []
    with pytest.raises(_BoomError):
        for b in DevicePrefetcher(
            [{"i": torch.tensor(i)} for i in range(5)],
            "cuda",
            depth=2,
            on_device=on_device,
            background=background,
        ):
            got.append(b["i"].item())
    assert got == [0, 1]


def test_an_on_device_that_is_not_callable_is_refused():
    with pytest.raises(TypeError, match="on_device"):
        DevicePrefetcher([], "cuda", on_device=3)


def test_background_must_be_a_bool():
    with pytest.raises(TypeError, match="background"):
        DevicePrefetcher([], "cuda", background=1)


@cuda
def test_the_background_thread_works_ahead_of_a_busy_consumer_and_never_past_the_depth():
    """It pulls while the consumer holds a batch, in the caller's context, and stops at ``depth``."""
    import contextvars
    import threading
    import time

    scope = contextvars.ContextVar("scope", default=None)
    scope.set("run")
    pulled = []

    def source():
        for i in range(8):
            pulled.append((i, threading.current_thread(), scope.get(), torch.is_grad_enabled()))
            yield {"x": torch.full((8,), float(i))}

    it = iter(DevicePrefetcher(source(), "cuda", depth=2, background=True))
    next(it)
    until = time.monotonic() + 10
    while len(pulled) < 3 and time.monotonic() < until:
        time.sleep(0.01)
    time.sleep(0.2)
    assert len(pulled) == 3  # the one handed over and two in flight
    assert {(t is threading.current_thread(), s, g) for _, t, s, g in pulled} == {
        (False, "run", False)
    }
    thread = pulled[0][1]
    it.close()
    assert not thread.is_alive() and len(pulled) == 3


@cuda
def test_closing_while_the_thread_waits_in_the_source_ends_both():
    import threading

    waiting, volume, closed = threading.Event(), threading.Event(), []

    def source():
        try:
            yield {"x": torch.zeros(8)}
            waiting.set()
            volume.wait(20)
            yield {"x": torch.ones(8)}
        finally:
            closed.append(threading.active_count())

    before = threading.active_count()
    it = iter(DevicePrefetcher(source(), "cuda", depth=2, background=True))
    next(it)
    assert waiting.wait(10)
    threading.Timer(0.2, volume.set).start()
    it.close()
    assert closed and threading.active_count() <= before + 1  # the timer may still be ending


@cuda
def test_two_background_feeds_alive_together_keep_their_own_order():
    """Training holds its feed while validation runs another, on its own stream."""

    def of(first):
        batches = [{"x": torch.full((64,), float(first + i))} for i in range(12)]
        return DevicePrefetcher(batches, "cuda", depth=2, background=True, on_device=double)

    def double(batch, host):
        return {"x": batch["x"] * 2}

    train, got = iter(of(0)), []
    for _ in range(3):
        got += [next(train)["x"][0].item() for _ in range(4)]
        assert [b["x"][0].item() for b in of(100)] == [2.0 * (100 + i) for i in range(12)]
    assert got == [2.0 * i for i in range(12)] and next(train, None) is None


@cuda
def test_a_finished_or_closed_feed_leaves_no_thread():
    import threading

    before = threading.active_count()
    for epoch in range(20):
        it = iter(DevicePrefetcher([{"x": torch.zeros(4)}] * 5, "cuda", depth=2, background=True))
        for _ in range(2 if epoch % 2 else 5):
            next(it)
        assert next(it, None) is None if epoch % 2 == 0 else it.close() is None
        assert threading.active_count() == before
