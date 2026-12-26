"""The store of prepared sequences: what shares an entry, and what a caller can change in it."""

import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from spectramr_io._kept import Kept, frozen


class _Native:
    pass


def test_equal_keys_share_an_entry_and_the_oldest_leaves():
    made, seq = [], _Native()
    store = Kept(2)

    def make(name):
        return lambda: made.append(name) or name

    assert [store.of(seq, k, make(k)) for k in ("a", "b", "a", "c", "a", "b")] == list("abacab")
    assert made == ["a", "b", "c", "b"]


def test_two_sequences_never_share_an_entry():
    store = Kept(4)
    assert {store.of(_Native(), "k", object) for _ in range(3)}.__len__() == 3


def test_a_long_array_is_told_apart_in_every_value():
    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0  # repr() of both is the same
    assert repr(a) == repr(b)
    assert frozen([a]) != frozen([b])
    assert frozen([a]) == frozen((a.copy(),))


def test_a_caller_cannot_change_the_kept_acquisition():
    library = pytest.importorskip("spectramr_io.sequence_library")
    from spectramr_io.pulseq import read_pulseq
    from spectramr_io.scanner_sequence import read_cartesian

    seq = read_pulseq(
        library.write_sequence(
            "spin_echo", matrix=(16, 16), fov_mm=(200.0, 200.0), slice_mm=5.0, tr_ms=2000.0,
            te_ms=20.0, dwell_us=20.0,
        ).encode()
    )  # fmt: skip
    first = read_cartesian(seq, 3.0, 12.5)
    before = first["kx"].copy()
    first["kx"][:] = 0.0
    assert np.array_equal(read_cartesian(seq, 3.0, 12.5)["kx"], before)


def _together(*calls):
    """The results of ``calls``, each on its own thread."""
    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result(timeout=60) for f in [pool.submit(c) for c in calls]]


def test_threads_that_ask_for_one_key_share_one_build():
    store, seq, made = Kept(2), _Native(), []

    def make():
        time.sleep(0.05)
        made.append(object())
        return made[-1]

    got = _together(*[lambda: store.of(seq, "k", make)] * 8)
    assert len(made) == 1 and all(v is made[0] for v in got)


def test_threads_that_ask_for_different_keys_build_side_by_side():
    store, seq, both = Kept(4), _Native(), threading.Barrier(2)

    def make(name):
        return lambda: both.wait(timeout=30) is not None and name  # breaks when built in turn

    assert _together(*[lambda k=k: store.of(seq, k, make(k)) for k in "ab"]) == ["a", "b"]


def test_a_build_that_raises_leaves_no_entry_and_blocks_nobody():
    store, seq, tries = Kept(4), _Native(), []
    store.of(seq, "other", lambda: "other")

    def fail():
        tries.append(1)
        time.sleep(0.02)
        raise ValueError("no plan")

    def ask():
        with pytest.raises(ValueError, match="no plan"):
            store.of(seq, "k", fail)

    _together(*[ask] * 4)
    assert len(tries) == 4 and len(store._rows) == 1
    assert store.of(seq, "k", lambda: "made") == "made" == store.of(seq, "k", fail)
    assert store.of(seq, "other", fail) == "other"


def test_the_store_stays_bounded_and_drops_what_made_an_entry():
    store, seq = Kept(3), _Native()
    held = _Native()
    gone = weakref.ref(held)
    assert store.of(seq, "first", lambda held=held: held is not None)
    del held
    gc.collect()
    assert gone() is None, "a finished entry holds its result, not its maker"
    _together(*[lambda i=i: store.of(seq, i, lambda: i) for i in range(16)])
    assert len(store._rows) == 3


def test_a_build_may_ask_for_another_key_and_one_that_asks_for_itself_raises():
    store, seq = Kept(4), _Native()
    assert store.of(seq, "a", lambda: store.of(seq, "b", lambda: 1) + 1) == 2

    def again():
        return store.of(seq, "c", again)

    with pytest.raises(RecursionError):
        again()
