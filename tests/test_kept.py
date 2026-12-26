"""The store of prepared sequences: what shares an entry, and what a caller can change in it."""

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
