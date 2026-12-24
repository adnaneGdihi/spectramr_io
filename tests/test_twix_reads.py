"""TWIX reads cost one read per selected line, and the call does not hold the GIL.

Both are measured, not inferred: read syscalls from `/proc/self/io` (`syscr`), and the longest
stretch during the call in which a background thread gets no turn at the interpreter.
"""

import itertools
import sys
import threading
import time

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

from spectramr_io.testing import twix as synth
from spectramr_io.testing.twix import Line, imaging

NCHA, NCOL = 32, 8
GIL_LINES = 160_000  # long enough that the call outlasts the 50 ms floor below
DISTINCT = 500  # lines with their own values; a longer file repeats them, which writes faster


def _write(path, n_lines, ncol=NCOL):
    distinct = [imaging(NCHA, ncol, seed=i) for i in range(min(n_lines, DISTINCT))]
    lines = [distinct[i % len(distinct)] for i in range(n_lines)]
    synth.write_twix(path, [[*lines, Line(flags=("acqend",))]], vd=True)
    return path


@pytest.fixture(scope="module")
def small_vd(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("twix_cost") / "small.dat", 300, ncol=4), 300


@pytest.fixture(scope="module")
def big_vd(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("twix_gil") / "big.dat", GIL_LINES)


def _syscr() -> int:
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("syscr:"):
                return int(line.split()[1])
    pytest.skip("no /proc/self/io syscr counter on this kernel")


def _call(path, n_lines, ncol, into):
    if not into:
        return lambda: native.read_twix(str(path))
    out = np.empty((n_lines, NCHA, ncol), np.complex64)
    return lambda: native.read_twix_into(str(path), None, out)


@pytest.mark.parametrize("into", [False, True], ids=["read_twix", "read_twix_into"])
def test_one_read_per_selected_line(small_vd, into):
    path, n_lines = small_vd
    call = _call(path, n_lines, 4, into)
    call()  # warm-up: page cache and first-call costs
    before = _syscr()
    call()
    calls = _syscr() - before
    # The index walk and the one pass each read a line once; the 32 channel ids come from those
    # reads. A 2-byte read per channel header would make about 32 reads per line.
    assert calls <= 3 * n_lines + 50, f"{calls} read syscalls for {n_lines} lines x {NCHA} channels"


def _longest_stall(call) -> tuple[float, float]:
    """(duration, longest stretch inside the call with no tick from a background thread)."""
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())

    worker = threading.Thread(target=tick)
    worker.start()
    time.sleep(0.02)
    t0 = time.perf_counter()
    call()
    t1 = time.perf_counter()
    stop.set()
    worker.join()
    inside = [t for t in ticks if t0 <= t <= t1]
    marks = [t0, *inside, t1]
    return t1 - t0, max(b - a for a, b in itertools.pairwise(marks))


@pytest.mark.parametrize("into", [False, True], ids=["read_twix", "read_twix_into"])
def test_call_releases_the_gil(big_vd, into):
    call = _call(big_vd, GIL_LINES, NCOL, into)
    call()  # warm-up
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-3)
    try:
        runs = [_longest_stall(call) for _ in range(3)]
    finally:
        sys.setswitchinterval(old)
    duration = min(d for d, _ in runs)
    stall = min(s for _, s in runs)
    assert duration >= 0.05, "the call is too short to tell a held GIL from a released one"
    assert stall < 0.5 * duration, (
        f"no turn for {stall * 1e3:.0f} ms of a {duration * 1e3:.0f} ms call"
    )
