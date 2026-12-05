"""Checks every plane writer runs: the array layouts to feed it, a write that fails part way
(RLIMIT_FSIZE in a child), an unwritable destination and a GIL-release probe."""

import itertools
import os
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np

DTYPES = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16"]


def values(shape, dtype, seed=0):
    """Distinct values of ``dtype``; floats include NaN, +-inf and -0.0 when there is room."""
    r = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    n = int(np.prod(shape))
    if dt.kind == "b":
        flat = r.integers(0, 2, n).astype(bool)
    elif dt.kind in "iu":
        info = np.iinfo(dt)
        flat = r.integers(info.min, info.max, n, dtype=dt, endpoint=True)
    else:
        flat = (r.standard_normal(n) * 100).astype(dt)
        if dt.kind == "c":
            flat = flat + 1j * (r.standard_normal(n) * 100).astype(dt)
        special = np.array([np.nan, np.inf, -np.inf, -0.0], dtype=dt)
        flat[: min(n, 4)] = special[: min(n, 4)]
    return flat.reshape(shape)


def layouts(dtype):
    """``{name: array}``: C, Fortran, strided, reversed, 0-d, empty, big-endian."""
    a = values((5, 6, 7), dtype)
    out = {
        "c": a,
        "fortran": np.asfortranarray(a),
        "strided": a[::2, 1:, ::3],
        "reversed": a[::-1, :, ::-1],
        "moveaxis": np.moveaxis(a, 0, -1),
        "scalar": np.asarray(a[0, 0, 0]),
        "empty": a[:0],
    }
    if np.dtype(dtype).itemsize > 1:
        out["big_endian"] = a.astype(np.dtype(dtype).newbyteorder(">"))
    return out


def failing_write(call: str, dest: str, limit: int) -> subprocess.CompletedProcess:
    """Run ``call`` (Python source using ``native``, ``np``, ``dest``) with files capped at
    ``limit`` bytes, so the write fails part way with EFBIG."""
    code = textwrap.dedent(f"""
        import resource, signal
        import numpy as np
        import spectramr_native as native
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, ({limit}, {limit}))
        dest = {dest!r}
        try:
            {call}
        except OSError as e:
            print("OSError", e)
    """)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, check=False
    )


def longest_stall(call) -> tuple[float, float]:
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
    marks = [t0, *[t for t in ticks if t0 <= t <= t1], t1]
    return t1 - t0, max(b - a for a, b in itertools.pairwise(marks))


def assert_releases_the_gil(call) -> None:
    call()
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-3)
    try:
        runs = [longest_stall(call) for _ in range(3)]
    finally:
        sys.setswitchinterval(old)
    duration, stall = min(d for d, _ in runs), min(s for _, s in runs)
    assert duration >= 0.02, "the call is too short to tell a held GIL from a released one"
    assert stall < 0.5 * duration, f"no turn for {stall * 1e3:.0f} ms of {duration * 1e3:.0f} ms"
