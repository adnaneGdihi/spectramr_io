"""Dataset entry points across thread counts and fork: the index bytes and every item's bytes are
the same under 1 and 4 library threads (fresh children, as the count cannot be resized), under 4
Python threads calling ``get`` at once, and in a child forked after the parent built and read."""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

OPTIONS = [
    ("head.CoilCombineTransform.method", "rss"),
    ("head.CoilCombineTransform.pairing", "slice_interleave"),
    ("precision", "single"),
    ("compute", None),
]

_CHILD = """
import hashlib, sys
import spectramr_native as native
from spectramr.data import plane
from spectramr.data.volumes.encodings import read_nifti
paths = sys.argv[1:]
entries = [(p, s, "g", [], []) for p in paths for s in (None, 0, 1)]
options = [("head.CoilCombineTransform.method", "rss"),
           ("head.CoilCombineTransform.pairing", "slice_interleave"),
           ("precision", "single"), ("compute", None)]
idx = native.DatasetIndex("universal_fastmri_h5", entries, options)
h = hashlib.blake2b(idx.to_bytes())
for i in range(len(idx)):
    s = idx.get(i, plane.ScalarImage, plane.Subject, read_nifti)
    h.update(s["kspace"].data.numpy().tobytes())
print(h.hexdigest())
"""


@pytest.fixture
def paths(tmp_path):
    out = []
    g = np.random.default_rng(3)
    for n in range(6):
        k = g.standard_normal((4, 3, 16, 12)) + 1j * g.standard_normal((4, 3, 16, 12))
        path = tmp_path / f"f{n}.h5"
        with h5py.File(path, "w") as f:
            f["kspace"] = k.astype(np.complex64)
        out.append(str(path))
    return out


def _child(paths, threads: int) -> str:
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    r = subprocess.run(
        [sys.executable, "-c", _CHILD, *paths], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout.strip()


def test_index_and_items_do_not_depend_on_the_thread_count(paths):
    assert _child(paths, 1) == _child(paths, 4)


def _items(idx, order) -> dict[int, bytes]:
    from spectramr.data.volumes.encodings import read_nifti

    def one(i):
        s = idx.get(i, plane.ScalarImage, plane.Subject, read_nifti)
        return i, hashlib.blake2b(s["kspace"].data.numpy().tobytes()).digest()

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(one, order))


def test_concurrent_gets_match_serial_gets(paths):
    entries = [(p, s, "g", [], []) for p in paths for s in range(4)]
    idx = native.DatasetIndex("universal_fastmri_h5", entries, OPTIONS)
    serial = {i: _items(idx, [i])[i] for i in range(len(idx))}
    assert _items(idx, list(range(len(idx)))[::-1]) == serial


def test_a_forked_child_builds_and_reads_after_the_parent_did(paths):
    entries = [(p, s, "g", [], []) for p in paths for s in range(4)]

    def run() -> tuple[str, dict[int, bytes]]:
        idx = native.DatasetIndex("universal_fastmri_h5", entries, OPTIONS)
        return idx.digest(), _items(idx, range(len(idx)))

    want = run()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = run() == want
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"


_BUILD_THEN_SET = """
import sys
import spectramr_native as native
entries = [(p, s, "g", [], []) for p in sys.argv[1:] for s in (None, 0)]
options = [("head.CoilCombineTransform.method", "rss"),
           ("head.CoilCombineTransform.pairing", "slice_interleave"),
           ("precision", "single"), ("compute", None)]
native.DatasetIndex("universal_fastmri_h5", entries, options)
native.set_num_threads(3)
print(native.num_threads())
"""


def test_building_an_index_leaves_the_thread_count_settable(paths):
    env = dict(os.environ, RAYON_NUM_THREADS="2")
    r = subprocess.run(
        [sys.executable, "-c", _BUILD_THEN_SET, *paths],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.strip() == "3"
