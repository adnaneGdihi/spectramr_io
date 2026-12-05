"""Every parallel entry point still works in a forked child after the parent ran it.

A rayon global pool does not survive ``fork``; the library runs all parallel work on scoped
threads instead, so a child forked from a parent that already ran a kernel must not hang.
The gzip writer and ``complex_abs_into`` run in the main process today; this keeps them safe if a
forked worker ever calls them. Poisson has its own probe in ``test_poisson.py``.
"""

import gzip
import os
import signal

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

DATA = np.random.default_rng(0).integers(0, 50, 3 << 20, dtype=np.uint8)  # 3 blocks of 1 MiB
Z = (np.arange(1 << 18) * (1 + 1j)).astype(np.complex64)  # 16 chunks


def _abs(z):
    out = np.empty(z.shape, np.float32)
    native.complex_abs_into(z, out)
    return out


def _calls():
    return (
        gzip.decompress(native.gzip_compress(DATA, 1, 4)) == DATA.tobytes(),
        bool(np.allclose(_abs(Z), np.abs(Z), rtol=1e-6)),
    )


@pytest.mark.parametrize("call", [0, 1], ids=["gzip_compress", "complex_abs_into"])
def test_kernel_runs_in_a_forked_child_after_the_parent_ran_it(call):
    assert _calls()[call]
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = _calls()[call]
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
