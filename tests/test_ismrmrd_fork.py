"""The native ISMRMRD reader stays usable after fork."""

import subprocess
import sys
import textwrap

import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_native predates read_ismrmrd", allow_module_level=True)


_FORK = textwrap.dedent(
    """
    import os, signal, sys, spectramr_native as n
    a, _ = n.read_ismrmrd(sys.argv[1])
    pid = os.fork()
    if pid == 0:
        signal.alarm(20)
        b, _ = n.read_ismrmrd(sys.argv[1])
        os._exit(0 if b.tobytes() == a.tobytes() else 3)
    _, status = os.waitpid(pid, 0)
    print(os.waitstatus_to_exitcode(status))
    """
)


def test_fork_after_a_read_does_not_hang(mixed):
    r = subprocess.run([sys.executable, "-c", _FORK, str(mixed[0])], capture_output=True,
                       text=True, timeout=60, check=True)  # fmt: skip
    assert r.stdout.strip() == "0", r.stderr[-800:]
