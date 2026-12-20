"""ISMRMRD header-table bound: every index entry lies in the file, and a declared chunk the file
does not store is refused before it is allocated.

The probes run in a child process under an address-space cap of 16 MiB above its own size, so
an allocation the bound should have refused fails there (`cannot allocate`) instead of touching
gigabytes on the test host.
"""

import json
import subprocess
import sys

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_io predates read_ismrmrd", allow_module_level=True)

import _ismrmrd_bombs as B
import ismrmrd_helpers as T
from spectramr_io.testing import ismrmrd as W

CAP_MIB = 16

_PROBE = """
import json, resource, sys
import spectramr_io as n
def status(k):
    for line in open("/proc/self/status"):
        if line.startswith(k):
            return int(line.split()[1]) * 1024
base = status("VmSize:")
resource.setrlimit(resource.RLIMIT_AS, (base + int(sys.argv[2]) * 2**20,) * 2)
try:
    n.read_ismrmrd(sys.argv[1])
    out = "OK"
except Exception as e:
    out = f"{type(e).__name__}: {e}"
print(json.dumps({"out": out}))
"""


def _capped_read(path):
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, str(path), str(CAP_MIB)],
        capture_output=True,
        text=True,
        timeout=300,
    )  # fmt: skip
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])["out"]


def test_deflated_btree_entry_claiming_4_gib_raises_before_allocating(tmp_path):
    out = _capped_read(B.write_bomb_btree(tmp_path / "bomb_btree.h5", W))
    assert "corrupt ISMRMRD file" in out and "lies outside the file" in out, out


def test_implicit_index_chunk_beyond_the_file_raises_before_allocating(tmp_path):
    out = _capped_read(B.write_bomb_implicit(tmp_path / "bomb_implicit.h5", W))
    assert "corrupt ISMRMRD file" in out and "lies outside the file" in out, out


def test_unfiltered_single_chunk_table_reads_bitwise(tmp_path):
    acq = W.acquisitions()
    path = B.write_single_chunk(tmp_path / "single.h5", W, acq)
    keep, k, t = T.expected(*acq)
    out, rec = native.read_ismrmrd(str(path))
    assert T.same_bits(out, k)
    assert T.same_bits(rec["trajectory"], t)
    assert rec["acquisition_index"].tolist() == keep.tolist()
