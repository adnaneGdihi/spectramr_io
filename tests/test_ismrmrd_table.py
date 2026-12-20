"""ISMRMRD header table: allocation is bounded by what the file stores, not by the declared rows.

HDF5 reads a chunk that was never written as the fill value, so a dataset can declare far more
rows than its file holds. These tests build such a file and measure the allocation in a child
process (`VmPeak`), because the raise comes only after the table is read.
"""

import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_io predates read_ismrmrd", allow_module_level=True)

import ismrmrd_helpers as T
from spectramr_io.testing import ismrmrd as W

MiB = 2**20

_PROBE = """
import json, sys, spectramr_io as n
def vm():
    for line in open("/proc/self/status"):
        if line.startswith("VmPeak:"):
            return int(line.split()[1]) * 1024
before = vm()
try:
    n.read_ismrmrd(sys.argv[1])
    out = "OK"
except Exception as e:
    out = f"{type(e).__name__}: {e}"
print(json.dumps({"out": out, "peak_delta": vm() - before}))
"""


def _probe(path):
    r = subprocess.run([sys.executable, "-c", _PROBE, str(path)], capture_output=True, text=True,
                       timeout=300)  # fmt: skip
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def _declare_rows(path, declared_rows, *, written=4, pad_bytes=300_000):
    """A gzip-chunked data dataset with `written` rows on disk and `declared_rows` in its extent.

    The rest of the file is random bytes, so the file is large enough that the old bound
    (table <= 1032 x file length) admits a table of about `declared_rows` rows.
    """
    arr = np.zeros(written, W.ACQ_DT)
    arr["data"] = [np.zeros(0, np.float32)] * written
    arr["traj"] = [np.zeros(0, np.float32)] * written
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        d = g.create_dataset("data", data=arr, maxshape=(None,), chunks=(4,), compression="gzip")
        d.resize((declared_rows,))
        g.create_dataset("xml", data=[W.XML.encode()], dtype=h5py.vlen_dtype(bytes))
        f.create_dataset("pad", data=np.random.default_rng(0).integers(0, 256, pad_bytes, np.uint8))
    return path


def test_declared_rows_the_file_does_not_store_raise_before_the_table_is_allocated(tmp_path):
    path = _declare_rows(tmp_path / "bomb.h5", declared_rows=800_000)
    got = _probe(path)
    assert got["peak_delta"] < 64 * MiB, (
        f"{got['peak_delta'] / MiB:.0f} MiB allocated for a {path.stat().st_size // 1024} KiB file"
    )
    assert "not stored" in got["out"], got["out"]


def test_gzip_chunked_table_that_is_fully_stored_reads_bitwise(tmp_path):
    acq = W.acquisitions()
    heads, data, traj = acq
    arr = np.zeros(len(heads), W.ACQ_DT)
    for i in range(len(heads)):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = np.ascontiguousarray(data[i]).view(np.float32).ravel()
        arr[i]["traj"] = traj[i].ravel()
    path = tmp_path / "gz.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        g.create_dataset("data", data=arr, maxshape=(None,), chunks=(4,), compression="gzip")
        g.create_dataset("xml", data=[W.XML.encode()], dtype=h5py.vlen_dtype(bytes))
    keep, k, t = T.expected(*acq)
    out, rec = native.read_ismrmrd(str(path))
    assert T.same_bits(out, k)
    assert T.same_bits(rec["trajectory"], t)
    assert rec["acquisition_index"].tolist() == keep.tolist()
