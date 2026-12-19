"""An in-place rewrite of an ISMRMRD file is read as the new file, with the reader cache on.

The reader keeps the open handle and the decoded blocks per process, keyed by the file's
identity. A second version written over the same path must not be served from the first.
The module has no threads, so the thread-count check that used to stand here could not fail.
"""

import hashlib
import subprocess
import sys

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_io predates read_ismrmrd", allow_module_level=True)

from ismrmrd_helpers import expected
from spectramr_io.testing.ismrmrd import ACQ_DT, ROWS, XML, acquisitions

_REWRITE = """
import hashlib, sys, spectramr_io as n
path, v2 = sys.argv[1], sys.argv[2]
n.reader_cache_configure(64 << 20)  # the decoded-block cache, keyed by the file's identity
n.read_ismrmrd(path)
with open(v2, "rb") as src:
    data = src.read()
with open(path, "wb") as dst:  # truncates and rewrites the same inode with other contents
    dst.write(data)
out, _ = n.read_ismrmrd(path)
print(hashlib.sha256(out.tobytes()).hexdigest())
"""


def _gzip(path, acq):
    heads, data, traj = acq
    arr = np.zeros(len(heads), ACQ_DT)
    for i in range(len(heads)):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = np.ascontiguousarray(data[i]).view(np.float32).ravel()
        arr[i]["traj"] = traj[i].ravel()
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        g.create_dataset("data", data=arr, maxshape=(None,), chunks=(4,), compression="gzip")
        g.create_dataset("xml", data=[XML.encode()], dtype=h5py.vlen_dtype(bytes))
    return path


def test_rewrite_in_place_is_read_as_rewritten_in_the_same_process(tmp_path):
    """A second version written over the same path is read as the new file, not as the first
    one's cached handle and metadata (the module has no threads, so the old thread-count test
    could not fail)."""
    v1 = _gzip(tmp_path / "v1.h5", acquisitions())
    v2 = _gzip(tmp_path / "v2.h5", acquisitions(rows=ROWS[:6], seed=1))  # fewer acquisitions
    path = tmp_path / "live.h5"
    path.write_bytes(v1.read_bytes())
    r = subprocess.run([sys.executable, "-c", _REWRITE, str(path), str(v2)], capture_output=True,
                       text=True, timeout=120, check=True)  # fmt: skip
    _, k, _ = expected(*acquisitions(rows=ROWS[:6], seed=1))
    assert r.stdout.strip() == hashlib.sha256(k.tobytes()).hexdigest()
