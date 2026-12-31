"""Record ``hdf5_two_infos_golden.npz``: files whose groups have two attribute info messages, as the
``write_h5`` of spectramr_io up to 0.1.3 made them, before and after h5py moved the attributes to a heap.

Run with spectramr_io 0.1.3 and h5py; a later writer stores one message.
"""

import tempfile
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import spectramr_io

ATTRS = {"n": 7, "text": "é", "empty": "", "names": ["a", "", "bcd"], "raw": np.bytes_(b"zz"),
         "row": np.arange(3, dtype="<i2"), "x": 1.5}  # fmt: skip

if __name__ == "__main__":
    assert version("spectramr_io") == "0.1.3"
    out = {}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f.h5"
        spectramr_io.write_h5(p, {"g/x": np.zeros(2, "f4")}, groups={"g": ATTRS, "a/g": ATTRS})
        out["compact"] = np.frombuffer(p.read_bytes(), np.uint8)
        with h5py.File(p, "r+") as f:
            for g in ("g", "a/g"):
                for k, v in ATTRS.items():
                    f[g].attrs[f"more_{k}"] = v
        out["dense"] = np.frombuffer(p.read_bytes(), np.uint8)
    np.savez_compressed(Path(__file__).with_name("hdf5_two_infos_golden.npz"), **out)
