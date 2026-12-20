"""Writes synthetic ISMRMRD HDF5 files for the tests of the ISMRMRD readers, here and in spectraMR.

``acquisitions`` draws header records, complex samples and trajectories for a table of rows
(flags, discard_pre, discard_post); ``write`` stores them as the standard's ``dataset/data``
compound and ``dataset/xml``. h5py is needed by ``write``, ``VLEN_F32`` and ``ACQ_DT`` only, and
their use raises ``ImportError`` naming it when it is absent.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

try:
    import h5py

    HAVE_H5PY = True
except ImportError:
    h5py = None
    HAVE_H5PY = False

_IDX = [
    (n, "<u2")
    for n in (
        "kspace_encode_step_1",
        "kspace_encode_step_2",
        "average",
        "slice",
        "contrast",
        "phase",
        "repetition",
        "set",
        "segment",
    )
]


IDX_DT = np.dtype([*_IDX, ("user", "<u2", (8,))])


HEAD_DT = np.dtype([
    ("version", "<u2"), ("flags", "<u8"), ("measurement_uid", "<u4"), ("scan_counter", "<u4"),
    ("acquisition_time_stamp", "<u4"), ("physiology_time_stamp", "<u4", (3,)),
    ("number_of_samples", "<u2"), ("available_channels", "<u2"), ("active_channels", "<u2"),
    ("channel_mask", "<u8", (16,)), ("discard_pre", "<u2"), ("discard_post", "<u2"),
    ("center_sample", "<u2"), ("encoding_space_ref", "<u2"), ("trajectory_dimensions", "<u2"),
    ("sample_time_us", "<f4"), ("position", "<f4", (3,)), ("read_dir", "<f4", (3,)),
    ("phase_dir", "<f4", (3,)), ("slice_dir", "<f4", (3,)),
    ("patient_table_position", "<f4", (3,)), ("idx", IDX_DT), ("user_int", "<i4", (8,)),
    ("user_float", "<f4", (8,)),
])  # fmt: skip


NOISE, CAL, CAL_IMG, REVERSE, NAV, PHASECORR, DUMMY, LAST_IN_SLICE = 19, 20, 21, 22, 23, 24, 27, 8


XML = """<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
<measurementInformation><patientPosition>HFS</patientPosition></measurementInformation>
<acquisitionSystemInformation><systemFieldStrength_T>3.0</systemFieldStrength_T>
</acquisitionSystemInformation>
<encoding><encodedSpace><matrixSize><x>20</x><y>12</y><z>1</z></matrixSize>
<fieldOfView_mm><x>200</x><y>120</y><z>5</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>10</x><y>12</y><z>1</z></matrixSize>
<fieldOfView_mm><x>100</x><y>120</y><z>5</z></fieldOfView_mm></reconSpace>
<encodingLimits><kspace_encoding_step_1><minimum>0</minimum><maximum>11</maximum>
<center>6</center></kspace_encoding_step_1></encodingLimits>
<trajectory>cartesian</trajectory></encoding>
<sequenceParameters><TR>5.5</TR><TE>2.1</TE><flipAngle_deg>15</flipAngle_deg></sequenceParameters>
</ismrmrdHeader>"""


NS, NC, AVAIL, TD, CHANNELS = 24, 3, 4, 2, (0, 1, 3)  # channel 2 is inactive


ROWS = [
    ((NOISE,), 0, 0),
    ((CAL,), 2, 2),
    ((CAL, CAL_IMG), 2, 2),
    ((), 2, 2),
    ((NAV,), 0, 4),
    ((REVERSE,), 2, 2),
    ((DUMMY,), 1, 1),
    ((), 3, 1),
    ((PHASECORR,), 0, 0),
    ((LAST_IN_SLICE,), 2, 2),
]


def _require_h5py() -> Any:
    if not HAVE_H5PY:
        raise ImportError("spectramr_io.testing.ismrmrd needs h5py to write ISMRMRD files")
    return h5py


@cache
def _vlen_f32() -> Any:
    return _require_h5py().vlen_dtype(np.dtype("float32"))


@cache
def _acq_dt() -> np.dtype:
    return np.dtype([("head", HEAD_DT), ("traj", _vlen_f32()), ("data", _vlen_f32())])


def __getattr__(name: str) -> Any:
    # The vlen dtypes need h5py, so they are built on first use and the module imports without it.
    if name == "VLEN_F32":
        return _vlen_f32()
    if name == "ACQ_DT":
        return _acq_dt()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def flags_of(fl):
    return sum(1 << (f - 1) for f in fl)


def mask_of(channels):
    m = np.zeros(16, np.uint64)
    for c in channels:
        m[c // 64] |= np.uint64(1 << (c % 64))
    return m


def acquisitions(rows=ROWS, ns=NS, nc=NC, channels=CHANNELS, td=TD, seed=0):
    """`(heads, data, traj)`: header records, complex64 `(nc, ns)` and float32 `(ns, td)` arrays."""
    rng = np.random.default_rng(seed)
    heads, data, traj = np.zeros(len(rows), HEAD_DT), [], []
    for i, (fl, pre, post) in enumerate(rows):
        n, c, ch = (ns[i], nc[i], channels[i]) if isinstance(ns, list) else (ns, nc, channels)
        h = heads[i]
        h["version"], h["flags"], h["scan_counter"] = 1, flags_of(fl), 100 + i
        h["number_of_samples"], h["available_channels"], h["active_channels"] = n, AVAIL, c
        h["channel_mask"] = mask_of(ch)
        h["discard_pre"], h["discard_post"], h["center_sample"] = pre, post, n // 2
        h["trajectory_dimensions"], h["sample_time_us"] = td, 2.5
        h["position"], h["read_dir"] = (i, 2 * i, 3.5), (1, 0, 0)
        h["phase_dir"], h["slice_dir"] = (0, 1, 0), (0, 0, 1)
        h["idx"]["kspace_encode_step_1"], h["idx"]["slice"], h["idx"]["repetition"] = i, i % 2, 7
        z = rng.standard_normal((c, n, 2)).astype(np.float32)
        data.append(z.view(np.complex64)[..., 0])
        traj.append(rng.standard_normal((n, td)).astype(np.float32))
    return heads, data, traj


def write(path, heads, data, traj, *, xml=XML, group="dataset", chunked=False):
    """The acquisitions as `group/data` (and `group/xml` unless `xml` is None); returns `path`."""
    h5 = _require_h5py()
    arr = np.zeros(len(heads), _acq_dt())
    for i in range(len(heads)):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = np.ascontiguousarray(data[i]).view(np.float32).ravel()
        arr[i]["traj"] = traj[i].ravel()
    with h5.File(path, "w") as f:
        g = f.create_group(group)
        kw = {"maxshape": (None,), "chunks": (4,)} if chunked else {}
        g.create_dataset("data", data=arr, **kw)
        if xml is not None:
            g.create_dataset("xml", data=[xml.encode()], dtype=h5.vlen_dtype(bytes))
    return path
