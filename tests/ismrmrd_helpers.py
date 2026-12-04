"""Shared synthetic ISMRMRD writer, selection oracle and fixtures for the native reader tests."""

import h5py
import numpy as np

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


VLEN_F32 = h5py.vlen_dtype(np.dtype("float32"))


ACQ_DT = np.dtype([("head", HEAD_DT), ("traj", VLEN_F32), ("data", VLEN_F32)])


NOISE, CAL, CAL_IMG, REVERSE, NAV, PHASECORR, DUMMY, LAST_IN_SLICE = 19, 20, 21, 22, 23, 24, 27, 8


EXCLUDED = (19, 20, 23, 24, 26, 27, 28, 29, 30, 31)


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
    arr = np.zeros(len(heads), ACQ_DT)
    for i in range(len(heads)):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = np.ascontiguousarray(data[i]).view(np.float32).ravel()
        arr[i]["traj"] = traj[i].ravel()
    with h5py.File(path, "w") as f:
        g = f.create_group(group)
        kw = {"maxshape": (None,), "chunks": (4,)} if chunked else {}
        g.create_dataset("data", data=arr, **kw)
        if xml is not None:
            g.create_dataset("xml", data=[xml.encode()], dtype=h5py.vlen_dtype(bytes))
    return path


def expected(heads, data, traj, include=()):
    """The standard's selection, computed independently of the reader."""
    flags = heads["flags"].astype(np.uint64)
    excl = np.uint64(sum(1 << (f - 1) for f in EXCLUDED if f not in include))
    hit = flags & excl
    cal_img = (flags & np.uint64(1 << (CAL_IMG - 1))) != 0
    hit = np.where(cal_img, hit & ~np.uint64(1 << (CAL - 1)), hit)
    keep = np.flatnonzero(hit == 0)
    crop = [slice(int(heads["discard_pre"][i]), NS - int(heads["discard_post"][i])) for i in keep]
    k = np.stack([data[i][:, s] for i, s in zip(keep, crop, strict=True)])
    t = np.stack([traj[i][s] for i, s in zip(keep, crop, strict=True)])
    return keep, k, t


def mixed_file(tmp_path):
    acq = acquisitions()
    return write(tmp_path / "mixed.h5", *acq), acq


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def oracle_keeps(a):
    """The imaging rule through ismrmrd-python's own flag test."""
    if any(a.is_flag_set(f) for f in EXCLUDED if f != CAL):
        return False
    return not a.is_flag_set(CAL) or a.is_flag_set(CAL_IMG)
