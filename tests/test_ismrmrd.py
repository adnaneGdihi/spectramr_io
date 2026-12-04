"""The native ISMRMRD reader against the standard, an independent numpy filter and ismrmrd-python.

The synthetic file mixes imaging lines with noise, calibration (with and without the imaging
flag), navigation, phase-correction, dummy and reversed-readout acquisitions, with differing
discard_pre/post and an inactive channel. It is written with h5py from the acquisition dtype
transcribed from ismrmrd-python 1.15 ``hdf5.py``; the expected array is a numpy filter on the
1-based flags (``1 << (flag - 1)``, ismrmrd.h). Corrupt files are read in a child process that
must raise and stay under 400 MiB peak RSS.
"""

import os
import re
import shutil
import subprocess
import sys
import textwrap

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_native predates read_ismrmrd", allow_module_level=True)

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
# (flags, discard_pre, discard_post) per row.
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


@pytest.fixture
def mixed(tmp_path):
    acq = acquisitions()
    return write(tmp_path / "mixed.h5", *acq), acq


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("chunked", [False, True], ids=["contiguous", "chunked"])
def test_mixed_file_is_the_flag_filter_bit_exactly(tmp_path, chunked):
    acq = acquisitions()
    path = write(tmp_path / "m.h5", *acq, chunked=chunked)
    keep, k, t = expected(*acq)
    out, rec = native.read_ismrmrd(str(path))
    assert keep.tolist() == [2, 3, 5, 7, 9]  # cal+imaging, plain, reversed, plain, last-in-slice
    assert same_bits(out, k)
    assert same_bits(rec["trajectory"], t)
    assert rec["acquisition_index"].tolist() == keep.tolist()
    assert rec["is_reverse"].tolist() == [False, False, True, False, False]
    assert rec["channel_ids"] == list(CHANNELS) and rec["available_channels"] == AVAIL
    assert rec["kspace_encode_step_1"].tolist() == keep.tolist()
    assert rec["k0_sample"].tolist() == [10, 10, 10, 9, 10]
    assert rec["discard_pre"].tolist() == [2, 2, 2, 3, 2]
    assert same_bits(rec["flags"], acq[0]["flags"][keep])
    assert same_bits(rec["position"], acq[0]["position"][keep])
    h = rec["header"]
    assert h["encoded_matrix"] == (20, 12, 1) and h["recon_fov_mm"] == (100.0, 120.0, 5.0)
    assert h["encoding_limits"]["kspace_encoding_step_1"] == (0, 11, 6)
    assert h["TR"] == [5.5] and h["flip_angle_deg"] == [15.0] and h["TI"] == []
    assert h["system_field_strength_T"] == 3.0 and h["patient_position"] == "HFS"
    assert h["trajectory"] == "cartesian" and rec["include"] == []


def test_include_calibration_adds_the_calibration_line(mixed):
    path, acq = mixed
    keep, k, _ = expected(*acq, include=(CAL,))
    out, rec = native.read_ismrmrd(str(path), include=["calibration"])
    assert keep.tolist() == [1, 2, 3, 5, 7, 9]
    assert same_bits(out, k) and rec["include"] == ["calibration"]


def test_selector_indexes_acquisitions_channels_and_samples(mixed):
    path, acq = mixed
    _, k, t = expected(*acq)
    cases = [
        (
            (slice(None, None, -2), slice(1, None), slice(3, 15, 2)),
            (slice(None, None, -2), slice(3, 15, 2)),
        ),
        ((1,), (1,)),
        ((Ellipsis, 4), (slice(None), 4)),
        ((-1, 2, slice(None, None, -1)), (-1, slice(None, None, -1))),
    ]
    for sel, tsel in cases:
        out, rec = native.read_ismrmrd(str(path), selector=sel)
        assert same_bits(out, k[sel]), sel
        assert same_bits(rec["trajectory"], t[tsel]), sel


def test_read_into_writes_the_caller_buffer(mixed):
    path, acq = mixed
    _, k, t = expected(*acq)
    out = np.full(k.shape, np.nan, np.complex64)
    rec = native.read_ismrmrd_into(str(path), None, out)
    assert same_bits(out, k) and same_bits(rec["trajectory"], t)
    with pytest.raises(ValueError, match="shape"):
        native.read_ismrmrd_into(str(path), "dataset", np.zeros((1, 3, 20), np.complex64))


def test_unknown_include_raises(mixed):
    with pytest.raises(ValueError, match="unknown ISMRMRD include"):
        native.read_ismrmrd(str(mixed[0]), include=["imaging"])


def test_ragged_after_discard_raises(mixed):
    # The noise line keeps all 24 samples; the imaging lines keep 20.
    with pytest.raises(NotImplementedError, match="ragged ismrmrd acquisitions"):
        native.read_ismrmrd(str(mixed[0]), include=["noise"])


@pytest.mark.parametrize(
    "kw",
    [
        {"ns": [NS, NS + 2], "nc": [NC, NC], "channels": [CHANNELS, CHANNELS]},
        {"ns": [NS, NS], "nc": [NC, NC], "channels": [CHANNELS, (0, 1, 2)]},
    ],
    ids=["samples", "same-count-other-mask"],
)
def test_ragged_imaging_raises(tmp_path, kw):
    path = write(tmp_path / "r.h5", *acquisitions(rows=[((), 0, 0), ((), 0, 0)], **kw))
    with pytest.raises(NotImplementedError, match="ragged ismrmrd acquisitions"):
        native.read_ismrmrd(str(path))


# ---- ismrmrd-python as the oracle ---------------------------------------------------------------


def oracle_keeps(a):
    """The imaging rule through ismrmrd-python's own flag test."""
    if any(a.is_flag_set(f) for f in EXCLUDED if f != CAL):
        return False
    return not a.is_flag_set(CAL) or a.is_flag_set(CAL_IMG)


def test_matches_ismrmrd_python_written_and_read(tmp_path):
    ismrmrd = pytest.importorskip("ismrmrd")
    heads, data, traj = acquisitions()
    path = tmp_path / "o.h5"
    ds = ismrmrd.Dataset(str(path), "dataset", create_if_needed=True)
    ds.write_xml_header(XML)
    for i in range(len(heads)):
        a = ismrmrd.Acquisition.from_array(data[i], traj[i])
        a.flags = int(heads["flags"][i])
        a.discard_pre, a.discard_post = int(heads["discard_pre"][i]), int(heads["discard_post"][i])
        a.available_channels = AVAIL
        for c in CHANNELS:
            a.setChannelActive(c)
        ds.append_acquisition(a)
    ds.close()
    ds = ismrmrd.Dataset(str(path), "dataset", create_if_needed=False)
    want = []
    for i in range(ds.number_of_acquisitions()):
        a = ds.read_acquisition(i)
        if oracle_keeps(a):
            want.append(a.data[:, a.discard_pre : a.number_of_samples - a.discard_post])
    ds.close()
    out, _ = native.read_ismrmrd(str(path))
    assert same_bits(out, np.stack(want))


def test_zero_mask_from_ismrmrd_python_reads_as_all_active_channels(tmp_path):
    """`Acquisition.from_array` leaves channel_mask zero; ismrmrd-python reads such a file and
    so does the native reader, taking the mask as channels ``0..active_channels``."""
    ismrmrd = pytest.importorskip("ismrmrd")
    _, data, _ = acquisitions(rows=[((), 0, 0)])
    path = tmp_path / "z.h5"
    ds = ismrmrd.Dataset(str(path), "dataset", create_if_needed=True)
    ds.write_xml_header(XML)
    ds.append_acquisition(ismrmrd.Acquisition.from_array(data[0]))
    ds.close()
    ds = ismrmrd.Dataset(str(path), "dataset", create_if_needed=False)
    assert same_bits(ds.read_acquisition(0).data, data[0])
    ds.close()
    got, attrs = native.read_ismrmrd(str(path))
    assert same_bits(got[0], data[0])
    assert list(attrs["channel_ids"]) == list(range(data[0].shape[0]))


def test_shepp_logan_generator_matches_ismrmrd_python(tmp_path):
    tool = shutil.which("ismrmrd_generate_cartesian_shepp_logan")
    if tool is None:
        pytest.skip("ismrmrd_generate_cartesian_shepp_logan is not installed")
    ismrmrd = pytest.importorskip("ismrmrd")
    path = tmp_path / "sl.h5"
    subprocess.run([tool, "-o", str(path)], check=True, capture_output=True)
    ds = ismrmrd.Dataset(str(path), "dataset", create_if_needed=False)
    acqs = [ds.read_acquisition(i) for i in range(ds.number_of_acquisitions())]
    ds.close()
    want = [a.data[:, a.discard_pre : a.number_of_samples - a.discard_post] for a in acqs
            if oracle_keeps(a)]  # fmt: skip
    assert same_bits(native.read_ismrmrd(str(path))[0], np.stack(want))


# ---- corrupt input: raise in a child, never panic, never allocate the declared size ------------

_PROBE = textwrap.dedent(
    """
    import re, sys, spectramr_native as n
    try:
        n.read_ismrmrd(sys.argv[1])
    except Exception as e:
        out = "RAISED " + type(e).__name__ + " " + str(e)[:300]
    else:
        out = "RETURNED"
    hwm = re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]
    print(hwm, out)
    """
)
RSS_LIMIT_KIB = 400 * 1024


def _raises_small(path, exc, match=""):
    r = subprocess.run([sys.executable, "-c", _PROBE, str(path)], capture_output=True, text=True,
                       timeout=120)  # fmt: skip
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    hwm, out = r.stdout.strip().split(" ", 1)
    assert out.startswith(f"RAISED {exc}") and match in out, out
    assert int(hwm) < RSS_LIMIT_KIB, f"peak RSS {int(hwm) // 1024} MiB: {out}"


def _patched(tmp_path, name, ns=NS, **fields):
    """A one-acquisition contiguous file whose row 0 head fields (and data vlen count) are
    overwritten in place on disk, after h5py wrote a valid file."""
    acq = acquisitions(rows=[((), 0, 0)], ns=ns, td=0)
    path = write(tmp_path / f"{name}.h5", *acq)
    with h5py.File(path, "r") as f:
        ds = f["dataset/data"]
        base, ftype = ds.id.get_offset(), ds.id.get_type()
        names = [ftype.get_member_name(i).decode() for i in range(ftype.get_nmembers())]
        data_off = ftype.get_member_offset(names.index("data"))
        head_off = ftype.get_member_offset(names.index("head"))
    raw = bytearray(path.read_bytes())
    for field, value in fields.items():
        if field == "data_count":
            raw[base + data_off : base + data_off + 4] = np.uint32(value).tobytes()
            continue
        off = base + head_off + HEAD_DT.fields[field][1]
        b = np.asarray(value, HEAD_DT.fields[field][0].base).tobytes()
        raw[off : off + len(b)] = b
    path.write_bytes(bytes(raw))
    return path


def test_truncated_file_raises(mixed, tmp_path):
    raw = mixed[0].read_bytes()
    cut = tmp_path / "cut.h5"
    cut.write_bytes(raw[: len(raw) // 2])
    _raises_small(cut, "OSError")


def test_declared_payload_beyond_the_file_raises(tmp_path):
    big = 2 * 65535 * 1024  # the largest legal acquisition: 512 MiB of floats
    path = _patched(tmp_path, "big", number_of_samples=65535, active_channels=1024,
                    channel_mask=np.full(16, np.uint64(2**64 - 1)), data_count=big)  # fmt: skip
    _raises_small(path, "OSError", "payload bytes")


def test_samples_times_channels_beyond_the_mask_raises(tmp_path):
    path = _patched(tmp_path, "ovf", number_of_samples=65535, active_channels=65535,
                    data_count=2**32 - 1)  # fmt: skip
    _raises_small(path, "ValueError", "channel mask")


def test_an_unset_channel_mask_reads_as_all_active_channels(tmp_path):
    set_path = _patched(tmp_path, "mask_set")
    zero_path = _patched(tmp_path, "mask0", channel_mask=np.zeros(16, np.uint64))
    want, want_attrs = native.read_ismrmrd(str(set_path))
    got, attrs = native.read_ismrmrd(str(zero_path))
    assert same_bits(got, want)
    # The fixture's own mask names channels with a gap; an unset one counts from zero.
    assert list(attrs["channel_ids"]) == list(range(len(want_attrs["channel_ids"])))


def test_a_mask_that_disagrees_with_active_channels_raises(tmp_path):
    one = np.zeros(16, np.uint64)
    one[0] = 1
    path = _patched(tmp_path, "mask1", channel_mask=one)
    _raises_small(path, "ValueError", "sets 1 channels")


def test_zero_active_channels_raises(tmp_path):
    path = _patched(tmp_path, "nc0", active_channels=0, channel_mask=np.zeros(16, np.uint64))
    _raises_small(path, "ValueError", "active_channels 0")


def test_vlen_count_disagreeing_with_the_header_raises(tmp_path):
    _raises_small(_patched(tmp_path, "cnt", data_count=7), "ValueError", "differ")


def test_heap_object_shorter_than_its_reference_raises(tmp_path):
    # Header and count agree on 48 samples and fit the file, but the stored object holds 24.
    path = _patched(tmp_path, "short", number_of_samples=48, data_count=2 * 48 * NC)
    _raises_small(path, "OSError", "holds")


def test_heap_collection_beyond_the_file_raises(tmp_path):
    # 512 samples x 3 channels (12 KiB) sit in their own collection, apart from the xml's.
    path = _patched(tmp_path, "gcol", ns=512)
    raw = bytearray(path.read_bytes())
    at = [m.start() for m in re.finditer(b"GCOL", raw)]
    big = [a for a in at if int.from_bytes(raw[a + 8 : a + 16], "little") > 8 * 1024]
    assert len(big) == 1, at
    raw[big[0] + 8 : big[0] + 16] = (1 << 40).to_bytes(8, "little")
    path.write_bytes(bytes(raw))
    _raises_small(path, "OSError", "declares")


def test_a_corrupt_trajectory_raises_before_the_output_is_written(tmp_path):
    path = write(tmp_path / "traj.h5", *acquisitions(rows=[((), 0, 0)]))
    shape = native.read_ismrmrd(str(path))[0].shape
    with h5py.File(path, "r") as f:
        ds = f["dataset/data"]
        base, ftype = ds.id.get_offset(), ds.id.get_type()
        names = [ftype.get_member_name(i).decode() for i in range(ftype.get_nmembers())]
        traj_off = ftype.get_member_offset(names.index("traj"))
    raw = bytearray(path.read_bytes())
    # The trajectory's vlen is (count u32, collection address u64, object index u32).
    at = base + traj_off + 12
    raw[at : at + 4] = np.uint32(60000).tobytes()
    path.write_bytes(bytes(raw))
    out = np.full(shape, complex(np.nan, np.nan), np.complex64)
    with pytest.raises(OSError, match="heap object 60000"):
        native.read_ismrmrd_into(str(path), None, out)
    assert np.isnan(out.view(np.float32)).all()


def test_missing_xml_raises(tmp_path):
    path = write(tmp_path / "noxml.h5", *acquisitions(), xml=None)
    _raises_small(path, "ValueError")
    with h5py.File(path, "a") as f:  # named explicitly, still no xml
        f["dataset"].attrs["x"] = 1
    with pytest.raises(ValueError, match="xml"):
        native.read_ismrmrd(str(path), group="dataset")


# ---- thread-count independence and fork safety -------------------------------------------------

_DIGEST = "import hashlib, sys, spectramr_native as n; a, r = n.read_ismrmrd(sys.argv[1]); print(hashlib.sha256(a.tobytes() + r['trajectory'].tobytes()).hexdigest())"


def test_one_and_many_threads_give_the_same_bytes(mixed):
    digests = set()
    for t in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": t}
        r = subprocess.run([sys.executable, "-c", _DIGEST, str(mixed[0])], env=env,
                           capture_output=True, text=True, timeout=120, check=True)  # fmt: skip
        digests.add(r.stdout.strip())
    assert len(digests) == 1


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


# ---- the retired Python reader's blind spot, pinned ---------------------------------------------


def test_python_reader_keeps_noise_and_calibration_lines(mixed):
    """`IsmrmrdStrategy._read_acquisitions` applies no flag, discard or channel-mask rule: on the
    mixed file it returns every row uncropped, noise and calibration included. The native
    reader returns the five imaging rows cropped by discard."""
    strategies = pytest.importorskip("spectramr.data.io_strategies")
    path, (_, data, _) = mixed
    py = strategies.IsmrmrdStrategy().load(str(path))["kspace"].numpy()
    assert py.shape == (len(ROWS), NC, NS)
    assert same_bits(py[0], data[0])  # the noise measurement, as imaging k-space
    assert same_bits(py[1], data[1])  # parallel calibration without the imaging flag
    out, _ = native.read_ismrmrd(str(path))
    assert out.shape == (5, NC, 20)
