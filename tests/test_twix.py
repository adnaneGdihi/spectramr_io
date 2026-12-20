"""Native TWIX reader against twixtools on synthetic VD/VE and VB files.

No real scanner file is available (see `spectramr_io.testing.twix`), so every comparison is against the
oracle library reading the same bytes: the imaging lines bitwise, their counters, flags and
timestamps, the protocol scalars, and the selection and error rules.
"""

import os
import time

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
twixtools = pytest.importorskip("twixtools", reason="oracle: pip install --target <dir> twixtools")

from spectramr_io.testing import twix as synth
from spectramr_io.testing.twix import Line, imaging


def _scenario():
    """Two measurements: a noise-adjust-like first one, then the imaging one with every class."""
    first = [imaging(2, 8, seed=10), imaging(2, 8, seed=11), Line(flags=("acqend",))]
    second = [
        Line(flags=("noise",), data=np.ones((2, 8), np.complex64)),
        Line(flags=("phascor",), data=np.ones((4, 32), np.complex64)),
        imaging(4, 32, seed=21, ids=(9, 4, 2, 7)),
        Line(flags=("sync",)),
        Line(flags=("rtfeedback",), data=np.ones((4, 32), np.complex64)),
        imaging(4, 32, seed=22, flags=("patref", "patref_image")),
        Line(flags=("patref",), data=np.ones((4, 32), np.complex64)),
        imaging(4, 32, seed=23, flags=("lastscan",)),
        Line(flags=("other",), data=np.ones((4, 32), np.complex64)),
        imaging(4, 32, seed=24),
        Line(flags=("acqend",)),
    ]
    return [first, second]


@pytest.fixture(scope="module")
def vd_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("twix") / "vd.dat"
    synth.write_twix(p, _scenario(), vd=True)
    return p


@pytest.fixture(scope="module")
def vb_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("twix") / "vb.dat"
    lines = [imaging(4, 16, seed=s) for s in range(5)] + [Line(flags=("acqend",))]
    synth.write_twix(p, [lines], vd=False)
    return p


def _oracle_imaging(path, measurement=-1):
    scan = twixtools.read_twix(str(path), verbose=False, parse_pmu=False, parse_geometry=False)[
        measurement
    ]
    return scan, [m for m in scan["mdb"] if m.is_image_scan()]


def _oracle_stack(path, measurement=-1):
    _, mdbs = _oracle_imaging(path, measurement)
    return np.stack([m.data for m in mdbs]).astype(np.complex64)


@pytest.mark.parametrize("name", ["vd_file", "vb_file"])
def test_imaging_lines_match_twixtools_bitwise(name, request):
    path = request.getfixturevalue(name)
    arr, attrs = native.read_twix(str(path))
    want = _oracle_stack(path)
    assert arr.dtype == np.complex64 and arr.shape == want.shape
    assert np.array_equal(arr, want)
    assert attrs["imaging_line_index"].tolist() == list(range(len(want)))


def test_per_line_record_matches_oracle_headers(vd_file):
    _, attrs = native.read_twix(str(vd_file))
    _, mdbs = _oracle_imaging(vd_file)
    fields = [
        "Lin",
        "Ave",
        "Sli",
        "Par",
        "Eco",
        "Phs",
        "Rep",
        "Set",
        "Seg",
        "Ida",
        "Idb",
        "Idc",
        "Idd",
        "Ide",
    ]
    want_counters = np.array([[getattr(m.mdh.Counter, f) for f in fields] for m in mdbs])
    assert np.array_equal(attrs["line_counters"].astype(np.int64), want_counters)
    assert attrs["line_counter_names"] == tuple(fields)
    want_flags = np.array([int(m.mdh.EvalInfoMask) for m in mdbs], np.uint64)
    assert np.array_equal(attrs["line_flags"], want_flags)
    assert np.array_equal(attrs["line_scan_counter"], [int(m.mdh.ScanCounter) for m in mdbs])
    assert np.array_equal(attrs["line_timestamp"], [int(m.mdh.TimeStamp) for m in mdbs])


def test_channel_ids_match_oracle(vd_file):
    _, attrs = native.read_twix(str(vd_file))
    _, mdbs = _oracle_imaging(vd_file)
    ids = attrs["line_channel_ids"]
    assert ids.shape[0] == len(mdbs)
    for i, m in enumerate(mdbs):
        assert ids[i].tolist() == [int(c.ChannelId) for c in m.channel_hdr]


def test_vb_channel_ids_are_the_block_headers(vb_file):
    _, attrs = native.read_twix(str(vb_file))
    assert attrs["line_channel_ids"].tolist() == [list(range(4))] * 5


def test_protocol_scalars_match_twixtools(vd_file):
    _, attrs = native.read_twix(str(vd_file))
    scan, _ = _oracle_imaging(vd_file)
    mv = scan["hdr"]["MeasYaps"]
    assert attrs["base_resolution"] == mv["sKSpace"]["lBaseResolution"]
    assert attrs["readout_fov_mm"] == pytest.approx(mv["sSliceArray"]["asSlice"][0]["dReadoutFOV"])
    assert attrs["phase_fov_mm"] == pytest.approx(mv["sSliceArray"]["asSlice"][0]["dPhaseFOV"])
    assert attrs["tr_us"] == mv["alTR"][0]
    assert attrs["te_us"] == mv["alTE"][0]
    assert attrs["flip_deg"] == pytest.approx(mv["adFlipAngleDegree"][0])
    assert attrs["field_strength_t"] == pytest.approx(mv["sProtConsistencyInfo"]["flNominalB0"])
    assert attrs["protocol_channels"] is None
    assert attrs["format"] == "VD/VE"


def test_line_classes_count_every_line(vd_file):
    _, attrs = native.read_twix(str(vd_file))
    counts = attrs["lines"]
    # measurement 1 (the default): 4 imaging, 1 noise, 1 phascor, 1 sync, 1 feedback, 1 patref,
    # 1 other; ACQEND ends the walk.
    assert counts["imaging"] == 4
    assert (counts["noise"], counts["phascor"], counts["sync"], counts["feedback"]) == (1, 1, 1, 1)
    assert (counts["patref"], counts["other"], counts["acqend"]) == (1, 1, 1)


def test_measurement_key_selects_an_index(vd_file):
    arr0, attrs0 = native.read_twix(str(vd_file), key="0")
    arr1, attrs1 = native.read_twix(str(vd_file))
    assert attrs0["measurement"] == 0 and attrs1["measurement"] == 1
    assert attrs0["n_measurements"] == 2
    assert np.array_equal(arr0, _oracle_stack(vd_file, measurement=0))
    assert arr0.shape == (2, 2, 8) and arr1.shape == (4, 4, 32)


def test_selection_matches_numpy_indexing(vd_file):
    full, _ = native.read_twix(str(vd_file))
    sel, _ = native.read_twix(str(vd_file), selector=(slice(1, None, 2), slice(None), slice(3, 9)))
    assert np.array_equal(sel, full[1::2, :, 3:9])
    one, _ = native.read_twix(str(vd_file), selector=(-1,))
    assert np.array_equal(one, full[-1])
    rev, _ = native.read_twix(
        str(vd_file), selector=(slice(None, None, -1), 0, slice(None, None, 4))
    )
    assert np.array_equal(rev, full[::-1, 0, ::4])


def test_read_into_matches_read(vd_file):
    want, _ = native.read_twix(str(vd_file), selector=(slice(0, 3),))
    out = np.empty(want.shape, np.complex64)
    attrs = native.read_twix_into(str(vd_file), None, out, selector=(slice(0, 3),))
    assert np.array_equal(out, want)
    assert attrs["format"] == "VD/VE"


def test_read_into_rejects_wrong_shape(vd_file):
    with pytest.raises(ValueError, match="out must be"):
        native.read_twix_into(str(vd_file), None, np.empty((4, 4, 31), np.complex64))


def test_ragged_imaging_lines_raise(tmp_path):
    p = tmp_path / "ragged.dat"
    synth.write_twix(p, [[imaging(2, 8, seed=1), imaging(2, 16, seed=2), Line(flags=("acqend",))]])
    with pytest.raises(NotImplementedError, match="ragged"):
        native.read_twix(str(p))


def test_packed_readout_raises(tmp_path):
    p = tmp_path / "packed.dat"
    bad = imaging(2, 8, seed=1, dma=192 + 2 * (32 + 64) + 5)  # 5 bytes past one ADC per channel
    synth.write_twix(p, [[bad, Line(flags=("acqend",))]])
    with pytest.raises(NotImplementedError, match="packed readout"):
        native.read_twix(str(p))


def test_missing_acqend_raises(tmp_path):
    p = tmp_path / "noend.dat"
    synth.write_twix(p, [[imaging(2, 8, seed=1)]])
    with pytest.raises(ValueError, match="ACQEND"):
        native.read_twix(str(p))


def test_measurement_key_out_of_range_raises(vd_file):
    with pytest.raises(IndexError, match="out of range"):
        native.read_twix(str(vd_file), key="7")


def test_fork_child_reads_the_same_bytes(vd_file):
    want, _ = native.read_twix(str(vd_file))
    pid = os.fork()
    if pid == 0:  # child: exit 0 only when the read matches the parent's
        code = 0
        try:
            got, _ = native.read_twix(str(vd_file))
            code = 0 if np.array_equal(got, want) else 3
        except BaseException:
            code = 4
        os._exit(code)
    deadline = time.monotonic() + 60
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            pytest.fail("forked child did not finish within 60 s")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0


def test_reads_are_repeatable(vd_file):
    a, _ = native.read_twix(str(vd_file))
    b, _ = native.read_twix(str(vd_file))
    assert np.array_equal(a, b)


def test_synthetic_writer_matches_documented_layouts(tmp_path):
    p = tmp_path / "vb.dat"
    synth.write_twix(p, [[imaging(1, 4, seed=1), Line(flags=("acqend",))]], vd=False)
    assert os.path.getsize(p) >= 10000  # VB detection needs hdr_len >= 10000
