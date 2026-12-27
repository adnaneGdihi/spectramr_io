"""GE P-file reader on files written from the published header lists (no scanner file has been read)."""

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import ge as synth

REVISIONS = [24.0, 25.001, 25.002, 25.003, 25.004, 26.0, 26.001, 26.002, 27.0, 27.001]
REVISIONS += [28.0, 28.002, 28.003, 29.1, 30.0, 30.1, 31.0]


def _data(shape=(3, 2, 5, 4, 16), seed=0):
    v = np.random.default_rng(seed).integers(-30000, 30000, (2, *shape))
    return (v[0] + 1j * v[1]).astype(np.complex64)


@pytest.mark.parametrize("revision", REVISIONS)
@pytest.mark.parametrize("point_size", [2, 4])
def test_frames_are_the_written_ones(tmp_path, revision, point_size):
    data = _data()
    path = synth.write_pfile(
        tmp_path / "P00512.7", data, revision=revision, point_size=point_size, first_receiver=2
    )
    got, a = sio.load(path)
    assert got.dtype == np.complex64
    np.testing.assert_array_equal(got, data.reshape(-1, 4, 16))
    out = np.zeros_like(data)
    out[a["slice"], a["contrast"], a["kspace_encode_step_1"]] = got
    np.testing.assert_array_equal(out, data)
    assert a["channel_ids"] == [2, 3, 4, 5] and a["sample_time_us"] == 16.0
    assert a["software_version"] == f"{revision:.3f}"


def test_selection_matches_numpy_indexing(tmp_path):
    path = synth.write_pfile(tmp_path / "P1.7", _data())
    full = sio.read_ge(path)[0]
    for sel in [(slice(28, 2, -5), 1), (Ellipsis, slice(3, 12, 4)), (-1, slice(1, 3))]:
        np.testing.assert_array_equal(sio.read_ge(path, selector=sel)[0], full[sel])
    out = np.empty_like(full)
    sio.read_ge_into(path, out)
    np.testing.assert_array_equal(out, full)


@pytest.mark.parametrize("revision", [7.0, 9.0, 11.0, 14.3, 16.0, 20.007, 23.0, 25.0, 28.001, 32.0])
def test_other_revisions_are_refused_by_name(tmp_path, revision):
    path = synth.write_pfile(tmp_path / "P1.7", _data(), rev=revision)
    with pytest.raises(NotImplementedError, match=rf"revision {revision:.3f}.*ISMRMRD"):
        sio.read_ge(path)


def test_scan_archives_and_multi_pass_files_are_refused(tmp_path):
    path = tmp_path / "ScanArchive.h5"
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(5000))
    with pytest.raises(NotImplementedError, match="ScanArchive"):
        sio.read_ge(path)
    with pytest.raises(NotImplementedError, match="passes"):
        sio.read_ge(synth.write_pfile(tmp_path / "P1.7", _data(), npasses=2))
    path = synth.write_pfile(tmp_path / "P2.7", _data(), dab=(0, 3, 4, 7, 0, 0, 0, 0))
    with pytest.raises(NotImplementedError, match="receiver groups"):
        sio.read_ge(path)


@pytest.mark.parametrize(
    "fields",
    [
        {"off_data": -1},
        {"off_data": 19996},
        {"nframes": -1},
        {"nframes": 0},
        {"nechoes": 3},
        {"frame_size": 65535},
        {"point_size": 8},
        {"dab": (5, 2, 0, 0, 0, 0, 0, 0)},
        {"dab": (0, -1, 0, 0, 0, 0, 0, 0)},
    ],
)
def test_hostile_headers_raise(tmp_path, fields):
    with pytest.raises(ValueError, match="P-file"):
        sio.read_ge(synth.write_pfile(tmp_path / "P1.7", _data(), **fields))


def test_a_huge_slice_count_and_cut_files_raise(tmp_path):
    path = synth.write_pfile(tmp_path / "P1.7", _data(), revision=30.0, nslices32=-1)
    with pytest.raises(ValueError, match="implies"):
        sio.read_ge(path)
    whole = synth.write_pfile(path, _data()).read_bytes()
    for blob in (b"", whole[:4000], whole[:-1], whole + b"\0", bytes(8000), b"\xff" * 8000):
        path.write_bytes(blob)
        with pytest.raises(ValueError):
            sio.read_ge(path)
