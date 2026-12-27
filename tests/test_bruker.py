"""Bruker ParaVision raw reader on files written from the documented layout.

No scanner file has been read: the known answer is the array each test writes.
"""

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import bruker as synth
from spectramr_io.testing.bruker import Raw


def _scan(lines, channels, samples, seed=0, high=30000):
    rng = np.random.default_rng(seed)
    v = rng.integers(-high, high, (2, lines, channels, samples))
    return (v[0] + 1j * v[1]).astype(np.complex64)


@pytest.mark.parametrize("kind", list(synth.RAW_TYPES))
@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_fid_samples_are_the_written_ones(tmp_path, kind, big, padded):
    data = _scan(7, 3, 50)
    path = synth.write_fid(tmp_path / "5", data, kind=kind, big=big, padded=padded)
    got, attrs = sio.read_bruker(path)
    assert got.dtype == np.complex64
    np.testing.assert_array_equal(got, data)
    assert (attrs["channels"], attrs["samples"], attrs["n_kept"]) == (3, 50, 7)
    assert attrs["imaging_line_index"].tolist() == list(range(7))


@pytest.mark.parametrize("store", ["STORE_32bit_signed", "STORE_64bit_float"])
def test_rawdata_job(tmp_path, store):
    data = _scan(6, 4, 32, seed=1)
    path = synth.write_rawdata(tmp_path / "5", data, store=store)
    got, attrs = sio.load(path)
    np.testing.assert_array_equal(got, data)
    assert attrs["sample_time_us"] == 20.0 and attrs["format"] == "rawdata.job0"
    assert attrs["software_version"] == "PV-360.3.6"
    assert attrs["line_order"] is None and attrs["kspace_encode_step_1"] is None


def test_eight_field_jobs_are_found_by_number(tmp_path):
    data = _scan(6, 1, 32, seed=2)
    jobs = Raw("( 2 )\n(64, 1, 0, 6, 101, 50000, 0, 6) (128, 1, 0, 9, 101, 50000, 0, 9)")
    acqp = {
        "ACQ_jobs": jobs,
        "ACQ_ScanPipeJobSettings": None,
        "ACQ_ReceiverSelectPerChan": None,
        "GO_raw_data_format": "GO_32BIT_SGN_INT",
        "ACQ_ReceiverSelect": Raw("( 4 )\nYes No No No"),
    }
    folder = synth.write_rawdata(tmp_path / "5", data, acqp=acqp).parent
    np.testing.assert_array_equal(sio.read_bruker(folder)[0], data)
    (folder / "rawdata.job0").rename(folder / "rawdata.job1")
    with pytest.raises(ValueError, match="declares 9 scans"):
        sio.read_bruker(folder, key="rawdata.job1")


def test_named_job(tmp_path):
    data = _scan(4, 2, 16, seed=3)
    jobs = Raw("( 1 )\n(32, 1, 0, 4, 101, 0, 4, 1, <Navigator>)")
    path = synth.write_rawdata(tmp_path / "5", data, acqp={"ACQ_jobs": jobs})
    path = path.rename(path.with_name("rawdata.Navigator"))
    got, attrs = sio.read_bruker(path)
    np.testing.assert_array_equal(got, data)
    assert attrs["sample_time_us"] is None
    with pytest.raises(KeyError, match="job0"):
        sio.read_bruker(path.rename(path.with_name("rawdata.job0")))


def _rare(tmp_path, **kw):
    """Echo trains of 4 over 8 lines, 3 slices, 2 repetitions, on a grid with a known answer."""
    steps = [-4, -2, 0, 2, -3, -1, 1, 3]
    order = [0, 2, 1]
    grid = _scan(2 * 3 * 8, 2, 16, seed=4).reshape(2, 3, 8, 2, 16)
    lines = [
        grid[rep, order[obj], steps[4 * shot + echo] + 4]
        for rep in range(2)
        for shot in range(2)
        for obj in range(3)
        for echo in range(4)
    ]
    acqp = {
        "ACQ_size": [32, 8],
        "ACQ_phase_factor": 4,
        "NI": 3,
        "NSLICES": 3,
        "NR": 2,
        "ACQ_obj_order": order,
        "ACQ_repetition_time": [2500.5],
        "ACQ_echo_time": [33.0],
        "ACQ_flip_angle": 90,
        "SW_h": 50000,
        "GRPDLY": 68.05,
        "ACQ_method": Raw("( 40 )\n<Bruker:RARE>"),
        **kw,
    }
    method = {"PVM_EncSteps1": steps, "PVM_EncMatrix": [16, 8], "PVM_Matrix": [16, 8]}
    method |= {"PVM_Fov": [40, 30.5]}
    return grid, synth.write_fid(tmp_path / "7", np.stack(lines), acqp=acqp, method=method)


def test_line_counters_sort_the_scans_into_kspace(tmp_path):
    grid, path = _rare(tmp_path)
    got, a = sio.read_bruker(path)
    out = np.zeros_like(grid)
    out[a["repetition"], a["slice"], a["kspace_encode_step_1"]] = got
    np.testing.assert_array_equal(out, grid)
    assert a["line_order"] == "PVM_EncSteps1" and a["kspace_center_step"] == (4, 0)
    np.testing.assert_array_equal(a["ky"], a["kspace_encode_step_1"].astype(int) - 4)
    assert not a["contrast"].any() and not a["kz"].any()


def test_protocol_names_are_those_of_the_other_raw_readers(tmp_path):
    _, a = sio.read_bruker(_rare(tmp_path)[1])
    assert (a["tr_us"], a["te_us"], a["flip_deg"]) == (2500500, 33000, 90.0)
    assert (a["readout_fov_mm"], a["phase_fov_mm"]) == (40.0, 30.5)
    assert a["encoded_matrix"] == (16, 8) and a["base_resolution"] == 16
    assert a["sample_time_us"] == 20.0 and a["group_delay_samples"] == 68.05
    assert a["method"] == "Bruker:RARE" and a["echo_train_length"] == 4
    assert "##$NR=2" in a["protocol_text"] and "##$PVM_Fov" in a["method_text"]


def test_echoes_of_one_slice_are_contrasts_and_a_mixture_is_left_open(tmp_path):
    acqp = {"NSLICES": 1, "ACQ_n_echo_images": 3, "ACQ_obj_order": [0, 1, 2]}
    a = sio.read_bruker(_rare(tmp_path / "a", **acqp)[1])[1]
    assert a["contrast"][:12].tolist() == [0] * 4 + [1] * 4 + [2] * 4 and not a["slice"].any()
    a = sio.read_bruker(_rare(tmp_path / "b", NSLICES=2)[1])[1]
    assert a["slice"] is None and a["contrast"] is None and a["object"] is not None


def test_3d_partitions_and_paired_steps(tmp_path):
    data = _scan(12, 1, 8, seed=5)
    acqp = {
        "ACQ_dim": 3,
        "ACQ_size": [16, 4, 3],
        "ACQ_dim_desc": Raw("( 3 )\nSpatial @2*(Spatial)"),
    }
    method = {"PVM_EncSteps1": [-2, -1, 0, 1], "PVM_EncSteps2": [0, -1, 1]}
    a = sio.read_bruker(synth.write_fid(tmp_path / "a", data, acqp=acqp, method=method))[1]
    assert a["kz"].tolist() == [0] * 4 + [-1] * 4 + [1] * 4
    assert a["ky"].tolist() == [-2, -1, 0, 1] * 3
    assert a["kspace_encode_step_2"].tolist() == [1] * 4 + [0] * 4 + [2] * 4
    y, z = [0, 1, -1, 2, -2], [0, 0, 1, -1, 2]
    method = {"PVM_EncGenSteps1": y, "PVM_EncGenSteps2": z}
    path = synth.write_rawdata(tmp_path / "b", data[:5], acqp={"ACQ_dim": 3}, method=method)
    a = sio.read_bruker(path)[1]
    assert a["ky"].tolist() == y and a["kz"].tolist() == z


@pytest.mark.parametrize(
    ("acqp", "method"),
    [
        ({"ACQ_scan_size": "ACQ_phase_factor_scans"}, {}),
        ({}, {"NPro": 8}),
        ({}, {"PVM_SpiralNbOfInterleaves": 8}),
        ({"ACQ_dim_desc": Raw("( 2 )\nSpectroscopic Spatial")}, {}),
    ],
)
def test_step_lists_are_not_applied_to_other_readouts(tmp_path, acqp, method):
    method = {"PVM_EncSteps1": [3, 2, 1, 0, -1, -2, -3, -4], **method}
    path = synth.write_fid(tmp_path / "5", _scan(8, 1, 8), acqp=acqp, method=method)
    a = sio.read_bruker(path)[1]
    assert a["line_order"] == "acquisition" and a["ky"] is None
    assert a["kspace_encode_step_1"].tolist() == list(range(8))


def test_selection_matches_numpy_indexing(tmp_path):
    data = _scan(9, 3, 20, seed=6)
    path = synth.write_fid(tmp_path / "5", data, big=True)
    for sel in [
        (slice(2, 8, 3), slice(None), slice(4, 15)),
        (slice(None, None, -1), 1, slice(None, None, 5)),
        (-1,),
        (Ellipsis, slice(None, None, -2)),
        (slice(4, 4),),
    ]:
        got, attrs = sio.load(path, selector=sel)
        np.testing.assert_array_equal(got, data[sel])
        lines = np.arange(9) if sel[0] is Ellipsis else np.arange(9)[sel[0]]
        assert attrs["imaging_line_index"].tolist() == np.atleast_1d(lines).tolist()
    out = np.empty((9, 3, 20), np.complex64)
    sio.read_bruker_into(path, None, out)
    np.testing.assert_array_equal(out, data)
    with pytest.raises(ValueError, match="out must"):
        sio.read_bruker_into(path, None, out[:, :2].copy())


def test_a_folder_names_its_raw_file(tmp_path):
    data = _scan(3, 1, 8)
    folder = synth.write_fid(tmp_path / "5", data).parent
    np.testing.assert_array_equal(sio.load(folder).array, data)
    (folder / "rawdata.job0").write_bytes(b"")
    with pytest.raises(ValueError, match="name one with key"):
        sio.read_bruker(folder)
    np.testing.assert_array_equal(sio.load(folder, key="fid").array, data)
    for key in ("../5/fid", "acqp", "rawdata./../fid"):
        with pytest.raises(KeyError):
            sio.read_bruker(folder, key=key)
    with pytest.raises(ValueError, match="path is a file"):
        sio.read_bruker(folder / "fid", key="fid")


def test_files_that_are_not_read_are_refused_by_name(tmp_path):
    data = _scan(3, 1, 8)
    path = synth.write_fid(tmp_path / "a", data, acqp={"AQ_mod": "qf"})
    with pytest.raises(NotImplementedError, match="qf"):
        sio.read_bruker(path)
    path = synth.write_fid(tmp_path / "b", data, acqp={"ACQ_size": None})
    with pytest.raises(NotImplementedError, match=r"rawdata\.job0"):
        sio.read_bruker(path)
    path = synth.write_rawdata(tmp_path / "c", data)
    text = (path.parent / "acqp").read_text()
    (path.parent / "acqp").write_text(text.replace("STORE_32bit_signed", "STORE_16bit"))
    with pytest.raises(NotImplementedError, match="STORE_16bit"):
        sio.read_bruker(path)
    path = synth.write_fid(tmp_path / "d", data)
    (path.parent / "acqp").unlink()
    with pytest.raises(ValueError, match="no acqp"):
        sio.read_bruker(path)
