"""The native ISMRMRD reader against ismrmrd-python as the oracle: writing, reading, the generators and the reader's blind spot."""

import shutil
import subprocess

import numpy as np
import pytest
from ismrmrd_helpers import (
    AVAIL,
    CHANNELS,
    NC,
    NS,
    ROWS,
    XML,
    acquisitions,
    oracle_keeps,
    same_bits,
)

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_native predates read_ismrmrd", allow_module_level=True)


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
