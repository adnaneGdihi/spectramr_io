"""Reads large enough to be split over threads return the stored values, position by position."""

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import twix as synth
from spectramr_io.testing.twix import Line, imaging


@pytest.fixture(scope="module")
def twix_long(tmp_path_factory):
    """4 MiB of imaging lines, every seventh followed by a noise line that breaks a batch."""
    lines, data = [], []
    for i in range(520):
        line = imaging(8, 128, seed=i)
        lines.append(line)
        data.append(line.data)
        if i % 7 == 0:
            lines.append(Line(flags=("noise",), data=np.ones((8, 128), np.complex64)))
    path = tmp_path_factory.mktemp("par") / "long.dat"
    synth.write_twix(path, [[*lines, Line(flags=("acqend",))]], vd=True)
    return path, np.stack(data)


@pytest.mark.parametrize(
    "sel", [None, (slice(None, None, 2),), (slice(None, None, -1), slice(1, 8, 3), slice(5, 120))]
)
def test_twix_long_read(twix_long, sel):
    path, data = twix_long
    got, attrs = native.read_twix(str(path), selector=sel)
    assert np.array_equal(got, data if sel is None else data[sel])
    picked = np.arange(len(data))[sel[0] if sel else slice(None)]
    ids = attrs["line_channel_ids"]
    assert ids.shape == (len(picked), 8) and (ids == ids[0]).all()


def test_ismrmrd_long_read(tmp_path):
    ismrmrd = pytest.importorskip("spectramr_io.testing.ismrmrd")
    pytest.importorskip("h5py")
    rows = [((), 4, 8)] * 200
    heads, data, traj = ismrmrd.acquisitions(rows, ns=1024, nc=4, channels=(0, 1, 2, 3))
    path = ismrmrd.write(tmp_path / "long.h5", heads, data, traj)
    want = np.stack(data)[:, :, 4:1016]
    got, _ = native.read_ismrmrd(str(path))
    assert np.array_equal(got, want)
    sel = (slice(3, None, 2), slice(1, 3), slice(7, 900))
    got, _ = native.read_ismrmrd(str(path), selector=sel)
    assert np.array_equal(got, want[sel])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_mat_long_complex_read(tmp_path, dtype):
    sio = pytest.importorskip("scipy.io")
    n = 700_000
    want = (np.arange(3 * n) + 1j * np.arange(3 * n)[::-1]).astype(dtype).reshape(3, n)
    sio.savemat(tmp_path / "long.mat", {"x": want})
    got, _ = native.read_mat(str(tmp_path / "long.mat"), "x")
    assert got.dtype == dtype and np.array_equal(got, want)
