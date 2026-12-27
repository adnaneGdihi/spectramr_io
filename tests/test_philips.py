"""Philips .list/.data reader on files written from the published description.

No scanner export has been read: the known answer is the array each test writes.
"""

import subprocess
import sys

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import philips as synth
from spectramr_io.testing.philips import Vectors


def _v(channels, samples, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((2, channels, samples))
    return (v[0] + 1j * v[1]).astype(np.complex64)


def _scan(tmp_path):
    """Noise, then 2 dynamics x 3 slices x 8 lines in a shuffled order, with a correction line."""
    order = np.random.default_rng(3).permutation(48)
    grid = np.stack([_v(4, 16, s) for s in range(48)]).reshape(2, 3, 8, 4, 16)
    lines = [Vectors(_v(4, 100, 99), typ="NOI", channels=(0, 1, 4, 5))]
    for n in order:
        d, s, y = np.unravel_index(n, (2, 3, 8))
        labels = {"dyn": d, "loca": s, "ky": y - 4, "kz": -2, "sign": -1 if y % 2 else 1}
        lines.append(Vectors(grid[d, s, y], channels=(0, 1, 4, 5), labels=labels))
        if n == 7:
            lines.append(Vectors(_v(4, 16, 98), typ="PHX", channels=(0, 1, 4, 5)))
    return grid, lines, synth.write_list_data(tmp_path / "raw_001", lines)


def test_line_labels_sort_the_vectors_into_kspace(tmp_path):
    grid, _, path = _scan(tmp_path)
    got, a = sio.load(path)
    assert got.dtype == np.complex64 and got.shape == (48, 4, 16)
    out = np.zeros_like(grid)
    out[a["repetition"], a["slice"], a["kspace_encode_step_1"]] = got
    np.testing.assert_array_equal(out, grid)
    assert a["channel_ids"] == [0, 1, 4, 5] and a["kspace_center_step"] == (4, 2)
    assert a["vectors"] == {"NOI": 4, "STD": 192, "PHX": 4}
    np.testing.assert_array_equal(a["is_reverse"], a["ky"] % 2 == 1)
    assert a["kx"] is None and a["kx_range"] == (-8, 7)
    assert ("kx_oversample_factor", (0, 0, 0), "2.0000") in a["general_info"]


def test_other_vector_types_by_key_and_by_any_name_of_the_pair(tmp_path):
    _, lines, path = _scan(tmp_path)
    for p in (path, path.with_suffix(".data"), path.with_suffix("")):
        got, a = sio.read_philips(p, key="NOI")
        np.testing.assert_array_equal(got[0], lines[0].data)
        assert a["vector_type"] == "NOI" and got.shape == (1, 4, 100)
    with pytest.raises(KeyError, match="PHX"):
        sio.read_philips(path, key="NAV")
    for old, new in ((".list", ".LIST"), (".data", ".DATA")):
        path.with_suffix(old).rename(path.with_suffix(new))
    assert sio.load(path.with_suffix(".LIST")).array.shape == (48, 4, 16)


def test_selection_matches_numpy_indexing(tmp_path):
    path = _scan(tmp_path)[2]
    full = sio.read_philips(path)[0]
    for sel in [
        (slice(40, None, -7), slice(1, 3), slice(None, None, 3)),
        (5, 2),
        (Ellipsis, -1),
        (slice(0, 0),),
    ]:
        np.testing.assert_array_equal(sio.read_philips(path, selector=sel)[0], full[sel])
    out = np.empty_like(full)
    sio.read_philips_into(path, None, out)
    np.testing.assert_array_equal(out, full)


def test_spectroscopy_columns(tmp_path):
    lines = [Vectors(_v(1, 8, k), labels={"kx": k, "kz": 2 * k, "aver": k}) for k in range(3)]
    path = synth.write_list_data(tmp_path / "s", lines, columns=synth.SPECTROSCOPY)
    a = sio.read_philips(path)[1]
    assert a["kx"].tolist() == [0, 1, 2] and a["kz"].tolist() == [0, 2, 4]
    assert a["average"].tolist() == [0, 1, 2]


def test_a_dropped_row_and_ragged_vectors_are_refused(tmp_path):
    lines = [Vectors(_v(3, 8, k), labels={"ky": k}) for k in range(4)]
    path = synth.write_list_data(tmp_path / "a", lines)
    rows = path.read_text().splitlines(keepends=True)
    first = next(i for i, r in enumerate(rows) if r.lstrip().startswith("STD"))
    path.write_text("".join(rows[: first + 4] + rows[first + 5 :]))
    with pytest.raises(NotImplementedError, match="ragged STD lines: line 1"):
        sio.read_philips(path)
    lines[2] = Vectors(_v(3, 9, 0), labels={"ky": 2})
    with pytest.raises(NotImplementedError, match="ragged STD vectors"):
        sio.read_philips(synth.write_list_data(tmp_path / "b", lines))


@pytest.mark.parametrize("suffix", ["raw", "lab", "sin"])
def test_the_packed_format_is_refused_with_the_way_out(tmp_path, suffix):
    with pytest.raises(NotImplementedError, match="ISMRMRD"):
        sio.read_philips(tmp_path / f"a.{suffix}")


HOSTILE = [
    {"size": 2**62},
    {"size": 2**64},
    {"size": -8},
    {"size": 0},
    {"size": 12},
    {"offset": 2**64 - 8},
    {"offset": 8},
    {"ky": 10**12},
    {"chan": "x"},
    {"typ": "STD extra"},
]


def test_hostile_index_rows_raise_in_bounded_memory(tmp_path):
    probe = (
        "import sys, spectramr_io as n\n"
        "for p in sys.argv[1:]:\n"
        "    try:\n        n.read_philips(p)\n        print('RETURNED')\n"
        "    except ValueError as e:\n        print('RAISED', e)\n"
        "print(next(l.split()[1] for l in open('/proc/self/status') if l.startswith('VmHWM')))\n"
    )
    paths = []
    for i, bad in enumerate(HOSTILE):
        row = {"typ": "STD", "size": 64, "offset": 0, **bad}
        paths.append(tmp_path / f"{i}.list")
        paths[-1].write_text(synth.list_text([row]))
        paths[-1].with_suffix(".data").write_bytes(bytes(64))
    r = subprocess.run(
        [sys.executable, "-c", probe, *map(str, paths)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    *results, rss = r.stdout.strip().splitlines()
    assert len(results) == len(HOSTILE) and all(v.startswith("RAISED") for v in results), results
    assert int(rss) < 300 * 1024


def test_truncated_and_foreign_files_raise(tmp_path):
    path = _scan(tmp_path)[2]
    data = path.with_suffix(".data")
    whole = data.read_bytes()
    for n in (0, 8, len(whole) - 1):
        data.write_bytes(whole[:n])
        with pytest.raises(ValueError):
            sio.read_philips(path)
    data.write_bytes(whole)
    text = path.read_bytes()
    for blob in (b"", bytes(range(256)) * 64, text.replace(b"# typ mix", b"# tip mix")):
        path.write_bytes(blob)
        with pytest.raises((ValueError, KeyError)):
            sio.read_philips(path)
