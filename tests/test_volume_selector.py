"""MetaImage, NRRD and GIPL selections equal the whole read then indexed, bit for bit.

A selector is NumPy basic indexing of the file's axes, as for NIfTI and npy: ints, slices (any step)
and Ellipsis in any position. The oracle is the array the file was written from. The reader cache is
set once per process, so the streamed (budget 0) and cached reads of a compressed body run in
children. The writers here need no other package, so CI runs this file.
"""

import gzip
import json
import pickle
import subprocess
import sys
import textwrap
import zlib

import numpy as np
import pytest
from _volume_writers import CODE, MET, NRRD_TYPE, _data, craft, write_mha, write_nrrd

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

SHAPES = [(6, 5), (5, 6, 7), (4, 5, 3, 3)]


def _gipl(path, arr, compress, big=True):
    craft(path, (*arr.shape, 1, 1)[:4], arr.dtype, arr.reshape(-1, order="F"))
    if compress:
        path.write_bytes(gzip.compress(path.read_bytes(), 6, mtime=0))
    return path


def _nrrd(path, arr, compress, big=False):
    encoding = "gzip" if compress else "raw"
    return write_nrrd(path, arr, big=big, encoding=encoding, byte_skip=8)


def _mha(path, arr, compress, big=False):
    return write_mha(path, arr, offset=(0,) * arr.ndim, big=big, compress=compress)


FORMATS = {"metaimage": _mha, "nrrd": _nrrd, "gipl": _gipl}
CASES = [
    (name, big, dtype.name)
    for name, dtypes in (("metaimage", MET), ("nrrd", NRRD_TYPE), ("gipl", CODE))
    for big in (False, True)
    for dtype in dtypes
    if big or name != "gipl"
]


def selectors(shape):
    n, last = len(shape), shape[-1]
    return [
        None,
        (),
        Ellipsis,
        (Ellipsis, 0),
        (Ellipsis, np.int64(-1)),
        (Ellipsis, slice(1, last)),
        (Ellipsis, slice(None, None, 2)),
        (Ellipsis, slice(last - 1, 0, -2)),
        (Ellipsis, slice(2, 2)),
        (slice(None, None, 2),),
        (slice(None, None, -1),),
        (slice(-100, 100, 3),),
        1,
        (-1, Ellipsis),
        (slice(1, -1), Ellipsis, 0),
        (slice(1, 3), slice(1, 4)),
        (0, Ellipsis, slice(None, None, -1)),
        (slice(None, None, -1),) * n,
        (slice(None),) * n,
        (0,) * n,
        (-1,) * n,
    ]


def _reader(name):
    return getattr(native, f"read_{name}")


PRELUDE = """
import json, pickle, sys, zlib
import numpy as np
import spectramr_io as native

def digest(a):
    return [a.dtype.str, list(a.shape), zlib.crc32(a.tobytes(order="F"))]

ARGS = pickle.loads(sys.stdin.buffer.read())
"""


def _digest(a):
    return [a.dtype.str, list(a.shape), zlib.crc32(a.tobytes(order="F"))]


def _child(body, args):
    """Run ``body`` after PRELUDE in a fresh interpreter; it prints one JSON line."""
    run = [sys.executable, "-c", PRELUDE + textwrap.dedent(body)]
    done = subprocess.run(
        run, input=pickle.dumps(args), capture_output=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr.decode()
    return json.loads(done.stdout)


def _same(got, want):
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    assert got.tobytes(order="F") == want.tobytes(order="F")


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(("name", "big", "dtype"), CASES)
def test_selection_equals_the_whole_read_indexed(tmp_path, name, big, dtype, compress):
    read, into = _reader(name), getattr(native, f"read_{name}_into")
    for shape in SHAPES:
        arr = _data(shape, dtype, seed=len(shape))
        p = str(FORMATS[name](tmp_path / f"v{len(shape)}", arr, compress, big))
        disk = (*shape, 1) if name == "gipl" and len(shape) == 2 else shape
        arr = arr.reshape(disk, order="F")
        _same(read(p)[0], arr)
        for sel in selectors(disk):
            want = np.asarray(arr[... if sel is None else sel])
            got, attrs = read(p, sel)
            _same(got, want)
            assert attrs["shape_on_disk"] == disk
            out = np.empty(want.shape, want.dtype, order="F")
            into(p, out, sel)
            _same(out, want)


@pytest.mark.parametrize("budget", [0, 1 << 20])
@pytest.mark.parametrize("name", FORMATS)
def test_streamed_and_cached_selections_agree(tmp_path, name, budget):
    # 40 KiB decoded: more than the stream's 8 KiB look-ahead.
    arr = _data((32, 40, 16), np.int16, seed=2)
    p = str(FORMATS[name](tmp_path / "v", arr, True))
    sels = [s for s in selectors(arr.shape) if s is not None and s != ()]
    got = _child(
        """
        path, reader, sels, budget = ARGS
        native.reader_cache_configure(budget)
        got = [digest(getattr(native, reader)(path, s)[0]) for s in sels]
        print(json.dumps([got, native.reader_cache_stats()["misses"]]))
        """,
        (p, f"read_{name}", sels, budget),
    )
    if name == "gipl":
        arr = _reader(name)(p)[0]
    assert got == [[_digest(np.asarray(arr[s])) for s in sels], 1 if budget else 0]


@pytest.mark.parametrize("name", FORMATS)
def test_a_streamed_selection_stops_near_its_last_byte(tmp_path, name):
    # The stream is cut in its last quarter: a selection from the first half does not need it.
    arr = _data((64, 64, 32), np.int16, seed=4)
    p = FORMATS[name](tmp_path / "v", arr, True)
    raw = p.read_bytes()
    cut = len(raw) * 3 // 4
    p.write_bytes(raw[:cut] + bytes(len(raw) - cut))
    want, error = _child(
        """
        path, reader = ARGS
        native.reader_cache_configure(0)
        read = getattr(native, reader)
        first = digest(read(path, (slice(None, None, 2), 3, slice(0, 9, 4)))[0])
        try:
            read(path, (0,))
            error = None
        except ValueError as e:
            error = str(e)
        print(json.dumps([first, error]))
        """,
        (str(p), f"read_{name}"),
    )
    if name != "gipl":
        assert want == _digest(arr[::2, 3, 0:9:4])
    assert error is not None


def _io_of(path, reader, sel):
    """Bytes and read calls one selection costs, from /proc/self/io in a child."""
    return _child(
        """
        path, reader, sel = ARGS
        read = getattr(native, reader)
        read(path, (0, 0, 0))
        def counts():
            with open("/proc/self/io") as f:
                rows = dict(line.split(": ") for line in f)
            return int(rows["rchar"]), int(rows["syscr"])
        base, idle = counts(), counts()
        read(path, sel)
        end = counts()
        print(json.dumps([end[k] - idle[k] - (idle[k] - base[k]) for k in (0, 1)]))
        """,
        (str(path), reader, sel),
    )


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("n", [5000, 40000])
def test_strided_lines_of_every_length_and_gap(tmp_path, n, compress):
    # On float32: lines above the 4 KiB group limit and above the 64 KiB line limit, and steps
    # whose gap is above 4 KiB, take different read paths; each is also read as .npy.
    arr = _data((n, 3, 2), np.float32, seed=7)
    p = str(_mha(tmp_path / "v.mha", arr, compress, True))
    q = str(tmp_path / "v.npy")
    np.save(q, np.asfortranarray(arr))
    steps = [slice(None, None, k) for k in (2, -1, -3, 1500, -1500)] + [slice(n - 2, 5, -2)]
    sels = [
        (s, *rest) for s in steps for rest in ((), (slice(None, None, -1),), (1,), (Ellipsis, 1))
    ]
    got = _child(
        """
        p, q, sels, budget = ARGS
        native.reader_cache_configure(budget)
        mha = [digest(native.read_metaimage(p, s)[0]) for s in sels]
        print(json.dumps([mha, [digest(native.read_npy(q, None, s)[0]) for s in sels]]))
        """,
        (p, q, sels, 0),
    )
    want = [_digest(arr[s]) for s in sels]
    assert got == [want, want]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/io")
@pytest.mark.parametrize("name", FORMATS)
def test_a_raw_file_is_read_only_where_selected(tmp_path, name):
    p = FORMATS[name](tmp_path / "v", _data((128, 128, 64), np.int16, seed=5), False)  # 2 MiB
    header, reader = 16 << 10, f"read_{name}"
    # Two planes 60 apart: 64 KiB selected inside a 1.9 MiB cover.
    assert _io_of(p, reader, (Ellipsis, slice(1, 62, 60)))[0] <= (64 << 10) + header
    # One 256-byte row in each of 64 planes.
    assert _io_of(p, reader, (slice(None), 7))[0] <= (16 << 10) + header
    # A reversed first axis is 524288 one-element runs, grouped 4096 to a read.
    assert _io_of(p, reader, (slice(None, None, -1), slice(0, 64)))[1] < 200


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("name", FORMATS)
def test_out_of_range_and_malformed_selectors_raise(tmp_path, name, compress):
    read = _reader(name)
    p = str(FORMATS[name](tmp_path / "v", _data((4, 5, 6), np.int16), compress))
    for sel in [(4,), (0, -6), (Ellipsis, 6), (0, 0, 0, 0), (Ellipsis, Ellipsis)]:
        with pytest.raises(IndexError):
            read(p, sel)
    for sel in [(0, 1.5), (Ellipsis, True), (None, 0), [0, 1], (np.array([0, 1]),), "a"]:
        with pytest.raises(ValueError, match="selector"):
            read(p, sel)
    with pytest.raises(ValueError, match="zero"):
        read(p, (slice(None, None, 0),))
