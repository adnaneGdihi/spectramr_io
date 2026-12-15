"""The reader cache: bit identity cold and warm, staleness after a rewrite, fork, budget, mutation.

The first ``reader_cache_configure`` of a process wins, so every scenario with a budget runs in
a fresh interpreter; this process turns the cache off (filtered HDF5 chunks are cached by default)
and reads uncached.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

from test_hdf5 import LAYOUTS, SELECTIONS, _data, _write  # noqa: E402
from test_metaimage import _data as _mha_data  # noqa: E402
from test_metaimage import write_mha  # noqa: E402
from test_nifti import _data as _nifti_data  # noqa: E402
from test_nifti import write as _write_nifti  # noqa: E402

PRELUDE = textwrap.dedent(
    """
    import hashlib, json, os, pickle, sys
    import numpy as np
    import spectramr_io as native

    def digest(a):
        tag = f"{a.dtype.str}{a.shape}{a.flags.f_contiguous}".encode()
        return hashlib.sha256(tag + a.tobytes(order="A")).hexdigest()

    def read(job):
        kind, path, key, sel = job
        if kind == "h5":
            return native.read_hdf5(path, key, sel)[0]
        if kind == "h5_into":
            shape = native.read_hdf5(path, key, sel)[0].shape
            out = np.empty(shape, np.complex64)
            native.read_hdf5_into(path, key, out, sel)
            return out
        return native.read_nifti(path, sel)[0]

    ARGS = pickle.loads(sys.stdin.buffer.read())
    """
)
# The reference reads of this process are uncached.
native.reader_cache_configure(0)
# One chunk of the column layout: (6, 3, 10, 1) complex64.
CHUNK = 6 * 3 * 10 * 1 * 8


def _digest(a: np.ndarray) -> str:
    tag = f"{a.dtype.str}{a.shape}{a.flags.f_contiguous}".encode()
    return hashlib.sha256(tag + a.tobytes(order="A")).hexdigest()


def _child(body: str, args: object = None, timeout: float = 120) -> dict:
    """Run ``body`` after PRELUDE in a fresh interpreter; it prints one JSON line last."""
    proc = subprocess.run(
        [sys.executable, "-c", PRELUDE + textwrap.dedent(body)],
        input=pickle.dumps(args),
        capture_output=True,
        timeout=timeout,
        env=os.environ.copy(),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-3000:]
    return json.loads(proc.stdout.decode().strip().splitlines()[-1])


def _read_off(job) -> np.ndarray:
    kind, path, key, sel = job
    if kind.startswith("h5"):
        return native.read_hdf5(path, key, sel)[0]
    return native.read_nifti(path, sel)[0]


def _fixtures(tmp_path) -> list:
    jobs = []
    for name, kw in LAYOUTS.items():
        path = str(_write(tmp_path / f"{name}.h5", _data("complex64"), **kw))
        jobs += [("h5", path, "kspace", sel) for sel in SELECTIONS]
        jobs += [("h5_into", path, "kspace", sel) for sel in (3, (slice(1, 4),), (Ellipsis, 0))]
    data = _nifti_data((17, 23, 9), np.int16, seed=3)
    for gz in (None, "zlib", "members"):
        for slope in (1.0, 0.5):
            suffix = ".nii.gz" if gz else ".nii"
            p = str(_write_nifti(tmp_path / f"v{gz}{slope}{suffix}", data, slope=slope, gz=gz))
            jobs += [("nii", p, None, sel) for sel in (None, (Ellipsis, 0), (Ellipsis, -1))]
    return jobs


def test_cache_off_cold_and_warm_reads_are_bit_identical(tmp_path):
    assert native.reader_cache_stats()["budget_bytes"] == 0, "this process must stay uncached"
    jobs = _fixtures(tmp_path)
    off = [_digest(_read_off(j)) for j in jobs]
    got = _child(
        """
        native.reader_cache_configure(64 << 20)
        pairs = [[digest(read(j)), digest(read(j))] for j in ARGS]
        print(json.dumps({"pairs": pairs, "stats": native.reader_cache_stats()}))
        """,
        jobs,
    )
    for job, want, (cold, warm) in zip(jobs, off, got["pairs"], strict=True):
        assert cold == want and warm == want, f"{job}: cold or warm differs from cache-off"
    stats = got["stats"]
    assert stats["hits"] > 0 and stats["inserts"] > 0 and stats["evictions"] == 0


@pytest.mark.parametrize(
    ("layout", "configure", "cached"),
    [
        ("column_gzip4", None, True),
        ("contiguous", None, False),
        ("chunked_raw", None, False),
        ("column_gzip4", 0, False),
        ("column_gzip4", 8 << 20, True),
    ],
)
def test_the_default_caches_chunked_compressed_hdf5_only(tmp_path, layout, configure, cached):
    path = str(_write(tmp_path / f"{layout}.h5", _data("complex64"), **LAYOUTS[layout]))
    jobs = [("h5", path, "kspace", sel) for sel in (3, 5, (slice(1, 4),), 3)]
    got = _child(
        """
        if ARGS[1] is not None:
            native.reader_cache_configure(ARGS[1])
        digests = [digest(read(j)) for j in ARGS[0]]
        print(json.dumps({"digests": digests, "stats": native.reader_cache_stats()}))
        """,
        (jobs, configure),
    )
    assert got["digests"] == [_digest(_read_off(j)) for j in jobs]
    stats = got["stats"]
    assert (stats["inserts"] > 0 and stats["hits"] > 0) == cached, stats
    assert cached or stats["bytes_resident"] == 0


def test_a_rewritten_file_is_read_again(tmp_path):
    got = _child(
        """
        import gzip
        import h5py
        native.reader_cache_configure(64 << 20)
        d = ARGS
        kw = dict(chunks=(6, 3, 10, 1), compression="gzip", compression_opts=0, track_times=False)
        def h5(path, seed):
            data = np.random.default_rng(seed).standard_normal((6, 3, 10, 12)).astype(np.float32)
            with h5py.File(path, "w") as f:
                f.create_dataset("kspace", data=data, **kw)
            return data
        def nii(path, seed):
            # template.nii: a 352-byte header, then 10x10x10 float32; level 0 keeps the size.
            head = open(d + "/template.nii", "rb").read()[:352]
            raw = head + np.random.default_rng(seed).bytes(4000)
            with open(path, "wb") as f:
                f.write(gzip.compress(raw, 0, mtime=0))
            return raw
        def rewrite_in_place(path, make, seed):
            st = os.stat(path)
            tmp = path + ".new"
            data = make(tmp, seed)
            new = open(tmp, "rb").read()
            os.remove(tmp)
            assert len(new) == st.st_size, "the rewrite must keep the size"
            with open(path, "r+b") as f:
                f.write(new)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
            assert os.stat(path).st_mtime_ns == st.st_mtime_ns
            return data
        def replace(path, make, seed):
            data = make(path + ".tmp", seed)
            os.replace(path + ".tmp", path)
            return data
        out = {}
        p = d + "/a.h5"
        a = h5(p, 0)
        ok = [np.array_equal(native.read_hdf5(p, "kspace", (0, Ellipsis, 2))[0], a[0, ..., 2])]
        b = rewrite_in_place(p, h5, 1)
        ok.append(np.array_equal(native.read_hdf5(p, "kspace", (0, Ellipsis, 2))[0], b[0, ..., 2]))
        c = replace(p, h5, 2)
        ok.append(np.array_equal(native.read_hdf5(p, "kspace", (0, Ellipsis, 2))[0], c[0, ..., 2]))
        out["h5"] = ok
        q = d + "/v.nii.gz"
        vals = []
        for step, seed in ((None, 0), (rewrite_in_place, 1), (replace, 2)):
            if step is None:
                nii(q, seed)
            else:
                step(q, nii, seed)
            arr = native.read_nifti(q)[0]
            vals.append(digest(arr) == digest(native.read_nifti(q)[0]))
            vals.append(arr.tobytes(order="A") == gzip.decompress(open(q, "rb").read())[352:])
        out["nii"] = vals
        out["stats"] = native.reader_cache_stats()
        print(json.dumps(out))
        """,
        str(_template(tmp_path)),
    )
    assert got["h5"] == [True, True, True], "a stale chunk was served after a rewrite"
    assert all(got["nii"]), "a stale inflated stream was served after a rewrite"
    assert got["stats"]["hits"] > 0


def _template(tmp_path):
    data = np.zeros((10, 10, 10), np.float32)
    _write_nifti(tmp_path / "template.nii", data)
    return tmp_path


def _column_file(tmp_path):
    return str(_write(tmp_path / "col.h5", _data("complex64"), **LAYOUTS["column_gzip4"]))


def test_budget_evicts_and_an_oversize_block_still_reads(tmp_path):
    path = _column_file(tmp_path)
    want = [_digest(native.read_hdf5(path, "kspace", (0, Ellipsis, k))[0]) for k in range(3)]
    body = """
        native.reader_cache_configure(ARGS[1])
        got = [digest(native.read_hdf5(ARGS[0], "kspace", (0, Ellipsis, k))[0]) for k in range(3)]
        print(json.dumps({"got": got, "stats": native.reader_cache_stats()}))
    """
    budget = CHUNK * 5 // 2
    got = _child(body, (path, budget))
    assert got["got"] == want
    s = got["stats"]
    assert (s["inserts"], s["evictions"], s["oversize"]) == (3, 1, 0)
    assert 0 < s["bytes_resident"] <= budget
    small = _child(body, (path, CHUNK - 1))
    assert small["got"] == want
    assert (small["stats"]["oversize"], small["stats"]["bytes_resident"]) == (3, 0)


def test_a_mutated_result_does_not_change_the_next_read(tmp_path):
    path = _column_file(tmp_path)
    got = _child(
        """
        native.reader_cache_configure(1 << 20)
        first = native.read_hdf5(ARGS, "kspace", (0, Ellipsis, 1))[0]
        warm = native.read_hdf5(ARGS, "kspace", (0, Ellipsis, 1))[0]
        want = digest(first)
        warm[...] = 0
        first[...] = 0
        again = native.read_hdf5(ARGS, "kspace", (0, Ellipsis, 1))[0]
        stats = native.reader_cache_stats()
        print(json.dumps({"same": digest(again) == want, "writeable": warm.flags.writeable,
                          "hits": stats["hits"]}))
        """,
        path,
    )
    assert got == {"same": True, "writeable": True, "hits": 2}


def _gzip_nrrd(path, arr) -> str:
    # Big-endian int16, gzip, and a byte skip that counts decoded bytes.
    head = "NRRD0004\ntype: short\ndimension: 3\nsizes: {} {} {}\nendian: big\nencoding: gzip\n"
    head = head.format(*arr.shape) + "byte skip: 8\n\n"
    body = gzip.compress(b"JUNKJUNK" + arr.astype(">i2").tobytes(order="F"), mtime=0)
    path.write_bytes(head.encode() + body)
    return str(path)


@pytest.mark.parametrize("fmt", ["mha", "nrrd"])
def test_compressed_volume_planes_inflate_the_body_once(tmp_path, fmt):
    # Each plane of a zlib or gzip body used to re-decode every byte before it; now one miss.
    if fmt == "mha":
        arr = _mha_data((6, 5, 4), "float32")
        path = str(write_mha(tmp_path / "v.mha", arr, big=True, compress=True))
        reader = "read_metaimage"
    else:
        arr = _mha_data((6, 5, 4), "int16")
        path, reader = _gzip_nrrd(tmp_path / "v.nrrd", arr), "read_nrrd"
    want = [_digest(getattr(native, reader)(path, (Ellipsis, k))[0]) for k in range(4)]
    got = _child(
        """
        path, reader = ARGS
        native.reader_cache_configure(1 << 20)
        read = getattr(native, reader)
        planes = [digest(read(path, (Ellipsis, k))[0]) for k in range(4)]
        s = native.reader_cache_stats()
        print(json.dumps({"planes": planes, "misses": s["misses"], "hits": s["hits"]}))
        """,
        (path, reader),
    )
    assert got == {"planes": want, "misses": 1, "hits": 3}


def _nhdr(path, data, shape, skip, encoding="gzip") -> str:
    head = "NRRD0004\ntype: short\ndimension: 3\nsizes: {} {} {}\nendian: big\n".format(*shape)
    path.write_text(head + f"encoding: {encoding}\nbyte skip: {skip}\ndata file: {data}\n")
    return str(path)


def test_headers_over_one_compressed_body_never_share_a_stale_block(tmp_path):
    # Two volumes in one gzip stream, addressed by headers that differ in byte skip or sizes.
    a, b = _mha_data((6, 5, 4), "int16"), _mha_data((6, 5, 4), "int16", seed=1)
    raw = a.astype(">i2").tobytes(order="F") + b.astype(">i2").tobytes(order="F")
    (tmp_path / "d.gz").write_bytes(gzip.compress(raw, mtime=0))
    paths = [
        _nhdr(tmp_path / "v0.nhdr", "d.gz", (6, 5, 4), 0),
        _nhdr(tmp_path / "v1.nhdr", "d.gz", (6, 5, 4), a.nbytes),
        _nhdr(tmp_path / "both.nhdr", "d.gz", (6, 5, 8), 0),
    ]
    planes = [(p, k) for p in paths for k in range(8 if "both" in p else 4)]
    want = [_digest(native.read_nrrd(p, (Ellipsis, k))[0]) for p, k in planes]
    got = _child(
        """
        native.reader_cache_configure(1 << 20)
        out = []
        for p, k in ARGS:
            try:
                out.append(digest(native.read_nrrd(p, (Ellipsis, k))[0]))
            except ValueError as e:
                out.append(str(e))
        print(json.dumps(out))
        """,
        planes,
    )
    for (p, k), w, g in zip(planes, want, got, strict=True):
        assert g == w, (os.path.basename(p), k, g)


def test_a_zlib_read_is_never_served_a_gzip_block(tmp_path):
    arr = _mha_data((6, 5, 4), "int16")
    body = gzip.compress(arr.astype(">i2").tobytes(order="F"), mtime=0)
    (tmp_path / "d.gz").write_bytes(body)
    nhdr = _nhdr(tmp_path / "v.nhdr", "d.gz", arr.shape, 0)
    mhd = tmp_path / "v.mhd"
    mhd.write_text(
        "NDims = 3\nDimSize = 6 5 4\nElementType = MET_SHORT\nBinaryDataByteOrderMSB = True\n"
        f"CompressedData = True\nCompressedDataSize = {len(body)}\nElementDataFile = d.gz\n"
    )
    with pytest.raises(ValueError, match="corrupt compressed data"):
        native.read_metaimage(str(mhd), (Ellipsis, 1))
    got = _child(
        """
        nhdr, mhd = ARGS
        native.reader_cache_configure(1 << 20)
        native.read_nrrd(nhdr, (Ellipsis, 0))
        try:
            native.read_metaimage(mhd, (Ellipsis, 1))
            out = "returned"
        except ValueError as e:
            out = str(e)
        print(json.dumps(out))
        """,
        (nhdr, str(mhd)),
    )
    assert "corrupt compressed data" in got


def test_configure_keeps_the_first_budget_and_refuses_a_change():
    got = _child(
        """
        native.reader_cache_configure(1 << 20)
        native.reader_cache_configure(1 << 20)
        try:
            native.reader_cache_configure(2 << 20)
            raised = False
        except ValueError:
            raised = True
        print(json.dumps({"raised": raised, "budget": native.reader_cache_stats()["budget_bytes"]}))
        """
    )
    assert got == {"raised": True, "budget": 1 << 20}


def test_a_fork_child_starts_with_an_empty_cache(tmp_path):
    got = _child(
        """
        native.reader_cache_configure(1 << 20)
        native.read_hdf5(ARGS, "kspace", (0, Ellipsis, 1))
        parent = native.reader_cache_stats()["bytes_resident"]
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            os.write(w, json.dumps(native.reader_cache_stats()).encode())
            os._exit(0)
        os.close(w)
        child = json.loads(os.read(r, 4096))
        os.waitpid(pid, 0)
        print(json.dumps({"parent": parent, "child": child}))
        """,
        _column_file(tmp_path),
    )
    assert got["parent"] > 0
    assert got["child"]["bytes_resident"] == 0 and got["child"]["hits"] == 0
    assert got["child"]["budget_bytes"] == 1 << 20, "the budget is configuration, kept across fork"


def test_forking_while_another_thread_reads_never_deadlocks_the_child(tmp_path):
    # Many resident blocks make every invalidate a long scan under the lock, so the forks
    # below land inside a held lock unless the atfork handlers take it first.
    many = _write(tmp_path / "many.h5", _data("complex64"), chunks=(6, 1, 1, 1), compression="gzip")
    got = _child(
        """
        import signal, threading, warnings
        warnings.simplefilter("ignore", DeprecationWarning)
        native.reader_cache_configure(1 << 20)
        path, many = ARGS
        native.read_hdf5(many, "kspace", 0)
        want = digest(native.read_hdf5(path, "kspace", (0, Ellipsis, 1))[0])
        stop = threading.Event()
        def churn():
            while not stop.is_set():
                native.reader_cache_invalidate(path)
                native.read_hdf5(path, "kspace", (0, Ellipsis, 1))
        t = threading.Thread(target=churn)
        t.start()
        codes = []
        for _ in range(60):
            pid = os.fork()
            if pid == 0:
                signal.alarm(10)
                ok = digest(native.read_hdf5(path, "kspace", (0, Ellipsis, 1))[0]) == want
                os._exit(0 if ok else 3)
            codes.append(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
        stop.set()
        t.join()
        print(json.dumps({"codes": codes, "resident": native.reader_cache_stats()["inserts"]}))
        """,
        (_column_file(tmp_path), str(many)),
    )
    assert got["resident"] >= 360
    assert got["codes"] == [0] * 60, "a child deadlocked (alarm: -14) or read wrong bytes"


def test_unconfigured_gzip_slices_inflate_once_and_a_whole_volume_streams(tmp_path):
    data = _nifti_data((17, 23, 9), np.int16, seed=7)
    path = str(_write_nifti(tmp_path / "v.nii.gz", data, slope=0.5, gz="members"))
    want = [_digest(native.read_nifti(path, (Ellipsis, k))[0]) for k in (0, 4, 8, 4)]
    whole = _digest(native.read_nifti(path)[0])
    body = """
        path, slices = ARGS
        got = [digest(native.read_nifti(path, (Ellipsis, k))[0]) for k in slices]
        print(json.dumps({"got": got, "stats": native.reader_cache_stats()}))
    """
    got = _child(body, (path, [0, 4, 8, 4]))
    assert got["got"] == want
    s = got["stats"]
    assert (s["misses"], s["hits"], s["inserts"], s["budget_bytes"]) == (1, 3, 1, 0), s
    alone = _child(
        """
        print(json.dumps({"got": digest(native.read_nifti(ARGS)[0]),
                          "stats": native.reader_cache_stats()}))
        """,
        path,
    )
    assert alone["got"] == whole
    assert (alone["stats"]["misses"], alone["stats"]["inserts"]) == (0, 0)


def test_a_gzip_volume_larger_than_the_budget_streams_and_is_never_inflated_whole(tmp_path):
    data = _nifti_data((17, 23, 9), np.int16, seed=5)
    path = str(_write_nifti(tmp_path / "big.nii.gz", data, slope=1.0, gz="zlib"))
    want = [_digest(native.read_nifti(path, (Ellipsis, k))[0]) for k in range(3)]
    body = """
        native.reader_cache_configure(ARGS[1])
        got = [digest(native.read_nifti(ARGS[0], (Ellipsis, k))[0]) for k in range(3)]
        print(json.dumps({"got": got, "stats": native.reader_cache_stats()}))
    """
    # Under the stream's size: nothing is decoded for the cache, so nothing is rejected by it.
    small = _child(body, (path, data.nbytes // 2))
    assert small["got"] == want
    assert (small["stats"]["oversize"], small["stats"]["inserts"]) == (0, 0)
    # With room for it: one inflate, then hits.
    roomy = _child(body, (path, data.nbytes * 2))
    assert roomy["got"] == want
    assert (roomy["stats"]["inserts"], roomy["stats"]["hits"]) == (1, 2)


def test_a_whole_read_under_a_configured_budget_is_cached_and_bitwise(tmp_path):
    h5 = _column_file(tmp_path)
    raw = tmp_path / "v.nii"
    _write_nifti(raw, _nifti_data((17, 23, 9), np.int16, seed=5))
    gz = tmp_path / "v.nii.gz"
    gz.write_bytes(gzip.compress(raw.read_bytes(), 6, mtime=0))
    want = [_digest(native.read_hdf5(h5, "kspace")[0]), _digest(native.read_nifti(str(gz))[0])]
    got = _child(
        """
        native.reader_cache_configure(64 << 20)
        out = []
        for _ in range(2):
            out.append([digest(native.read_hdf5(ARGS[0], "kspace")[0]),
                        digest(native.read_nifti(ARGS[1])[0])])
        print(json.dumps({"got": out, "stats": native.reader_cache_stats()}))
        """,
        (h5, str(gz)),
    )
    assert got["got"] == [want, want]
    s = got["stats"]
    assert s["hits"] > 0 and s["inserts"] > 0, s


def test_a_same_size_rewrite_in_the_same_tick_is_never_served_stale(tmp_path):
    """mtime put back and ctime unchanged (coarse clock): only the racy fingerprint sees it."""
    got = _child(
        """
        import gzip, os
        native.reader_cache_configure(64 << 20)
        head = open(ARGS + "/template.nii", "rb").read()[:352]
        stale = 0
        for n in range(50):
            p = f"{ARGS}/r{n}.nii.gz"
            make = lambda s: gzip.compress(head + np.random.default_rng(s).bytes(4000), 0, mtime=0)
            open(p, "wb").write(make(2 * n))
            native.read_nifti(p)
            st = os.stat(p)
            new = make(2 * n + 1)
            with open(p, "r+b") as f:
                f.write(new)
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
            stale += native.read_nifti(p)[0].tobytes(order="A") != gzip.decompress(new)[352:]
        print(json.dumps({"stale": stale, "stats": native.reader_cache_stats()}))
        """,
        str(_template(tmp_path)),
    )
    # Whether a rewrite lands in the read's own clock tick depends on scheduling, so the count of
    # fingerprint catches is not asserted here; core/read_cache_racy_tests.rs pins that path.
    assert got["stale"] == 0, got
