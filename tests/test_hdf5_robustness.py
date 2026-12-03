"""Native HDF5 reader on damaged and changing files: no abort, no misread, no stale handle.

A corrupt file must surface as a Python exception: a Rust panic becomes pyo3's PanicException, a
BaseException the fuzz does not catch, and a failed allocation aborts. Whenever the native reader
does return data it must be h5py's answer or the uncorrupted original. Shared helpers come from
test_hdf5.py.
"""

import multiprocessing as mp
import subprocess
import sys
import textwrap

import pytest

h5py = pytest.importorskip("h5py")
native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

from test_hdf5 import LAYOUTS, LIBVERS, _data, _oracle, _same, _write  # noqa: E402

# Overwrites random metadata bytes and classifies each read. Native may raise, or return exactly
# what h5py returns, or exactly the uncorrupted data (h5py then raised or itself misread); any
# other array is a misread. The run is a subprocess so an abort or an uncaught panic fails the test.
_FUZZ = textwrap.dedent(
    """
    import sys, h5py, numpy as np, spectramr_native as n
    src, out, cases = sys.argv[1], sys.argv[2], int(sys.argv[3])
    raw = bytearray(open(src, "rb").read())
    with h5py.File(src, "r") as f:
        ds = f["kspace"]
        orig = ds[1].tobytes()
        first = min(ds.id.get_chunk_info(i).byte_offset for i in range(ds.id.get_num_chunks()))
    rng, bad = np.random.default_rng(0), []
    for _ in range(cases):
        blob, at, ln = raw[:], int(rng.integers(0, first - 16)), int(rng.integers(1, 16))
        blob[at : at + ln] = rng.integers(0, 256, ln, dtype=np.uint8).tobytes()
        open(out, "wb").write(blob)
        n.hdf5_close_all()
        try:
            with h5py.File(out, "r") as f:
                ref = f["kspace"][1].tobytes()
        except Exception:
            ref = None
        try:
            got = n.read_hdf5(out, "kspace", 1)[0].tobytes()
        except Exception:
            continue
        if got not in (ref, orig):
            bad.append((at, ln))
    print("MISREADS", bad)
    """
)


@pytest.mark.parametrize("libver", LIBVERS)
def test_corrupt_metadata_never_misreads_or_aborts(tmp_path, libver):
    src = _write(tmp_path / "g.h5", _data("complex64"), libver, **LAYOUTS["slice_gzip1_shuffle"])
    cmd = [sys.executable, "-c", _FUZZ, str(src), str(tmp_path / "c.h5"), "150"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    assert r.stdout.strip().endswith("MISREADS []"), r.stdout


def test_planted_misreading_reader_turns_the_fuzz_red(tmp_path):
    native_read = 'n.read_hdf5(out, "kspace", 1)[0].tobytes()'
    assert native_read in _FUZZ
    planted = _FUZZ.replace(native_read, "bytes(len(orig))")  # a reader returning zeros
    src = _write(tmp_path / "g.h5", _data("complex64"), **LAYOUTS["slice_gzip1_shuffle"])
    cmd = [sys.executable, "-c", planted, str(src), str(tmp_path / "c.h5"), "20"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    assert not r.stdout.strip().endswith("MISREADS []"), (
        "the fuzz did not flag a zero-returning reader"
    )


def test_planted_whole_file_corruptions_raise(tmp_path):
    good = _write(tmp_path / "g.h5", _data("complex64"), **LAYOUTS["slice_gzip1_shuffle"])
    raw = bytearray(good.read_bytes())
    with h5py.File(good, "r") as f:
        chunk_at = f["kspace"].id.get_chunk_info_by_coord((1, 0, 0, 0)).byte_offset
    chunk_noise = raw[:]
    chunk_noise[chunk_at + 10 : chunk_at + 60] = b"\xff" * 50
    cases = {
        "truncated": raw[: len(raw) // 2],
        "not_hdf5": b"\x00" * 4096,
        "chunk_noise": chunk_noise,
    }
    for name, blob in cases.items():
        path = tmp_path / f"{name}.h5"
        path.write_bytes(bytes(blob))
        with pytest.raises(OSError):
            native.read_hdf5(path, "kspace", 1)
            pytest.fail(f"{name} was read")


def test_rewritten_file_is_reopened(tmp_path):
    path = _write(tmp_path / "k.h5", _data("float32", seed=1))
    first = native.read_hdf5(path, "kspace")[0]
    _write(path, _data("float32", (7, 2), seed=2))
    second = native.read_hdf5(path, "kspace")[0]
    assert second.shape == (7, 2) and not _same(first, second)
    assert _same(second, _oracle(path, None))


def _child_read(path, q):
    q.put((native.hdf5_open_files(), native.read_hdf5(path, "kspace", 2)[0].tobytes()))


def test_forked_worker_drops_inherited_handles(tmp_path):
    path = _write(tmp_path / "k.h5", _data("complex64"), **LAYOUTS["column_gzip4"])
    native.read_hdf5(path, "kspace", 0)
    assert native.hdf5_open_files() >= 1
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child_read, args=(str(path), q))
    p.start()
    open_in_child, data = q.get(timeout=60)
    p.join(timeout=60)
    assert p.exitcode == 0 and open_in_child == 0
    assert data == _oracle(path, 2).tobytes()
