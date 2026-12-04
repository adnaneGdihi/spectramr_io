"""Corrupt MetaImage and NRRD files raise in a child process capped by RLIMIT_AS.

A Rust panic that escapes, an allocation the reader should have refused, or a runaway decode
kills that child instead of pytest, and the test fails on its exit status. Only ``Exception``
counts as a raise (pyo3's ``PanicException`` is a ``BaseException``). The child reports its peak
RSS (``ru_maxrss``), and the bomb cases must stay far below the address-space cap.
"""

import gzip
import os
import subprocess
import sys
import textwrap
import zlib

import numpy as np
import pytest

pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

_CHILD = textwrap.dedent(
    """
    import resource, sys
    import spectramr_native as n
    cap_mb = int(sys.argv[3])
    vm = int(open("/proc/self/status").read().split("VmSize:")[1].split()[0]) * 1024
    resource.setrlimit(resource.RLIMIT_AS, (vm + cap_mb * 1024 * 1024,) * 2)
    fn = {"mha": n.read_metaimage, "nrrd": n.read_nrrd}[sys.argv[1]]
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        fn(sys.argv[2])
    except Exception as e:
        print("RAISED", type(e).__name__, str(e)[:300])
    else:
        print("RETURNED")
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("RSS_GROWTH_KB", after - before)
    """
)
CAP_MB = 1024
RSS_GROWTH_KB = (
    64 * 1024
)  # the reader's peak growth over the imported interpreter, for a refused file


def _run(fmt, path):
    r = subprocess.run(
        [sys.executable, "-c", _CHILD, fmt, str(path), str(CAP_MB)],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ},
    )
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-600:]}"
    lines = dict(line.split(" ", 1) for line in r.stdout.strip().splitlines())
    return r.stdout.splitlines()[0], int(lines["RSS_GROWTH_KB"])


def _expect(fmt, path, exc, match):
    out, rss = _run(fmt, path)
    assert out.startswith(f"RAISED {exc}"), out
    assert match in out, out
    assert rss < RSS_GROWTH_KB, f"the reader grew peak RSS by {rss} KiB"
    return rss


MHA_HEAD = "ObjectType = Image\nNDims = 3\nDimSize = 4 4 4\nElementType = MET_UCHAR\n"


def _mha(tmp_path, name, head, body=b""):
    p = tmp_path / name
    p.write_bytes(head.encode() + body)
    return p


def test_mha_truncated_raw_body(tmp_path):
    p = _mha(tmp_path, "t.mha", MHA_HEAD + "ElementDataFile = LOCAL\n", bytes(10))
    _expect("mha", p, "ValueError", "declares")


def test_mha_header_never_ends_is_refused_at_the_cap(tmp_path):
    p = _mha(
        tmp_path, "h.mha", "ObjectType = Image\n" + "".join(f"K{i} = x\n" for i in range(9000))
    )
    _expect("mha", p, "ValueError", "longer than")


def test_mha_overlong_line_is_refused(tmp_path):
    p = _mha(tmp_path, "l.mha", "Comment = " + "y" * 5000 + "\n" + MHA_HEAD)
    _expect("mha", p, "ValueError", "longer than")


def test_mha_dimension_product_overflow_is_refused(tmp_path):
    head = "NDims = 2\nDimSize = 4294967296 4294967296\nElementType = MET_DOUBLE\nElementDataFile = LOCAL\n"
    _expect("mha", _mha(tmp_path, "o.mha", head), "ValueError", "overflows")


def test_mha_zlib_bomb_declared_beyond_deflate_ratio_is_refused_before_allocation(tmp_path):
    body = zlib.compress(bytes(64), 9)
    head = (
        "NDims = 3\nDimSize = 4096 4096 4096\nElementType = MET_UCHAR\n"
        f"CompressedData = True\nCompressedDataSize = {len(body)}\nElementDataFile = LOCAL\n"
    )
    _expect("mha", _mha(tmp_path, "b.mha", head, body), "ValueError", "DEFLATE")


def test_mha_corrupt_zlib_body_raises(tmp_path):
    body = bytes(range(256)) * 4
    head = (
        "NDims = 2\nDimSize = 32 32\nElementType = MET_UCHAR\n"
        f"CompressedData = True\nCompressedDataSize = {len(body)}\nElementDataFile = LOCAL\n"
    )
    _expect("mha", _mha(tmp_path, "c.mha", head, body), "ValueError", "corrupt")


def test_mha_binary_header_raises(tmp_path):
    p = tmp_path / "bin.mha"
    p.write_bytes(b"\xff\xfe\x00 NDims = 3\n" + bytes(64))
    _expect("mha", p, "ValueError", "")


def test_nrrd_gzip_bomb_beyond_deflate_ratio_is_refused(tmp_path):
    body = gzip.compress(bytes(64), 9, mtime=0)
    head = b"NRRD0004\ntype: uchar\ndimension: 3\nsizes: 4096 4096 4096\nencoding: gzip\n\n"
    p = tmp_path / "bomb.nrrd"
    p.write_bytes(head + body)
    _expect("nrrd", p, "ValueError", "DEFLATE")


def test_nrrd_truncated_gzip_raises(tmp_path):
    raw = np.arange(4096, dtype=np.uint8).tobytes()
    body = gzip.compress(raw, 6, mtime=0)[:-20]
    head = b"NRRD0004\ntype: uchar\ndimension: 1\nsizes: 4096\nencoding: gzip\n\n"
    p = tmp_path / "trunc.nrrd"
    p.write_bytes(head + body)
    _expect("nrrd", p, "ValueError", "compressed")


def test_nrrd_line_skip_past_end_raises(tmp_path):
    head = b"NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\nline skip: 50\n\n"
    p = tmp_path / "skip.nrrd"
    p.write_bytes(head + b"ab")
    _expect("nrrd", p, "ValueError", "line skip")


def test_nrrd_huge_sizes_on_a_small_file_are_refused(tmp_path):
    head = b"NRRD0004\ntype: double\ndimension: 3\nsizes: 100000 100000 100000\nendian: little\nencoding: raw\n\n"
    p = tmp_path / "huge.nrrd"
    p.write_bytes(head + bytes(64))
    _expect("nrrd", p, "ValueError", "declares")


def test_nrrd_header_without_blank_line_raises(tmp_path):
    p = tmp_path / "nb.nrrd"
    p.write_bytes(b"NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\n")
    _expect("nrrd", p, "ValueError", "blank line")


def test_nrrd_not_nrrd_raises(tmp_path):
    p = tmp_path / "x.nrrd"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32))
    _expect("nrrd", p, "ValueError", "not NRRD")
