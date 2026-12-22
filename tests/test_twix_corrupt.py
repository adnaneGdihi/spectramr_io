"""Corrupt TWIX files raise, and the reader's peak RSS stays under a cap, each read in a child.

A Rust panic that escapes, or an allocation sized from a corrupt header, kills the child rather
than pytest, and the test fails on its exit status. Each child also reports its own peak RSS
(`VmHWM` of its own process: `ru_maxrss` would inherit the pytest parent's high-water mark through
fork), which must stay under `CAP_KB`: a header-derived size is checked against the file
length before anything is allocated, so a corrupt size raises with a few MiB resident.
"""

import struct
import subprocess
import sys
import textwrap

import numpy as np
import pytest

spectramr_io = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

from spectramr_io.testing import twix as synth
from spectramr_io.testing.twix import Line, imaging

CAP_KB = 400 * 1024

_PROBE = textwrap.dedent(
    """
    import sys, spectramr_io as n
    try:
        n.read_twix(sys.argv[1], key=(sys.argv[2] or None))
    except Exception as e:
        print("RAISED", type(e).__name__, str(e)[:200])
    else:
        print("RETURNED")
    print("RSS_KB", next(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM")))
    """
)


def _run(path, key=""):
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, str(path), key],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, f"reader process died ({r.returncode}): {r.stderr[-800:]}"
    lines = r.stdout.strip().splitlines()
    rss = int(next(v.split()[1] for v in lines if v.startswith("RSS_KB")))
    assert rss < CAP_KB, f"peak RSS {rss} KiB over the {CAP_KB} KiB cap"
    return next(v for v in lines if not v.startswith("RSS_KB"))


def _expect(path, exc, match, key=""):
    out = _run(path, key)
    assert out.startswith(f"RAISED {exc}"), out
    assert match in out, out


def _base(tmp_path, name="base.dat"):
    p = tmp_path / name
    lines = [imaging(4, 64, seed=s) for s in range(6)] + [Line(flags=("acqend",))]
    synth.write_twix(p, [lines], vd=True)
    return p


def _patch(src, dst, at, fmt, *values):
    data = bytearray(src.read_bytes())
    struct.pack_into("<" + fmt, data, at, *values)
    dst.write_bytes(bytes(data))
    return dst


def _first_line_offset():
    """Byte offset of the first imaging line of a `_base` file: table + measurement header."""
    return 8 + 152 + len(synth._buffers(None))


def test_clean_file_reads_under_the_cap(tmp_path):
    assert _run(_base(tmp_path)) == "RETURNED"


def test_truncated_file_raises(tmp_path):
    src = _base(tmp_path)
    dst = tmp_path / "cut.dat"
    dst.write_bytes(src.read_bytes()[: len(src.read_bytes()) * 3 // 5])
    _expect(dst, "ValueError", "runs past the file")


def test_empty_file_raises(tmp_path):
    p = tmp_path / "empty.dat"
    p.write_bytes(b"")
    _expect(p, "ValueError", "too short")


def test_multiraid_table_past_the_file_raises(tmp_path):
    src = _base(tmp_path)
    dst = tmp_path / "count.dat"
    dst.write_bytes(src.read_bytes()[:200])  # the table claims 2 entries = 312 bytes
    _patch(dst, dst, 4, "I", 2)
    _expect(dst, "ValueError", "multiraid table")


def test_multiraid_offset_past_the_file_raises(tmp_path):
    src = _base(tmp_path)
    dst = _patch(src, tmp_path / "off.dat", 8 + 8, "Q", 1 << 40)
    _expect(dst, "ValueError", "past the file")


def test_multiraid_length_past_the_file_raises(tmp_path):
    src = _base(tmp_path)
    dst = _patch(src, tmp_path / "len.dat", 8 + 16, "Q", 1 << 50)
    _expect(dst, "ValueError", "runs past the file")


def test_zero_length_second_measurement_raises(tmp_path):
    p = tmp_path / "zero.dat"
    synth.write_twix(p, [[imaging(2, 8, seed=1), Line(flags=("acqend",))]] * 2, vd=True)
    dst = _patch(p, tmp_path / "zero2.dat", 8 + 152 + 16, "Q", 0)
    _expect(dst, "ValueError", "zero length")


def test_measurement_header_length_raises(tmp_path):
    src = _base(tmp_path)
    dst = _patch(src, tmp_path / "hdr.dat", 8 + 152, "I", 0xFFFFFFF0)
    _expect(dst, "ValueError", "measurement header length")


def test_impossible_line_shape_raises(tmp_path):
    src = _base(tmp_path)
    dst = _patch(src, tmp_path / "shape.dat", _first_line_offset() + 48, "HH", 65535, 65535)
    _expect(dst, "ValueError", "runs past the measurement")


def test_sync_length_past_the_file_raises(tmp_path):
    p = tmp_path / "sync.dat"
    synth.write_twix(p, [[imaging(2, 8, seed=1), Line(flags=("sync",)), Line(flags=("acqend",))]])
    sync_at = _first_line_offset() + (192 + 2 * (32 + 64))
    dst = _patch(p, tmp_path / "sync2.dat", sync_at, "I", (1 << 25) - 1)
    _expect(dst, "ValueError", "runs past the measurement")


def test_vb_header_length_raises(tmp_path):
    p = tmp_path / "vb.dat"
    synth.write_twix(p, [[imaging(2, 8, seed=1), Line(flags=("acqend",))]], vd=False)
    dst = _patch(p, tmp_path / "vb2.dat", 0, "I", 0xFFFFFFF0)
    _expect(dst, "ValueError", "measurement header length")


def test_unknown_key_raises(tmp_path):
    _expect(_base(tmp_path), "ValueError", "must be an index", key="first")


def test_no_imaging_lines_raise(tmp_path):
    p = tmp_path / "noimg.dat"
    synth.write_twix(
        p, [[Line(flags=("noise",), data=np.ones((1, 4), np.complex64)), Line(flags=("acqend",))]]
    )
    _expect(p, "ValueError", "no imaging lines")


def test_the_protocol_reader_refuses_an_oversized_header(tmp_path):
    """`read_twix_header` holds the header length to the limit `read_twix` applies."""
    p = tmp_path / "big.dat"
    text = b"\n### ASCCONV BEGIN ###\nlContrasts = 1\n### ASCCONV END ###\n"
    limit = 64 << 20
    for size, raises in ((limit, False), (limit + 1, True)):
        with open(p, "wb") as f:
            f.write(struct.pack("<I", size) + text)
            f.truncate(size + 192)  # sparse
        if raises:
            with pytest.raises(ValueError, match="header length"):
                spectramr_io.read_twix_header(str(p))
        else:
            assert spectramr_io.read_twix_header(str(p))["n_contrasts"] == 1
