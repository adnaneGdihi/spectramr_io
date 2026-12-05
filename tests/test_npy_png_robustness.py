"""Corrupt .npy/.npz/PNG inputs raise without panicking or allocating what the file declares;
the readers give the same bytes at 1 and N threads and still work in a forked child.

Each corrupt read runs in a fresh interpreter, which also reports its peak RSS: a declared
size of terabytes must be refused before anything that size is allocated.
"""

import os
import signal
import struct
import subprocess
import sys
import textwrap
import zlib

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

import test_png  # noqa: E402

_PROBE = textwrap.dedent(
    """
    import re, sys, numpy as np, spectramr_native as n
    try:
        got = eval(sys.argv[1], {"n": n, "np": np})
    except Exception as e:
        print("RAISED", type(e).__name__, str(e)[:200])
    else:
        print("RETURNED", type(got).__name__)
    # VmHWM restarts at exec; ru_maxrss would carry the forking pytest process's peak.
    print("RSS_KIB", re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])
    """
)
_RSS_CEILING_KIB = 400 * 1024  # interpreter + numpy is ~40 MiB; a declared TiB must not show up


def _raises(call: str, exc: str, match: str = "", **env) -> None:
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, call],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    first, rss = r.stdout.strip().splitlines()
    assert first.startswith(f"RAISED {exc}") and match in first, first
    assert int(rss.split()[1]) < _RSS_CEILING_KIB, rss


def _npy(tmp_path, name: str, header: str, body: bytes = b"", magic=b"\x93NUMPY\x01\x00") -> str:
    text = header.encode()
    text += b" " * (-(len(magic) + 2 + len(text) + 1) % 64) + b"\n"
    path = tmp_path / name
    path.write_bytes(magic + struct.pack("<H", len(text)) + text + body)
    return f"n.read_npy({str(path)!r})"


def test_corrupt_npy_raises(tmp_path):
    ok = "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 4), }"
    _raises(_npy(tmp_path, "cut.npy", ok, bytes(63)), "ValueError", "truncated")
    _raises(_npy(tmp_path, "magic.npy", ok, bytes(64), b"\x93NUMPX\x01\x00"), "ValueError", "magic")
    _raises(
        _npy(tmp_path, "ver.npy", ok, bytes(64), b"\x93NUMPY\x09\x00"),
        "NotImplementedError",
        "version",
    )
    huge = "{'descr': '<f8', 'fortran_order': False, 'shape': (1048576, 1048576), }"
    _raises(_npy(tmp_path, "huge.npy", huge, bytes(64)), "ValueError", "truncated")
    wrap = "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296, 16), }"
    _raises(_npy(tmp_path, "wrap.npy", wrap), "ValueError", "truncated")
    _raises(
        _npy(tmp_path, "shape.npy", "{'descr': '<f4', 'fortran_order': False, 'shape': (-3,), }"),
        "ValueError",
        "shape",
    )
    _raises(
        _npy(tmp_path, "nodescr.npy", "{'fortran_order': False, 'shape': (3,), }"),
        "ValueError",
        "descr",
    )
    (tmp_path / "short.npy").write_bytes(b"\x93NUM")
    _raises(f"n.read_npy({str(tmp_path / 'short.npy')!r})", "ValueError", "magic")


def test_bool_byte_other_than_zero_or_one_raises(tmp_path):
    flags = "{'descr': '|b1', 'fortran_order': False, 'shape': (4,), }"
    _raises(_npy(tmp_path, "flags.npy", flags, bytes([0, 1, 2, 0])), "ValueError", "0 or 1")


def _patched_npz(tmp_path, name: str, patch) -> str:
    good = tmp_path / "good.npz"
    np.savez_compressed(good, a=np.arange(1000, dtype="<f8"))
    raw = bytearray(good.read_bytes())
    patch(raw)
    path = tmp_path / name
    path.write_bytes(bytes(raw))
    return f"n.read_npy({str(path)!r})"


def test_corrupt_npz_raises(tmp_path):
    def cd(raw: bytearray) -> int:
        return raw.rindex(b"PK\x01\x02")

    def bad_data(raw):
        at = (
            raw.index(b"PK\x03\x04")
            + 30
            + struct.unpack_from("<HH", raw, raw.index(b"PK\x03\x04") + 26)[0]
        )
        raw[at + 40 : at + 80] = b"\xff" * 40

    def bomb(raw):  # uncompressed size 4 GiB - 1 from a few hundred compressed bytes
        raw[cd(raw) + 24 : cd(raw) + 28] = struct.pack("<I", 0xFFFFFFFE)

    def past_end(raw):  # compressed size beyond the file
        raw[cd(raw) + 20 : cd(raw) + 24] = struct.pack("<I", 0x7FFFFFFF)

    def method(raw):
        raw[cd(raw) + 10 : cd(raw) + 12] = struct.pack("<H", 14)  # LZMA

    _raises(_patched_npz(tmp_path, "data.npz", bad_data), "ValueError", "inflate")
    _raises(_patched_npz(tmp_path, "bomb.npz", bomb), "ValueError", "declares")
    _raises(_patched_npz(tmp_path, "end.npz", past_end), "ValueError", "past the end")
    _raises(
        _patched_npz(tmp_path, "method.npz", method), "NotImplementedError", "compression method 14"
    )
    _raises(
        _patched_npz(tmp_path, "eocd.npz", lambda r: r.__setitem__(slice(-22, None), bytes(22))),
        "ValueError",
        "end-of-central",
    )


def _png_with_ihdr(tmp_path, name: str, w: int, h: int, idat: bytes) -> str:
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    body = b"\x89PNG\r\n\x1a\n" + test_png._chunk(b"IHDR", ihdr) + test_png._chunk(b"IDAT", idat)
    path = tmp_path / name
    path.write_bytes(body + test_png._chunk(b"IEND", b""))
    return f"n.read_png({str(path)!r})"


def test_corrupt_png_raises(tmp_path):
    good = tmp_path / "g.png"
    good.write_bytes(test_png._encode(test_png._image(np.uint8, 3)))
    raw = good.read_bytes()
    (tmp_path / "magic.png").write_bytes(b"\x88" + raw[1:])
    _raises(f"n.read_png({str(tmp_path / 'magic.png')!r})", "ValueError", "decode")
    (tmp_path / "cut.png").write_bytes(raw[: len(raw) // 2])
    _raises(f"n.read_png({str(tmp_path / 'cut.png')!r})", "ValueError")
    huge = _png_with_ihdr(tmp_path, "huge.png", 1 << 20, 1 << 20, zlib.compress(b"\0" * 10))
    _raises(huge, "ValueError", "more than its file can hold")
    garbage = _png_with_ihdr(tmp_path, "filt.png", 4, 4, zlib.compress(b"\x09" + bytes(4) * 4))
    _raises(garbage, "ValueError", "decode")


def test_same_bytes_at_one_and_many_threads(tmp_path):
    np.save(tmp_path / "t.npy", np.arange(4096, dtype=">i4").reshape(64, 64))
    (tmp_path / "t.png").write_bytes(test_png._encode(test_png._image(np.uint16, 4, (33, 17))))
    call = "__import__('hashlib').sha256(n.read_npy(sys.argv[1])[0].tobytes() + n.read_png(sys.argv[2])[0].tobytes()).hexdigest()"
    probe = f"import sys, spectramr_native as n; print({call})"
    digests = {
        threads: subprocess.run(
            [sys.executable, "-c", probe, str(tmp_path / "t.npy"), str(tmp_path / "t.png")],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
            env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
        ).stdout
        for threads in (1, 8)
    }
    assert digests[1] == digests[8] and len(digests[1]) > 60


def test_readers_work_in_a_forked_child(tmp_path):
    """A DataLoader worker forks after the parent read; the child must not hang."""
    np.savez(tmp_path / "f.npz", a=np.arange(10.0))
    (tmp_path / "f.png").write_bytes(test_png._encode(test_png._image(np.uint8, 1)))

    def reads():
        return (
            native.read_npy(str(tmp_path / "f.npz"))[0].sum(),
            native.read_png(str(tmp_path / "f.png"))[0].shape,
        )

    want = reads()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            got = reads()
            ok = got[0] == want[0] and got[1] == want[1]
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"


def test_into_rejects_an_output_aliasing_an_input():
    """rust-numpy's borrow tracking refuses a writeable `out` overlapping a read-only input."""
    allowed = np.ones((1, 8, 8), bool)
    with pytest.raises(TypeError):
        native.poisson_disc_into(allowed[0], 2.0, allowed, 0)
