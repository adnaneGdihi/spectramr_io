"""``read_png(mode="L")`` against Pillow's ``convert("L")`` frozen in goldens/png_strategy.npz.

Every kind Pillow opens (grey 1-16 bit, grey+alpha, RGB, RGBA, palette; 8/16 bit; tRNS; Adam7)
must equal the golden bitwise. Corrupt files raise in a child process under the RSS ceiling of
``test_npy_png_robustness``; a palette index past PLTE reads as black, as Pillow reads it.
"""

import struct
import zlib

import numpy as np
import pytest
from _golden import Golden, same_bits
from test_npy_png_robustness import _raises

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDEN = Golden("png_strategy")
CASES = GOLDEN.out_cases("L")


@pytest.mark.parametrize("case", CASES)
def test_luma_equals_pillow_bitwise(tmp_path, case):
    got, attrs = native.read_png(str(GOLDEN.materialize(case, tmp_path)), mode="L")
    assert same_bits(got, GOLDEN.out("L", case)), case
    assert attrs["source_format"] == "png" and attrs["scaling_applied"] is False


@pytest.mark.parametrize("case", ["rgb16", "p8_adam7", "grey16", "grey8", "la8"])
def test_luma_selection_is_the_golden_indexed(tmp_path, case):
    path = str(GOLDEN.materialize(case, tmp_path))
    want = GOLDEN.out("L", case)
    for sel in [(slice(3, 20), slice(None)), (5,), (slice(None), -1), (slice(1, 30), slice(2, 40))]:
        got, _ = native.read_png(path, sel, mode="L")
        assert same_bits(got, want[sel]), sel


def test_grey8_luma_is_the_stored_image(tmp_path):
    path = str(GOLDEN.materialize("grey8", tmp_path))
    stored, _ = native.read_png(path)
    luma, _ = native.read_png(path, mode="L")
    assert same_bits(luma, stored)


def test_as_stored_read_is_unchanged(tmp_path):
    got, _ = native.read_png(str(GOLDEN.materialize("rgb8", tmp_path)))
    assert got.shape == (37, 53, 3) and got.dtype == np.uint8


def test_palette_index_past_plte_reads_black(tmp_path):
    path = str(GOLDEN.materialize("p_index_past_plte", tmp_path))
    got, _ = native.read_png(path, mode="L")
    stored, _ = native.read_png(path)
    beyond = (stored == 0).all(axis=-1)  # expanded through the decoder's zero-filled table
    assert beyond.any() and (got[beyond] == 0).all()
    assert same_bits(got, GOLDEN.out("L", "p_index_past_plte"))


@pytest.mark.parametrize("mode", ["RGB", "l", "", "I;16"])
def test_unknown_mode_raises(tmp_path, mode):
    with pytest.raises(ValueError, match="mode"):
        native.read_png(str(GOLDEN.materialize("grey8", tmp_path)), mode=mode)


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _png(w: int, h: int, depth: int, colour: int, idat: bytes, extra=b"") -> bytes:
    ihdr = struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + extra
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _call(path) -> str:
    return f"n.read_png({str(path)!r}, mode='L')"


@pytest.mark.parametrize(
    "case",
    [
        "grey16",
        "la8",
        "la16",
        "rgb8",
        "rgb16",
        "rgba8",
        "rgba16",
        "p8",
        "p4",
        "grey2",
        "rgb8_adam7",
    ],
)
def test_truncated_file_raises(tmp_path, case):
    raw = GOLDEN.materialize(case, tmp_path).read_bytes()
    cut = tmp_path / "cut.png"
    cut.write_bytes(raw[: len(raw) * 2 // 3])
    _raises(_call(cut), "ValueError")


@pytest.mark.parametrize("w, h", [(0, 4), (4, 0), (0, 0)])
@pytest.mark.parametrize("depth, colour", [(8, 2), (16, 0), (8, 3), (16, 6)])
def test_zero_dimensions_raise(tmp_path, w, h, depth, colour):
    path = tmp_path / "zero.png"
    path.write_bytes(_png(w, h, depth, colour, zlib.compress(b""), _chunk(b"PLTE", bytes(3))))
    _raises(_call(path), "ValueError", "decode")


@pytest.mark.parametrize("depth, colour", [(8, 2), (16, 6), (8, 3), (16, 0)])
def test_declared_size_past_the_file_raises(tmp_path, depth, colour):
    path = tmp_path / "huge.png"
    plte = _chunk(b"PLTE", bytes(3)) if colour == 3 else b""
    path.write_bytes(_png(1 << 20, 1 << 20, depth, colour, zlib.compress(b"\0" * 10), plte))
    _raises(_call(path), "ValueError")


def test_palette_image_without_plte_raises(tmp_path):
    path = tmp_path / "noplte.png"
    path.write_bytes(_png(4, 4, 8, 3, zlib.compress((b"\0" + bytes(4)) * 4)))
    _raises(_call(path), "ValueError")


def test_bad_row_filter_raises(tmp_path):
    path = tmp_path / "filt.png"
    path.write_bytes(_png(4, 4, 8, 2, zlib.compress((b"\x09" + bytes(12)) * 4)))
    _raises(_call(path), "ValueError")


def test_golden_records_its_libraries():
    assert "Pillow=" in GOLDEN.versions
