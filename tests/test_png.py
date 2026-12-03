"""Native PNG decode against goldens: the numpy array a file was encoded from, and Pillow's decode.

``_encode`` is a minimal PNG writer (zlib, filter 0, optional Adam7), so 16-bit RGB/RGBA, which
Pillow cannot write, have a golden too. Palette images must match Pillow's ``convert("RGB")``
(``"RGBA"`` with transparency). Grey below 8 bits, tRNS on a non-palette image and animation
must raise naming the feature.
"""

import struct
import zlib

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

COLOUR = {1: 0, 2: 4, 3: 2, 4: 6}  # channels -> PNG colour type (grey, grey+alpha, RGB, RGBA)
ADAM7 = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
]


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _encode(img: np.ndarray, interlace: bool = False) -> bytes:
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    depth = img.dtype.itemsize * 8
    big = img.astype(img.dtype.newbyteorder(">")).reshape(h, w, channels)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    raw = b""
    for x0, y0, dx, dy in passes:
        sub = big[y0::dy, x0::dx]
        if sub.size:
            raw += b"".join(b"\0" + row.tobytes() for row in sub)
    ihdr = struct.pack(">IIBBBBB", w, h, depth, COLOUR[channels], 0, 0, int(interlace))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _image(dtype, channels, shape=(7, 5)) -> np.ndarray:
    full = shape if channels == 1 else (*shape, channels)
    return (
        np.random.default_rng(channels)
        .integers(0, np.iinfo(dtype).max, full, endpoint=True)
        .astype(dtype)
    )


def _same(got: np.ndarray, want: np.ndarray) -> None:
    assert got.dtype == want.dtype and got.dtype.isnative
    assert got.shape == want.shape
    assert got.tobytes() == np.ascontiguousarray(want).tobytes()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
@pytest.mark.parametrize("interlace", [False, True])
def test_matches_the_encoded_array(tmp_path, dtype, channels, interlace):
    want = _image(dtype, channels)
    path = tmp_path / "x.png"
    path.write_bytes(_encode(want, interlace))
    got, attrs = native.read_png(str(path))
    _same(got, want)
    assert attrs["shape_on_disk"] == want.shape
    assert attrs["disk_dtype"] == np.dtype(">u2" if dtype == np.uint16 else "u1")


@pytest.mark.parametrize(
    "sel", [0, (slice(1, 6, 2),), (Ellipsis, 1), (-1, slice(None, None, -1), 2)], ids=str
)
def test_selections_match_numpy_indexing(tmp_path, sel):
    want = _image(np.uint16, 3)
    path = tmp_path / "s.png"
    path.write_bytes(_encode(want))
    _same(native.read_png(str(path), sel)[0], want[sel])


@pytest.mark.parametrize(
    ("mode", "dtype", "channels"),
    [
        ("L", np.uint8, 1),
        ("LA", np.uint8, 2),
        ("RGB", np.uint8, 3),
        ("RGBA", np.uint8, 4),
        ("I;16", np.uint16, 1),
    ],
)
def test_matches_pillow(tmp_path, mode, dtype, channels):
    image = pytest.importorskip("PIL.Image")
    want = _image(dtype, channels, (9, 6))
    path = tmp_path / "p.png"
    image.fromarray(want).save(path)
    assert image.open(path).mode == mode
    _same(native.read_png(str(path))[0], np.asarray(image.open(path)).astype(dtype))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("transparent", [False, True])
def test_palette_expands_like_pillow_convert(tmp_path, bits, transparent):
    image = pytest.importorskip("PIL.Image")
    n = 1 << bits
    idx = np.random.default_rng(bits).integers(0, n, (8, 11)).astype(np.uint8)
    img = image.frombytes("P", (11, 8), idx.tobytes())
    img.putpalette(np.random.default_rng(1).integers(0, 256, 3 * n).astype(np.uint8).tobytes())
    path = tmp_path / "pal.png"
    kw = {"transparency": bytes(range(0, 256, 256 // n))[:n]} if transparent else {}
    img.save(path, bits=bits, **kw)
    oracle = image.open(path)
    want = np.asarray(oracle.convert("RGBA" if "transparency" in oracle.info else "RGB"))
    _same(native.read_png(str(path))[0], want)


def test_planted_violations_raise(tmp_path):
    image = pytest.importorskip("PIL.Image")
    image.fromarray(np.eye(8, dtype=bool)).save(tmp_path / "bits.png")
    with pytest.raises(NotImplementedError, match="below 8"):
        native.read_png(str(tmp_path / "bits.png"))
    image.fromarray(_image(np.uint8, 3)).save(tmp_path / "trns.png", transparency=(1, 2, 3))
    with pytest.raises(NotImplementedError, match="tRNS"):
        native.read_png(str(tmp_path / "trns.png"))
    frames = [image.fromarray(_image(np.uint8, 3)) for _ in range(2)]
    frames[0].save(tmp_path / "anim.png", save_all=True, append_images=frames[1:])
    with pytest.raises(NotImplementedError, match="animated"):
        native.read_png(str(tmp_path / "anim.png"))
    good = tmp_path / "g.png"
    good.write_bytes(_encode(_image(np.uint8, 1)))
    (tmp_path / "cut.png").write_bytes(good.read_bytes()[:-30])
    with pytest.raises((ValueError, OSError)):
        native.read_png(str(tmp_path / "cut.png"))
    with pytest.raises(IndexError):
        native.read_png(str(good), (7,))
