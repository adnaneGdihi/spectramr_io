"""Freeze Pillow's ``Image.open(path).convert("L")`` into ``png_strategy.npz``.

That is ``load_grayscale_png``'s decode (``datasets/utils/image_volume_utils.py``) before its
float cast and ``/ 255``. Run from the repository root:
    python native/tests/goldens/make_png_golden.py

Variant ``L`` holds the uint8 image per case. Kinds Pillow writes come from Pillow (adaptive row
filters); the rest, and every Adam7 file, from the raw writer here (filter type 0).
"""

from __future__ import annotations

import io
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import PIL
from _golden import save
from PIL import Image

H, W = 37, 53
COLOUR = {"grey": 0, "rgb": 2, "p": 3, "la": 4, "rgba": 6}
ADAM7 = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
]


def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _row(samples: np.ndarray, depth: int) -> bytes:
    """One row of samples (W, C) or (W,) to its stored bytes, prefixed by filter type 0."""
    flat = samples.reshape(-1)
    if depth == 16:
        return b"\0" + flat.astype(">u2").tobytes()
    if depth == 8:
        return b"\0" + flat.astype(np.uint8).tobytes()
    per = 8 // depth
    padded = np.concatenate([flat, np.zeros((-len(flat)) % per, np.uint8)]).astype(np.uint8)
    packed = np.zeros(len(padded) // per, np.uint8)
    for k in range(per):
        packed |= padded[k::per] << (8 - depth * (k + 1))
    return b"\0" + packed.tobytes()


def raw_png(img: np.ndarray, depth: int, colour: str, *, adam7=False, extra=()) -> bytes:
    """`img` (H, W) or (H, W, C) samples; `extra` chunks go before IDAT (PLTE, tRNS)."""
    h, w = img.shape[:2]
    ihdr = struct.pack(">IIBBBBB", w, h, depth, COLOUR[colour], 0, 0, int(adam7))
    if adam7:
        rows = []
        for x0, y0, dx, dy in ADAM7:
            sub = img[y0::dy, x0::dx]
            if sub.shape[0] and sub.shape[1]:
                rows += [_row(r, depth) for r in sub]
    else:
        rows = [_row(r, depth) for r in img]
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    for kind, data in extra:
        out += chunk(kind, data)
    return out + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def pil_png(im: Image.Image, **kw) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG", **kw)
    return b.getvalue()


def cases(rng: np.random.Generator) -> dict[str, bytes]:
    u8 = lambda *s: rng.integers(0, 256, s, dtype=np.uint8)  # noqa: E731
    u16 = lambda *s: rng.integers(0, 65536, s, dtype=np.uint16)  # noqa: E731
    g16 = u16(H, W)
    g16[:4] = rng.integers(0, 300, (4, W))  # values below and just above the clip
    pal = u8(256, 3)
    idx = rng.integers(0, 200, (H, W), dtype=np.uint8)
    p = Image.fromarray(idx, "P")
    p.putpalette(pal[:200].ravel().tolist())
    idx4 = rng.integers(0, 16, (H, W), dtype=np.uint8)
    p4 = Image.fromarray(idx4, "P")
    p4.putpalette(pal[:16].ravel().tolist())
    plte = (b"PLTE", pal[:200].tobytes())
    out = {
        "grey8": pil_png(Image.fromarray(u8(H, W), "L")),
        "grey8_1x1": pil_png(Image.fromarray(u8(1, 1), "L")),
        "grey8_adam7": raw_png(u8(H, W), 8, "grey", adam7=True),
        "grey8_trns": raw_png(u8(H, W), 8, "grey", extra=[(b"tRNS", struct.pack(">H", 7))]),
        "grey16": raw_png(g16, 16, "grey"),
        "grey16_adam7": raw_png(g16, 16, "grey", adam7=True),
        "grey16_trns": raw_png(g16, 16, "grey", extra=[(b"tRNS", struct.pack(">H", 9))]),
        "la8": pil_png(Image.fromarray(u8(H, W, 2), "LA")),
        "la16": raw_png(u16(H, W, 2), 16, "la"),
        "la16_adam7": raw_png(u16(H, W, 2), 16, "la", adam7=True),
        "rgb8": pil_png(Image.fromarray(u8(H, W, 3), "RGB")),
        "rgb8_1x1": pil_png(Image.fromarray(u8(1, 1, 3), "RGB")),
        "rgb8_adam7": raw_png(u8(H, W, 3), 8, "rgb", adam7=True),
        "rgb8_adam7_1x9": raw_png(u8(1, 9, 3), 8, "rgb", adam7=True),
        "rgb8_trns": raw_png(
            u8(H, W, 3), 8, "rgb", extra=[(b"tRNS", struct.pack(">HHH", 1, 2, 3))]
        ),
        "rgb16": raw_png(u16(H, W, 3), 16, "rgb"),
        "rgb16_adam7": raw_png(u16(H, W, 3), 16, "rgb", adam7=True),
        "rgba8": pil_png(Image.fromarray(u8(H, W, 4), "RGBA")),
        "rgba8_adam7": raw_png(u8(H, W, 4), 8, "rgba", adam7=True),
        "rgba16": raw_png(u16(H, W, 4), 16, "rgba"),
        "rgba16_adam7": raw_png(u16(H, W, 4), 16, "rgba", adam7=True),
        "p8": pil_png(p),
        "p8_trns": pil_png(p, transparency=bytes(u8(200))),
        "p4": pil_png(p4, bits=4),
        "p8_adam7": raw_png(idx, 8, "p", adam7=True, extra=[plte]),
        "p2_adam7": raw_png(idx % 4, 2, "p", adam7=True, extra=[(b"PLTE", pal[:4].tobytes())]),
        "p1": raw_png(idx % 2, 1, "p", extra=[(b"PLTE", pal[:2].tobytes())]),
        "p_index_past_plte": raw_png(idx % 8, 8, "p", extra=[(b"PLTE", pal[:4].tobytes())]),
    }
    for d in (1, 2, 4):
        vals = rng.integers(0, 1 << d, (H, W), dtype=np.uint8)
        out[f"grey{d}"] = raw_png(vals, d, "grey")
        out[f"grey{d}_trns"] = raw_png(vals, d, "grey", extra=[(b"tRNS", struct.pack(">H", 1))])
    out["grey4_adam7"] = raw_png(rng.integers(0, 16, (H, W), dtype=np.uint8), 4, "grey", adam7=True)
    return out


def main() -> None:
    rng = np.random.default_rng(20261204)
    files, outs = {}, {"L": {}}
    for case, raw in cases(rng).items():
        files[case] = {f"{case}.png": raw}
        with Image.open(io.BytesIO(raw)) as im:
            outs["L"][case] = np.array(im.convert("L"))
    versions = f"numpy={np.__version__} Pillow={PIL.__version__}"
    print(save("png_strategy", files, outs, versions))


if __name__ == "__main__":
    main()
