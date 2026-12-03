"""Writer encoders, Python vs native: gzip of a NIfTI volume and PNG of a snapshot preview.

gzip: a 128x128x64 float32 volume (4 MiB) through Python's zlib at levels 1/6/9 against the
native libdeflate encoder at the same levels, on 1 thread and on N threads (multi-member).
PNG: a 256x256 RGB preview (grey repeated, as `make_grid` produces) through PIL compress_level
1/6/9 against the native encoder's fast/default/best. Every row checks the round trip first and
records the output size in its params, so a speed number never stands without its ratio.
"""

import gzip
import io
import os

import numpy as np
from _harness import Recorder, bench, load_native, parse_args, resolve_device
from PIL import Image

VOLUME = (128, 128, 64)


def _volume() -> bytes:
    # Smooth phantom plus noise, compressible like a reconstructed magnitude, not pure noise.
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n) for n in VOLUME), indexing="ij")
    rng = np.random.default_rng(0)
    vol = np.exp(-(x**2 + y**2 + z**2) * 3) + rng.standard_normal(VOLUME) * 0.01
    return vol.astype(np.float32).tobytes()


def _preview() -> np.ndarray:
    yy, xx = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256), indexing="ij")
    grey = np.exp(-(xx**2 + yy**2) * 3) * 230 + np.random.default_rng(1).random((256, 256)) * 8
    grey = grey.clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(grey[..., None], 3, -1))


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native = load_native()
    rec = Recorder("writer_encoders", device)
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}
    data = _volume()
    many = os.cpu_count() or 1

    for level in (1, 6, 9):
        out = gzip.compress(data, compresslevel=level, mtime=0)
        assert gzip.decompress(out) == data
        rec.add(
            f"python gzip level={level}",
            f"4MiB -> {len(out)}B",
            bench(lambda lv=level: gzip.compress(data, lv, mtime=0), bytes_moved=len(data), **kw),
        )
        if native is None:
            continue
        for threads in sorted({1, many}):
            out = native.gzip_compress(data, level, threads)
            assert gzip.decompress(out) == data
            rec.add(
                f"native gzip level={level} t={threads}",
                f"4MiB -> {len(out)}B",
                bench(
                    lambda lv=level, t=threads: native.gzip_compress(data, lv, t),
                    bytes_moved=len(data),
                    **kw,
                ),
            )

    rgb = _preview()
    img = Image.fromarray(rgb)
    for level in (1, 6, 9):
        sink = io.BytesIO()
        img.save(sink, "PNG", compress_level=level)
        rec.add(
            f"PIL PNG compress_level={level}",
            f"256x256x3 {sink.tell()}B",
            bench(lambda lv=level: img.save(io.BytesIO(), "PNG", compress_level=lv), **kw),
        )
    if native is not None:
        for comp in ("fast", "default", "best"):
            out = native.png_encode(rgb, comp, "adaptive")
            assert np.array_equal(np.asarray(Image.open(io.BytesIO(out))), rgb)
            rec.add(
                f"native PNG {comp}/adaptive",
                f"256x256x3 {len(out)}B",
                bench(lambda c=comp: native.png_encode(rgb, c, "adaptive"), **kw),
            )


if __name__ == "__main__":
    main()
