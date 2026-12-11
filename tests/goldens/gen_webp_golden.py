"""Freeze Pillow's thumbnail and lossy-WebP output for ``test_webp.py`` into ``io_webp.npz``.

Run: ``source gan_mri/.venv/bin/activate; python tests/goldens/gen_webp_golden.py`` (no spectramr).

Case names carry their parameters. ``thumb_<mode>_<W>x<H>_<MW>x<MH>`` holds the input (variant
``src``) and ``Image.thumbnail((MW, MH))`` of it (variant ``thumb``), modes L / RGB / RGBA.
``lossy_<kind>_q<Q>_m<M>`` holds the input (``src``), Pillow's ``save(format="WEBP", quality=Q,
method=M)`` read back by Pillow (``pil_dec``), its file size (``pil_size``) and PSNR against the
input (``pil_psnr``), kinds ``rgb`` / ``rgba`` / ``grey`` (grey is saved as L, which Pillow
converts to RGB). The inputs are synthetic photographs: gradients, blobs and sensor noise.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _golden import save  # noqa: E402

MODES = {"L": 1, "RGB": 3, "RGBA": 4}
THUMBS = [  # (mode, W, H, MW, MH): the reduce factor is 1 for the first four, 2 and 3 after
    ("RGB", 400, 300, 120, 480),
    ("L", 400, 300, 120, 480),
    ("RGBA", 400, 300, 120, 480),
    ("RGB", 300, 400, 100, 100),
    ("RGB", 480, 200, 100, 100),
    ("L", 701, 301, 100, 100),
    ("RGBA", 703, 297, 100, 100),
    ("RGB", 1001, 83, 100, 100),
    ("RGB", 64, 48, 100, 100),
]
LOSSY = [(k, q, 4) for k in ("rgb", "rgba", "grey") for q in (50, 88, 95)] + [("rgb", 88, 0), ("rgb", 88, 6)]


def photo(h: int, w: int, c: int, rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    out = []
    for ch in range(c):
        base = 90 + 60 * np.sin(6 * x + ch) * np.cos(4 * y - ch) + 40 * (x - y)
        for _ in range(6):
            cy, cx, s = rng.random(2).tolist() + [0.03 + 0.1 * rng.random()]
            base += rng.uniform(-70, 70) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
        out.append(base + rng.normal(0, 3, (h, w)))
    a = np.clip(np.stack(out, -1), 0, 255).round().astype(np.uint8)
    if c == 4:  # a translucent disc, so premultiplication matters
        a[..., 3] = np.where(((x - 0.5) ** 2 + (y - 0.4) ** 2) < 0.12, rng.integers(20, 255, (h, w)), 255)
    return a[..., 0] if c == 1 else a


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / mse))


def main() -> None:
    rng = np.random.default_rng(20261211)
    src, thumb, dec, size, ps = {}, {}, {}, {}, {}
    for mode, w, h, mw, mh in THUMBS:
        name = f"thumb_{mode}_{w}x{h}_{mw}x{mh}"
        a = photo(h, w, MODES[mode], rng)
        im = Image.fromarray(a, mode)
        im.thumbnail((mw, mh))
        src[name], thumb[name] = a, np.asarray(im)
    for kind, q, m in LOSSY:
        name = f"lossy_{kind}_q{q}_m{m}"
        a = photo(120, 160, {"rgb": 3, "rgba": 4, "grey": 1}[kind], rng)
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="WEBP", quality=q, method=m)
        got = np.asarray(Image.open(io.BytesIO(buf.getvalue())))
        ref = np.repeat(a[..., None], 3, -1) if kind == "grey" else a
        src[name], dec[name] = a, got
        size[name], ps[name] = np.array([len(buf.getvalue())]), np.array([psnr(ref, got)])
    path = save("io_webp", {}, {"src": src, "thumb": thumb, "pil_dec": dec, "pil_size": size, "pil_psnr": ps},
                f"pillow {PIL.__version__}; libwebp {PIL.features.version('webp')}; numpy {np.__version__}")
    print(path, {k: float(v[0]) for k, v in ps.items()})


if __name__ == "__main__":
    main()
