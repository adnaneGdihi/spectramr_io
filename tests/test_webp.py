"""``write.write_image`` (PNG, WebP) and Pillow's ``thumbnail`` against goldens frozen from Pillow
(``goldens/gen_webp_golden.py``). Standalone: run with ``pytest --noconftest``.

What is compared, per feature:

- PNG and lossless WebP: pixel-exact, read back by Pillow (libwebp for WebP).
- ``thumbnail``: the 8-bit result of ``Image.thumbnail`` (BICUBIC, ``reducing_gap=2.0``), L / RGB /
  RGBA, on the reduce-free and the reduced paths; tolerance ``THUMB_TOL`` grey levels.
- Lossy WebP: libwebp is not reproducible by another encoder, so the files are compared by what a
  decoder makes of them. Both files are read back by Pillow; ours must score within ``PSNR_SLACK_DB``
  of Pillow's PSNR against the source and be at most ``SIZE_RATIO[method]`` times as large, at qualities
  50 / 88 / 95 (88 and method 4 are what ``reporting/dashboard/shell.py`` writes) and methods 0 / 4 / 6.
  Measured (ours vs Pillow, 160x120 synthetic photographs): PSNR ours - Pillow is -0.16 dB (rgb q95) to
  +1.66 dB (grey q88), never below -0.2 dB; size ratio 0.93-1.26 at method 4 (1.26 at the shell's
  q88 RGB), 1.50 at method 0 and 1.59 at method 6, because this encoder gains nothing from method 6.
"""

import io

import numpy as np
import pytest
from _golden import Golden
from PIL import Image

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io import write  # noqa: E402

G = Golden("io_webp")
THUMB_TOL = 0
PSNR_SLACK_DB = 1.0
SIZE_RATIO = {4: 1.3, 0: 1.7, 6: 1.7}  # per method; measured 1.03..1.26, 1.50 and 1.59
THUMBS = G.out_cases("thumb")
LOSSY = G.out_cases("pil_dec")


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0**2 / mse)


def _read(path):
    with Image.open(path) as im:
        im.load()
        return np.asarray(im)


def _rgb(a):
    return np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a


@pytest.mark.parametrize("case", THUMBS)
def test_thumbnail_matches_pillow(case):
    mw, mh = (int(v) for v in case.rsplit("_", 1)[1].split("x"))
    got = native.thumbnail_u8(G.out("src", case), mw, mh)
    want = G.out("thumb", case)
    assert got.shape == want.shape and got.dtype == np.uint8
    assert np.abs(got.astype(int) - want.astype(int)).max() <= THUMB_TOL


def test_thumbnail_keeps_a_trailing_single_channel_axis():
    a = np.zeros((40, 80, 1), np.uint8)
    assert native.thumbnail_u8(a, 20, 20).shape == (10, 20, 1)
    assert native.thumbnail_u8(a[..., 0], 20, 20).shape == (10, 20)


@pytest.mark.parametrize("case", LOSSY)
def test_lossy_webp_is_as_good_as_pillows(case, tmp_path):
    src, q, m = G.out("src", case), *(int(p[1:]) for p in case.split("_")[2:])
    out = tmp_path / "x.webp"
    write.write_image(out, src, quality=q, method=m)
    got = _read(out)
    assert got.shape == G.out("pil_dec", case).shape
    assert got.shape[-1] == (4 if src.ndim == 3 and src.shape[-1] == 4 else 3)
    ours = _psnr(_rgb(src), got)
    assert ours >= float(G.out("pil_psnr", case)[0]) - PSNR_SLACK_DB, ours
    assert out.stat().st_size <= SIZE_RATIO[m] * int(G.out("pil_size", case)[0])


@pytest.mark.parametrize("shape", [(37, 53), (37, 53, 1), (37, 53, 3), (37, 53, 4)])
def test_lossless_webp_is_pixel_exact(shape, tmp_path):
    a = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    write.write_image(tmp_path / "x.webp", a, lossless=True)
    got = _read(tmp_path / "x.webp")
    want = a if a.ndim == 3 and a.shape[-1] in (3, 4) else np.repeat(a.reshape(37, 53, 1), 3, -1)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("fmt", ["png", "webp"])
@pytest.mark.parametrize("case", THUMBS[:4])
def test_thumbnail_option_equals_pillows_thumbnail_losslessly(fmt, case, tmp_path):
    mw, mh = (int(v) for v in case.rsplit("_", 1)[1].split("x"))
    path = tmp_path / f"x.{fmt}"
    write.write_image(path, G.out("src", case), thumbnail=(mw, mh), lossless=fmt == "webp")
    want = G.out("thumb", case)
    got = _read(path)
    assert np.array_equal(got, _rgb(want) if fmt == "webp" and want.ndim == 2 else want)


def test_png_round_trips_grey_rgb_and_sixteen_bit(tmp_path):
    rng = np.random.default_rng(2)
    for a in (rng.integers(0, 256, (9, 11), dtype=np.uint8), rng.integers(0, 256, (9, 11, 3), dtype=np.uint8),
              rng.integers(0, 65536, (9, 11), dtype=np.uint16)):
        write.write_image(tmp_path / "x.png", a)
        assert np.array_equal(_read(tmp_path / "x.png"), a)


def test_the_format_follows_the_suffix_and_the_bytes_are_the_format(tmp_path):
    a = np.full((8, 8, 3), 7, np.uint8)
    write.write_image(tmp_path / "a.PNG", a)
    write.write_image(tmp_path / "b.webp", a)
    write.write_image(tmp_path / "noext", a, format="webp")
    assert (tmp_path / "a.PNG").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for n in ("b.webp", "noext"):
        raw = (tmp_path / n).read_bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"


def test_the_published_file_is_complete_and_no_temp_is_left(tmp_path):
    write.write_image(tmp_path / "x.webp", np.zeros((300, 300, 3), np.uint8))
    assert [p.name for p in tmp_path.iterdir()] == ["x.webp"]
    Image.open(tmp_path / "x.webp").load()


def test_a_replaced_file_is_replaced_whole(tmp_path):
    p = tmp_path / "x.webp"
    write.write_image(p, np.zeros((64, 64, 3), np.uint8), lossless=True)
    write.write_image(p, np.full((8, 8, 3), 9, np.uint8), lossless=True)
    assert _read(p).shape == (8, 8, 3)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"format": "jpeg"}, "x.jpg"),
        ({}, "x.jpg"),
        ({}, "x"),
        ({"format": "png"}, "x.webp"),
        ({"format": "webp"}, "x.png"),
        ({"lossless": True, "quality": 90}, "x.webp"),
        ({"lossless": True, "method": 4}, "x.webp"),
        ({"quality": 101}, "x.webp"),
        ({"quality": -1}, "x.webp"),
        ({"method": 7}, "x.webp"),
        ({"method": -1}, "x.webp"),
        ({"quality": 80}, "x.png"),
        ({"method": 4}, "x.png"),
        ({"lossless": True}, "x.png"),
        ({"compression": "best"}, "x.webp"),
        ({"filter": "none"}, "x.webp"),
        ({"compression": "zip"}, "x.png"),
        ({"thumbnail": (0, 10)}, "x.png"),
        ({"thumbnail": (10,)}, "x.png"),
        ({"thumbnail": (10.0, 10)}, "x.png"),
        ({"thumbnail": (True, 10)}, "x.png"),
    ],
)
def test_bad_options_raise_and_write_nothing(kwargs, name, tmp_path):
    with pytest.raises(ValueError):
        write.write_image(tmp_path / name, np.zeros((8, 8, 3), np.uint8), **kwargs)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad",
    [np.zeros((8, 8, 2), np.uint8), np.zeros((8,), np.uint8), np.zeros((2, 8, 8, 3), np.uint8),
     np.zeros((0, 8, 3), np.uint8), np.zeros((8, 0), np.uint8), np.zeros((8, 8, 3), np.uint8)[::2]],
)
def test_bad_arrays_raise_for_webp(bad, tmp_path):
    with pytest.raises(ValueError):
        write.write_image(tmp_path / "x.webp", bad)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int64])
def test_webp_wants_uint8(dtype, tmp_path):
    with pytest.raises(TypeError):
        write.write_image(tmp_path / "x.webp", np.zeros((8, 8), dtype))
    assert list(tmp_path.iterdir()) == []


def test_thumbnail_wants_uint8(tmp_path):
    with pytest.raises(TypeError):
        write.write_image(tmp_path / "x.png", np.zeros((8, 8), np.float32), thumbnail=(4, 4))
