"""``read_jpeg`` against Pillow's decode of Pillow-encoded files.

The decoder is ``jpeg-decoder``, whose IDCT and YCbCr conversion are not libjpeg-turbo's, so the
comparison is a bound (``MAX_DIFF``) rather than bitwise equality.

Measured against Pillow 12.3 (libjpeg-turbo) over 6 photographs (scikit-image, scikit-learn and
matplotlib samples) plus synthetic images, each as grey and RGB, baseline and progressive,
subsampling 4:4:4, 4:2:2 and 4:2:0, quality 30 to 95, and the original files: the worst absolute
difference is 5 for ``mode=None`` (RGB, 4:2:2, quality 90) and 2 for ``mode="L"``; grey is 1.
``MAX_DIFF`` is that worst case plus 1. A violation of it is planted in the test below.
"""

import io

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
PIL = pytest.importorskip("PIL.Image")

MAX_DIFF = {None: 6, "L": 3}  # measured worst case (5, 2) + 1


def _image(h, w, rgb, seed=0):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = [127 + 100 * np.sin(x / (7 + 5 * c)) * np.cos(y / (11 + 3 * c)) for c in range(3)]
    a = np.clip(np.stack(base, -1) + r.normal(0, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    return a if rgb else a[..., 0]


def _encode(a, **kw):
    b = io.BytesIO()
    PIL.fromarray(a).save(b, "JPEG", **kw)
    return b.getvalue()


def _cases():
    c = {}
    for sub in (0, 1, 2):
        c[f"rgb_s{sub}"] = _encode(_image(67, 91, True), quality=80, subsampling=sub)
    c["rgb_prog"] = _encode(_image(130, 77, True), quality=85, progressive=True)
    c["grey"] = _encode(_image(65, 103, False), quality=90)
    c["grey_prog"] = _encode(_image(65, 103, False), quality=70, progressive=True)
    c["tiny"] = _encode(_image(1, 1, True), quality=90)
    return c


def _real_cases():
    """Photographs re-encoded across the encoder settings; skipped where the packages are absent."""
    out = {}
    try:
        from pathlib import Path

        import skimage.data as sd

        src = Path(sd.__file__).parent / "retina.jpg"
        rgb = np.asarray(PIL.open(src).convert("RGB"))
        for sub in (0, 1, 2):
            out[f"retina_s{sub}"] = _encode(rgb, quality=90, subsampling=sub)
        out["retina_prog"] = _encode(rgb, quality=90, subsampling=1, progressive=True)
        out["retina_grey"] = _encode(np.asarray(PIL.open(src).convert("L")), quality=90)
        out["retina_orig"] = src.read_bytes()
    except (ImportError, OSError):
        pass
    return out


CASES = {**_cases(), **_real_cases()}


def _pillow(raw, mode):
    im = PIL.open(io.BytesIO(raw))
    return np.asarray(im.convert(mode) if mode else im)


def _within(got, want, bound):
    return got.shape == want.shape and np.abs(got.astype(int) - want.astype(int)).max() <= bound


@pytest.mark.parametrize("mode", [None, "L"])
@pytest.mark.parametrize("name", CASES)
def test_decode_is_within_the_pinned_bound_of_pillow(name, mode, tmp_path):
    raw = CASES[name]
    want = _pillow(raw, mode)
    path = tmp_path / "a.jpg"
    path.write_bytes(raw)
    for src in (raw, bytearray(raw), memoryview(raw), str(path)):
        got, attrs = native.read_jpeg(src, mode=mode)
        assert got.dtype == np.uint8 and _within(got, want, MAX_DIFF[mode]), name
        assert attrs["source_format"] == "jpeg"


def test_selection_is_the_full_decode_indexed():
    full, _ = native.read_jpeg(CASES["rgb_s2"])
    for sel in [(slice(3, 20), slice(None)), (5,), (slice(None), -1), (slice(1, 30), slice(2, 40), 1)]:
        got, _ = native.read_jpeg(CASES["rgb_s2"], sel)
        assert np.array_equal(got, full[sel]), sel


@pytest.mark.parametrize("mode", [None, "L"])
def test_planted_violation_turns_the_bound_red(mode):
    want = _pillow(CASES["rgb_s1"], mode)
    got, _ = native.read_jpeg(CASES["rgb_s1"], mode=mode)
    bad = got.astype(int)
    bad.flat[0] = want.flat[0] + MAX_DIFF[mode] + 1
    assert _within(got, want, MAX_DIFF[mode]) and not _within(bad, want, MAX_DIFF[mode])


@pytest.mark.parametrize("mode", ["RGB", "l", "", "F"])
def test_unknown_mode_raises(mode):
    with pytest.raises(ValueError, match="mode"):
        native.read_jpeg(CASES["grey"], mode=mode)


def test_corrupt_and_unsupported_raise():
    raw = CASES["rgb_s1"]
    with pytest.raises(ValueError):
        native.read_jpeg(raw[: len(raw) // 2])
    with pytest.raises(ValueError):
        native.read_jpeg(b"not a jpeg")
    cmyk = io.BytesIO()
    PIL.fromarray(np.zeros((8, 8, 4), np.uint8), "CMYK").save(cmyk, "JPEG")
    with pytest.raises(NotImplementedError, match="CMYK"):
        native.read_jpeg(cmyk.getvalue())
    with pytest.raises(TypeError):
        native.read_jpeg(3.5)
