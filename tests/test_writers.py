"""gzip and PNG encoders of spectramr_native: oracles, bad arguments, planted violations.

PNG defaults (compression="fast", filter="adaptive") come from the output sizes below, measured
2026-12-02 on 256x256 RGB (grey repeated, as `make_grid` produces); sizes are deterministic, speed
is not measured here (native/profile/writer_encoders.py does that):

    smooth+noise: PIL level 1/6/9 = 58054/51575/43156 B
                  fast none/sub/adaptive    = 196947/108302/102501 B
                  default none/sub/adaptive =  59214/ 51688/ 49879 B
                  best none/sub/adaptive    =  56203/ 43820/ 43050 B
    uniform noise: PIL 98860..170252 B; fast 196947 B (stored); default/best ~96000 B

"fast" is the fdeflate path the png library documents as far faster than zlib; it costs ~2x the
size of PIL level 6 on smooth images, and "adaptive" halves its size against "none". A caller that
needs small files passes compression="default" (smaller than PIL level 6).
"""

import gzip
import io
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
MIB = native.GZIP_MIN_BLOCK


def _payload(n, seed=0):
    r = np.random.default_rng(seed)
    return (np.cumsum(r.integers(-2, 3, n)) % 251).astype(np.uint8)


def assert_gzip_holds(gz: bytes, data: bytes) -> None:
    """The oracle: Python's gzip must decode `gz` to exactly `data`."""
    assert gz[:2] == b"\x1f\x8b", "not a gzip stream"
    assert gzip.decompress(gz) == data


def assert_png_holds(png: bytes, pixels: np.ndarray) -> None:
    """The oracle: PIL must decode `png` to exactly `pixels` (8-bit, or 16-bit grey)."""
    got = np.asarray(Image.open(io.BytesIO(png)))
    assert got.dtype == pixels.dtype or pixels.dtype == np.uint16
    np.testing.assert_array_equal(got.astype(pixels.dtype), pixels.squeeze())


@pytest.mark.parametrize("n", [0, 1, 4097, MIB + 5])
def test_gzip_round_trips_bytes_and_numpy(n):
    data = _payload(n)
    assert_gzip_holds(native.gzip_compress(data), data.tobytes())
    assert_gzip_holds(native.gzip_compress(data.tobytes()), data.tobytes())


def test_gzip_takes_any_contiguous_buffer_and_refuses_strided_ones():
    vol = np.random.default_rng(1).standard_normal((8, 8, 4)).astype(np.float32)
    assert_gzip_holds(native.gzip_compress(memoryview(vol).cast("B")), vol.tobytes())
    assert_gzip_holds(native.gzip_compress(vol), vol.tobytes())
    with pytest.raises(ValueError, match="C-contiguous"):
        native.gzip_compress(_payload(64).reshape(8, 8)[:, ::2])


def test_gzip_is_deterministic_with_a_zero_mtime():
    data = _payload(100_000)
    a, b = native.gzip_compress(data, 6), native.gzip_compress(data, 6)
    assert a == b and a[4:8] == b"\0\0\0\0"


@pytest.mark.parametrize("level", [1, 6, 9, 12])
@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_every_level_and_thread_count_round_trips(level, threads):
    data = _payload(3 * MIB + 17, seed=level)
    gz = native.gzip_compress(data, level, threads)
    assert_gzip_holds(gz, data.tobytes())
    assert gz == native.gzip_compress(data, level, threads)


def test_threads_produce_a_multi_member_stream_of_min_blocks():
    data = _payload(3 * MIB)
    gz = native.gzip_compress(data, 6, 3)
    assert gz.count(b"\x1f\x8b\x08\x00\x00\x00\x00\x00") >= 3  # one header per member
    assert gz != native.gzip_compress(data, 6, 1)


@pytest.mark.parametrize("bad", [0, 13, -1, True])
def test_bad_levels_raise(bad):
    with pytest.raises(ValueError, match="level"):
        native.gzip_compress(b"x", bad)


@pytest.mark.parametrize("bad", [0, -2, False, native.GZIP_MAX_THREADS + 1, 1 << 40])
def test_bad_thread_counts_raise(bad, tmp_path):
    with pytest.raises(ValueError, match="threads"):
        native.gzip_compress(b"x", 6, bad)
    with pytest.raises(ValueError, match="threads"):
        native.write_nifti(tmp_path / "x.nii.gz", np.zeros((2, 2), "f4"), np.eye(4), threads=bad)
    with pytest.raises(ValueError, match="threads"):
        native.write_h5(tmp_path / "x.h5", {"a": np.zeros(2)}, threads=bad)
    assert not list(tmp_path.iterdir())


def test_write_gzip_writes_exactly_the_given_path_and_gzip_tools_accept_it(tmp_path):
    data = _payload(MIB + 3)
    path = tmp_path / "v.nii.gz"
    path.write_bytes(b"x" * (4 * MIB))  # an existing longer file is truncated, not overlaid
    inode = path.stat().st_ino
    native.write_gzip(path, data, 6, 2)
    assert_gzip_holds(path.read_bytes(), data.tobytes())
    if shutil.which("gzip"):
        subprocess.run(["gzip", "-t", str(path)], check=True)
    assert [p.name for p in tmp_path.iterdir()] == ["v.nii.gz"]
    assert path.stat().st_ino == inode  # written in place: no temp, no rename


_PLAIN = [
    lambda p, **kw: native.write_gzip(p, b"new", **kw),
    lambda p, **kw: native.write_png(p, np.zeros((2, 2), np.uint8), **kw),
]


@pytest.mark.parametrize("write", _PLAIN)
def test_the_owner_entry_points_write_in_place_and_atomic_publishes(tmp_path, write):
    target = tmp_path / "x.png"
    target.write_bytes(b"old")
    inode = target.stat().st_ino
    write(target)
    assert target.stat().st_ino == inode  # the owner's WriterService renames; nothing here does
    write(target, atomic=True)
    assert target.stat().st_ino != inode
    assert [p.name for p in tmp_path.iterdir()] == ["x.png"]


@pytest.mark.parametrize("write", _PLAIN)
def test_an_unwritable_path_raises_and_creates_nothing(tmp_path, write):
    with pytest.raises(OSError):
        write(tmp_path / "missing_dir" / "x")  # parents are the publisher's job, not created here
    with pytest.raises(OSError):
        write(tmp_path)  # a directory
    assert not list(tmp_path.iterdir())
    (tmp_path / "file").write_bytes(b"")
    with pytest.raises(OSError):
        write(tmp_path / "file" / "x", atomic=True)  # a parent that is a file
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


def test_atomic_creates_missing_parents_as_atomic_publish_does(tmp_path):
    native.write_png(tmp_path / "a" / "b.png", np.zeros((2, 2), np.uint8), atomic=True)
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["b.png"]


def test_a_rejected_argument_leaves_the_existing_target_untouched(tmp_path):
    target = tmp_path / "v.gz"
    target.write_bytes(b"old")
    with pytest.raises(ValueError):
        native.write_gzip(target, b"new", 0)
    with pytest.raises(ValueError):
        native.write_png(target, np.zeros((2, 2, 2), np.uint8))
    assert target.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1


def _images(dtype):
    r = np.random.default_rng(3)
    top = 255 if dtype == np.uint8 else 65535
    yy, xx = np.mgrid[0:64, 0:48]
    smooth = (np.hypot(yy - 32, xx - 24) / 40 * top).clip(0, top).astype(dtype)
    noisy = r.integers(0, top + 1, (64, 48), dtype=dtype)
    return {"smooth": smooth, "noisy": noisy}


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("kind", ["smooth", "noisy"])
@pytest.mark.parametrize("compression", ["fast", "default", "best"])
@pytest.mark.parametrize("filt", ["none", "sub", "adaptive"])
def test_grey_png_decodes_to_the_input_pixels(dtype, kind, compression, filt):
    img = _images(dtype)[kind]
    assert_png_holds(native.png_encode(img, compression, filt), img)
    assert_png_holds(native.png_encode(img[..., None], compression, filt), img[..., None])


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("kind", ["smooth", "noisy"])
def test_rgb_and_rgba_png_decode_to_the_input_pixels(channels, kind):
    img = np.ascontiguousarray(np.stack([_images(np.uint8)[kind]] * channels, -1))
    img[..., 0] ^= 0x5A
    assert_png_holds(native.png_encode(img), img)


@pytest.mark.parametrize("channels", [3, 4])
def test_sixteen_bit_colour_decodes_exactly_with_opencv(channels):
    cv2 = pytest.importorskip("cv2")
    img = np.random.default_rng(4).integers(0, 65536, (16, 9, channels), dtype=np.uint16)
    got = cv2.imdecode(np.frombuffer(native.png_encode(img), np.uint8), cv2.IMREAD_UNCHANGED)
    back = got[..., [2, 1, 0]] if channels == 3 else got[..., [2, 1, 0, 3]]
    np.testing.assert_array_equal(back, img)


def test_write_png_writes_exactly_the_given_path(tmp_path):
    img = _images(np.uint8)["smooth"]
    path = tmp_path / "s.png"
    native.write_png(path, img)
    assert path.read_bytes() == native.png_encode(img)
    assert [p.name for p in tmp_path.iterdir()] == ["s.png"]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4,), np.uint8),
        np.zeros((4, 4, 2), np.uint8),
        np.zeros((0, 4), np.uint8),
        np.zeros((4, 4), np.uint8)[:, ::2],
    ],
)
def test_bad_png_arrays_raise(bad):
    with pytest.raises(ValueError):
        native.png_encode(bad)


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.bool_])
def test_other_dtypes_raise(dtype):
    with pytest.raises(TypeError, match="uint8 or uint16"):
        native.png_encode(np.zeros((4, 4), dtype))


@pytest.mark.parametrize(("kw", "value"), [("compression", "balanced"), ("filter", "average")])
def test_unknown_option_names_raise(kw, value):
    with pytest.raises(ValueError, match=kw):
        native.png_encode(np.zeros((4, 4), np.uint8), **{kw: value})


# Planted violations: the equality helpers must reject a one-byte or one-pixel defect.
def test_a_one_byte_corrupted_gzip_fails_the_oracle():
    data = _payload(50_000)
    gz = bytearray(native.gzip_compress(data))
    gz[len(gz) // 2] ^= 0x01
    with pytest.raises((AssertionError, OSError, EOFError, gzip.BadGzipFile)):
        assert_gzip_holds(bytes(gz), data.tobytes())


def test_a_one_pixel_off_png_fails_the_oracle():
    img = _images(np.uint8)["smooth"]
    off = img.copy()
    off[10, 7] ^= 1
    with pytest.raises(AssertionError):
        assert_png_holds(native.png_encode(off), img)
