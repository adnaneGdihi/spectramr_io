"""Compressed DICOM pixels against independent coders, bit for bit, and damaged streams.

RLE streams come from pydicom's encoder. JPEG lossless and JPEG-LS streams come from
``_jpeg_encoders``, which GDCM (through SimpleITK) must also decode, and from GDCM itself; JPEG
2000 streams from Pillow (OpenJPEG) and GDCM. pydicom's own conformance files are read too.
"""

import io

import numpy as np
import pytest
from _jpeg_encoders import jpeg_lossless, jpeg_ls
from spectramr_io import _native
from spectramr_io.testing.dicom import enhanced, write

pydicom = pytest.importorskip("pydicom")

RLE = "1.2.840.10008.1.2.5"
LOSSLESS, SV1 = "1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70"
LS, J2K = "1.2.840.10008.1.2.4.80", "1.2.840.10008.1.2.4.90"


def image(bits, kind="mixed", shape=(33, 29), seed=0):
    r = np.random.default_rng(seed)
    top = (1 << bits) - 1
    x = {
        "noise": lambda: r.integers(0, top + 1, shape),
        "smooth": lambda: (
            np.add.outer(np.arange(shape[0]) ** 2, 7 * np.arange(shape[1])) % (top + 1)
        ),
        "flat": lambda: np.zeros(shape, int),
        "mixed": lambda: np.where(r.random(shape) < 0.03, r.integers(0, top + 1, shape), top // 2),
    }[kind]()
    return x.astype(np.uint8 if bits <= 8 else np.uint16)


def rle(x):
    from pydicom.pixels.encoders import RLELosslessEncoder

    signed = int(x.dtype.kind == "i")
    return RLELosslessEncoder.encode(
        x,
        rows=x.shape[0],
        columns=x.shape[1],
        samples_per_pixel=1,
        bits_allocated=8 * x.itemsize,
        bits_stored=8 * x.itemsize,
        pixel_representation=signed,
        photometric_interpretation="MONOCHROME2",
        encoding_plugin="pydicom",
        number_of_frames=1,
    )


def j2k(x):
    image = pytest.importorskip("PIL.Image")
    out = io.BytesIO()
    image.fromarray(x).save(out, "JPEG2000", irreversible=False, no_jp2=True)
    return out.getvalue()


def coded(x, ts, bits):
    return {
        RLE: lambda: rle(x),
        SV1: lambda: jpeg_lossless(x, bits),
        LS: lambda: jpeg_ls(x, bits),
        J2K: lambda: j2k(x),
    }[ts]()


def raw(path, **kw):
    return _native.read_dicom(path, rescale=False, **kw)[0]


CASES = [(ts, b) for ts in (SV1, LS) for b in (8, 10, 12, 16)]
CASES += [(RLE, 8), (RLE, 16), (J2K, 8), (J2K, 16)]


@pytest.mark.parametrize("kind", ["noise", "smooth", "flat", "mixed"])
@pytest.mark.parametrize(("ts", "bits"), CASES)
def test_every_codec_gives_back_the_encoded_samples(tmp_path, ts, bits, kind):
    x = image(bits, kind)
    f = write(tmp_path / "a.dcm", x, ts=ts, bits_stored=bits, encoded=[coded(x, ts, bits)])
    got = raw(f)
    assert got.dtype == x.dtype
    np.testing.assert_array_equal(got, x)
    np.testing.assert_array_equal(raw(f.read_bytes()), x)


@pytest.mark.parametrize("bits", [2, 7, 12])
def test_low_precision_jpegls_and_custom_thresholds(tmp_path, bits):
    x = image(bits, "noise")
    f = write(tmp_path / "a.dcm", x, ts=LS, bits_stored=bits, encoded=[jpeg_ls(x, bits)])
    np.testing.assert_array_equal(raw(f), x)
    top = (1 << bits) - 1
    preset = (top, 1, min(2, top), min(9, top), 64)
    f = write(tmp_path / "b.dcm", x, ts=LS, bits_stored=bits, encoded=[jpeg_ls(x, bits, preset)])
    np.testing.assert_array_equal(raw(f), x)
    other = jpeg_ls(x, bits, (*preset[:4], 31))
    f = write(tmp_path / "c.dcm", x, ts=LS, bits_stored=bits, encoded=[other])
    with pytest.raises(NotImplementedError, match="RESET 31"):
        raw(f)


@pytest.mark.parametrize("predictor", range(1, 8))
@pytest.mark.parametrize("bits", [8, 12, 16])
def test_jpeg_lossless_predictors(tmp_path, predictor, bits):
    for kind in ("noise", "mixed"):
        x = image(bits, kind)
        stream = [jpeg_lossless(x, bits, predictor)]
        f = write(tmp_path / f"{kind}.dcm", x, ts=LOSSLESS, bits_stored=bits, encoded=stream)
        np.testing.assert_array_equal(raw(f), x)


@pytest.mark.parametrize("ts", [RLE, LS, SV1])
def test_signed_samples_keep_their_bits(tmp_path, ts):
    x = np.random.default_rng(1).integers(-32768, 32768, (17, 12)).astype(np.int16)
    stream = rle(x) if ts == RLE else coded(x.view(np.uint16), ts, 16)
    f = write(tmp_path / "a.dcm", x, ts=ts, encoded=[stream])
    got = raw(f)
    assert got.dtype == np.int16
    np.testing.assert_array_equal(got, x)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16])
@pytest.mark.parametrize("compressor", ["JPEG", "JPEG2000"])
def test_files_gdcm_compressed(tmp_path, dtype, compressor):
    sitk = pytest.importorskip("SimpleITK")
    if (dtype, compressor) == (np.uint8, "JPEG"):
        pytest.skip("GDCM writes baseline JPEG for 8 bits")
    x = image(12, "smooth", (40, 31)).astype(int)
    x = (x // 16 if dtype == np.uint8 else x - 700 * (dtype == np.int16)).astype(dtype)
    w = sitk.ImageFileWriter()
    w.SetImageIO("GDCMImageIO")
    w.UseCompressionOn()
    w.SetCompressor(compressor)
    w.SetFileName(str(tmp_path / "a.dcm"))
    w.Execute(sitk.GetImageFromArray(x))
    ts = pydicom.dcmread(tmp_path / "a.dcm").file_meta.TransferSyntaxUID
    assert ts == {"JPEG": SV1, "JPEG2000": J2K}[compressor]
    np.testing.assert_array_equal(raw(tmp_path / "a.dcm").reshape(x.shape), x)


@pytest.mark.parametrize("name", ["RLE", "jp2klossless", "jpeg_ls_lossless"])
def test_pydicom_conformance_files(name):
    from pydicom.data import get_testdata_file

    want = raw(get_testdata_file("MR_small.dcm"))
    np.testing.assert_array_equal(raw(get_testdata_file(f"MR_small_{name}.dcm")), want)


@pytest.mark.parametrize("ts", [LS, SV1])
def test_gdcm_decodes_the_test_encoders_the_same_way(tmp_path, ts):
    sitk = pytest.importorskip("SimpleITK")
    for bits in (8, 12, 16):
        x = image(bits)
        f = write(
            tmp_path / f"{bits}.dcm", x, ts=ts, bits_stored=bits, encoded=[coded(x, ts, bits)]
        )
        other = sitk.GetArrayFromImage(sitk.ReadImage(str(f))).reshape(x.shape)
        np.testing.assert_array_equal(other, x)
        np.testing.assert_array_equal(raw(f), other)


@pytest.mark.parametrize("ts", [RLE, SV1, LS, J2K])
@pytest.mark.parametrize("table", [True, False])
@pytest.mark.parametrize("parts", [1, 3])
def test_frames_and_fragments(tmp_path, ts, table, parts):
    x = np.stack([image(16, "noise", seed=k) for k in range(4)])
    f = write(
        tmp_path / "a.dcm",
        x,
        ts=ts,
        encoded=[coded(p, ts, 16) for p in x],
        fragments=parts,
        offset_table=table,
    )
    if ts == RLE and parts == 3 and not table:
        # PS3.5 A.4.2: an RLE frame is one fragment, and nothing marks where a frame begins.
        with pytest.raises(ValueError, match="fragment"):
            raw(f)
        return
    np.testing.assert_array_equal(raw(f), x)
    np.testing.assert_array_equal(raw(f, selector=(slice(2, 3),)), x[2:3])


def test_rescale_and_geometry_apply_to_compressed_enhanced_frames(tmp_path):
    f = enhanced(tmp_path / "e.dcm", order=[2, 0, 1], n=3, shared_rescale=(0.5, -3.0))
    plain, attrs = _native.read_dicom(f)
    d = pydicom.dcmread(f)
    d.compress(RLE, encoding_plugin="pydicom")
    d.save_as(tmp_path / "r.dcm")
    got, other = _native.read_dicom(tmp_path / "r.dcm")
    np.testing.assert_array_equal(got, plain)
    np.testing.assert_array_equal(attrs["affine"], other["affine"])


@pytest.mark.parametrize("ts", [RLE, SV1, LS, J2K])
def test_truncated_and_damaged_streams_raise_or_decode_and_never_abort(tmp_path, ts):
    x = image(12, "mixed", (15, 14))
    good = coded(x, ts, 12)
    r = np.random.default_rng(3)
    f = tmp_path / "a.dcm"

    def read(stream):
        write(f, x, ts=ts, bits_stored=12 if ts in (SV1, LS) else 16, encoded=[stream])
        try:
            return raw(f)
        except (ValueError, NotImplementedError):
            return None

    np.testing.assert_array_equal(read(good), x)
    half = [read(good[:n]) for n in range(1, len(good) // 2, 7)]
    assert all(v is None for v in half)
    for n in range(len(good) // 2, len(good), 5):
        read(good[:n])
    for _ in range(150):
        b = bytearray(good)
        for at in r.integers(0, len(b), 3):
            b[at] = r.integers(0, 256)
        got = read(bytes(b))
        assert got is None or got.shape == x.shape


@pytest.mark.parametrize("ts", [RLE, SV1, LS, J2K])
def test_a_stream_of_another_size_raises(tmp_path, ts):
    small = coded(image(12, "noise", (15, 14)), ts, 12)
    for shape in ((15, 13), (30, 14)):
        f = write(tmp_path / "a.dcm", np.zeros(shape, np.uint16), ts=ts, encoded=[small])
        with pytest.raises(ValueError):
            raw(f)


@pytest.mark.parametrize("ts", [RLE, SV1, LS, J2K])
def test_a_header_far_larger_than_the_stream_is_refused_before_allocating(tmp_path, ts):
    x = image(12, "flat", (8, 8))
    f = write(tmp_path / "a.dcm", x, ts=ts, encoded=[coded(x, ts, 12)], NumberOfFrames=60000)
    d = pydicom.dcmread(f)
    d.Rows = d.Columns = 65535
    d.save_as(f)
    with pytest.raises(ValueError):
        raw(f)


@pytest.mark.parametrize(
    "ts", ["1.2.840.10008.1.2.4.50", "1.2.840.10008.1.2.4.81", "1.2.840.10008.1.2.4.91"]
)
def test_lossy_syntaxes_are_refused_by_name(tmp_path, ts):
    f = write(tmp_path / "a.dcm", image(8), ts=ts, encoded=[b"\xff\xd8\xff\xd9"])
    with pytest.raises(ValueError, match=ts.replace(".", r"\.")):
        raw(f)
