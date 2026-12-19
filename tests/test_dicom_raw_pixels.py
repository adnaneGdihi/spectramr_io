"""`read_dicom(rescale=False)` returns pydicom's `pixel_array` bitwise; the default is unchanged."""

import io

import numpy as np
import pytest
from _dicom_oracle import ExplicitVRLittleEndian, ImplicitVRLittleEndian, _bare, native, pydicom
from spectramr_io.testing.dicom import ds, write, write_series

RNG = np.random.default_rng(7)
# (dtype, BitsStored, slope, intercept): stored range stays inside BitsStored.
CASES = [
    (np.uint16, 16, 2.5, -1.0),
    (np.uint16, 16, 1.0, 0.0),
    (np.int16, 16, 2.5, -1.0),
    (np.int16, 12, 2.5, -1.0),
    (np.uint8, 8, 0.5, 3.0),
    (np.uint16, 12, 1.0, 0.0),
]


def _pixels(dtype, bits):
    if np.dtype(dtype).kind == "i":
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    return RNG.integers(lo, hi, (6, 5), endpoint=True).astype(dtype)


def _file(tmp_path, dtype, bits, slope, inter, name="a.dcm", **kw):
    px = _pixels(dtype, bits)
    path = write(
        tmp_path / name,
        px,
        bits_stored=bits,
        instance=1,
        RescaleSlope=ds(slope),
        RescaleIntercept=ds(inter),
        **kw,
    )
    return path, pydicom.dcmread(path).pixel_array


def _same(arr, ref):
    assert arr.dtype == ref.dtype, f"{arr.dtype} vs {ref.dtype}"
    assert arr.shape == ref.shape
    assert arr.tobytes() == np.ascontiguousarray(ref).tobytes()


@pytest.mark.parametrize(("dtype", "bits", "slope", "inter"), CASES)
def test_path_and_buffer_equal_pydicom_pixel_array(tmp_path, dtype, bits, slope, inter):
    path, ref = _file(tmp_path, dtype, bits, slope, inter)
    for src in (str(path), path.read_bytes(), bytearray(path.read_bytes())):
        arr, attrs = native.read_dicom(src, rescale=False)
        _same(arr, ref)
        assert attrs["scaling_applied"] is False and attrs["rescale"] is False
        assert (attrs["scl_slope"], attrs["scl_inter"]) == (slope, inter)
        np.testing.assert_array_equal(attrs["scl_slopes"], [slope])
        np.testing.assert_array_equal(attrs["scl_inters"], [inter])


@pytest.mark.parametrize("implicit", [True, False])
@pytest.mark.parametrize(("dtype", "bits", "slope", "inter"), CASES[:4])
def test_force_on_a_bare_data_set_equals_pydicom(tmp_path, implicit, dtype, bits, slope, inter):
    ts = ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    path = write(
        tmp_path / "b.dcm",
        _pixels(dtype, bits),
        ts=ts,
        bits_stored=bits,
        RescaleSlope=ds(slope),
        RescaleIntercept=ds(inter),
    )
    data = _bare(path, implicit)
    oracle = pydicom.dcmread(io.BytesIO(data), force=True)
    oracle.file_meta.TransferSyntaxUID = ts
    _same(native.read_dicom(data, force=True, rescale=False)[0], oracle.pixel_array)
    cut = tmp_path / "cut.dcm"
    cut.write_bytes(path.read_bytes()[132:])
    _same(native.read_dicom(cut, force=True, rescale=False)[0], oracle.pixel_array)


def test_multiframe_and_selector_follow_pydicom(tmp_path):
    px = RNG.integers(-2000, 2000, (3, 4, 5)).astype(np.int16)
    path = write(tmp_path / "m.dcm", px, RescaleSlope=ds(2.5), RescaleIntercept=ds(-1))
    ref = pydicom.dcmread(path).pixel_array
    _same(native.read_dicom(str(path), rescale=False)[0], ref)
    _same(native.read_dicom(str(path), (slice(1, None), 2), rescale=False)[0], ref[1:, 2])


def test_mixed_rescale_series_is_stored_dtype_with_per_slice_slopes(tmp_path):
    def per_slice(k):
        return {"RescaleSlope": ds(1 + 0.5 * k), "RescaleIntercept": ds(-k)} if k % 2 else {}

    folder = write_series(tmp_path / "s", n=4, dtype=np.uint16, per_slice=per_slice)
    files = sorted(
        (pydicom.dcmread(f) for f in folder.iterdir()), key=lambda d: int(d.InstanceNumber)
    )
    ref = np.stack([d.pixel_array for d in files])
    arr, attrs = native.read_dicom(str(folder), rescale=False)
    _same(arr, ref)
    np.testing.assert_array_equal(attrs["scl_slopes"], [1.0, 1.5, 1.0, 2.5])
    np.testing.assert_array_equal(attrs["scl_inters"], [0.0, -1.0, 0.0, -3.0])
    assert native.read_dicom(str(folder))[0].dtype == np.float64  # default path unchanged


def test_float_dtype_converts_the_stored_samples(tmp_path):
    path, ref = _file(tmp_path, np.int16, 16, 2.5, -1.0)
    arr, _ = native.read_dicom(str(path), float_dtype="float32", rescale=False)
    assert arr.dtype == np.float32
    np.testing.assert_array_equal(arr, ref.astype(np.float32))


def test_into_equals_return(tmp_path):
    path, ref = _file(tmp_path, np.uint16, 16, 2.5, -1.0)
    out = np.empty_like(ref)
    attrs = native.read_dicom_into(str(path), out, rescale=False)
    _same(out, ref)
    assert attrs["scaling_applied"] is False
    with pytest.raises(ValueError):  # a float buffer no longer matches the stored dtype
        native.read_dicom_into(str(path), np.empty(ref.shape, np.float64), rescale=False)


def test_default_is_unchanged_and_stamps_nothing_new(tmp_path):
    path, ref = _file(tmp_path, np.uint16, 16, 2.5, -1.0)
    arr, attrs = native.read_dicom(str(path))
    explicit, explicit_attrs = native.read_dicom(str(path), rescale=True)
    assert arr.dtype == np.float64 and arr.tobytes() == explicit.tobytes()
    np.testing.assert_array_equal(arr, ref * 2.5 - 1.0)
    assert attrs.keys() == explicit_attrs.keys() and attrs["scaling_applied"] is True
    assert not {"rescale", "scl_slopes", "scl_inters"} & attrs.keys()


def test_planted_violation_an_applied_rescale_fails_the_raw_comparison(tmp_path):
    path, ref = _file(tmp_path, np.uint16, 16, 2.5, -1.0)
    applied, _ = native.read_dicom(str(path))
    with pytest.raises(AssertionError):
        _same(applied, ref)


@pytest.mark.parametrize("bad", [1, 0, "False", None, 0.0])
def test_rescale_accepts_only_a_bool(tmp_path, bad):
    path, _ = _file(tmp_path, np.uint16, 16, 2.5, -1.0)
    with pytest.raises(TypeError):
        native.read_dicom(str(path), rescale=bad)
    with pytest.raises(TypeError):
        native.read_dicom_into(str(path), np.empty((6, 5), np.uint16), rescale=bad)
