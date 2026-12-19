"""Rust DICOM reader vs the facade: dtypes, transfer syntaxes, bit masking and rescale."""

import numpy as np
import pytest
from _dicom_oracle import (
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    apply_rescale,
    assert_same,
    check,
    facade,
    native,
    native_read,
    pydicom,
)
from spectramr_io.testing.dicom import ds, write, write_series


def test_per_slice_rescale_is_applied_per_file(tmp_path):
    folder = write_series(
        tmp_path / "pet",
        dtype=np.uint16,
        per_slice=lambda k: {"RescaleSlope": ds(0.1 * (k + 1)), "RescaleIntercept": ds(-k)},
    )
    check(folder)


def test_lone_rescale_tag_differs_from_the_library_reader(tmp_path):
    """The native reader applies a lone RescaleSlope (as the retired DicomStrategy did, frozen in
    goldens/dicom_strategy.npz); `apply_rescale` needs both tags, so the library reader leaves
    the samples raw while its attrs still report scl_slope 2.0 and scaling_applied True."""
    px = np.arange(12, dtype=np.int16).reshape(3, 4)
    f = write(tmp_path / "a.dcm", px, RescaleSlope=ds(2))
    arr, attrs = native_read(f)
    ref, ref_attrs = facade(f)
    assert arr.dtype == np.float64 and np.array_equal(arr, px * 2.0)
    assert ref.dtype == np.int16 and np.array_equal(ref, px)
    assert (attrs["scl_slope"], attrs["scaling_applied"]) == (2.0, True)
    assert (ref_attrs["scl_slope"], ref_attrs["scaling_applied"]) == (2.0, True)


def test_lone_rescale_intercept_is_applied_to_a_series(tmp_path):
    """A lone RescaleIntercept is applied as a lone RescaleSlope is (slope taken as 1)."""
    folder = write_series(tmp_path / "s", n=3, RescaleIntercept=ds(-5))
    arr, attrs = native_read(folder)
    files = sorted(map(pydicom.dcmread, folder.iterdir()), key=lambda d: int(d.InstanceNumber))
    raw = np.stack([d.pixel_array for d in files])
    assert arr.dtype == np.float64 and np.array_equal(arr, raw - 5.0)
    assert (attrs["scl_slope"], attrs["scl_inter"], attrs["scaling_applied"]) == (1.0, -5.0, True)


def test_dtype_follows_the_volume_not_the_selection(tmp_path):
    """One rescaled file makes the whole series float64, so every slice of it reads alike; the
    library reader returns int16 for a picked file that carries no rescale."""
    folder = write_series(
        tmp_path / "s",
        n=4,
        per_slice=lambda k: {"RescaleSlope": ds(2), "RescaleIntercept": ds(0)} if k == 3 else {},
    )
    arr, _ = native_read(folder, (0,))
    assert arr.dtype == np.float64 and facade(folder, (0,))[0].dtype == np.int16


@pytest.mark.parametrize(
    "ts", [ImplicitVRLittleEndian, ExplicitVRBigEndian, ExplicitVRLittleEndian]
)
@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32])
def test_transfer_syntaxes_and_dtypes(tmp_path, ts, dtype):
    info = np.iinfo(dtype)
    px = np.random.default_rng(1).integers(info.min, info.max, (5, 7), endpoint=True).astype(dtype)
    f = write(tmp_path / "a.dcm", px, ts=ts, RescaleSlope=ds(1), RescaleIntercept=ds(0))
    check(f)
    g = write(tmp_path / "b.dcm", px, ts=ts)
    arr, _ = check(g)
    np.testing.assert_array_equal(arr, px)


def test_big_endian_series(tmp_path):
    folder = tmp_path / "be"
    folder.mkdir()
    for k in range(3):
        write(
            folder / f"{k}.dcm",
            np.full((4, 4), 300 * k, np.uint16),
            ts=ExplicitVRBigEndian,
            instance=k + 1,
        )
    arr, attrs = check(folder)
    assert attrs["disk_dtype"] == np.dtype(">u2") and arr.dtype.isnative


@pytest.mark.parametrize("signed", [True, False])
def test_twelve_bit_samples_with_garbage_high_bits(tmp_path, signed):
    words = np.array([[0x0FFF, 0xF805, 0x8000, 0x07FF]], dtype=np.uint16)
    f = write(tmp_path / "a.dcm", words.view(np.int16) if signed else words, bits_stored=12)
    arr, _ = check(f)
    np.testing.assert_array_equal(
        arr, apply_rescale(pydicom.dcmread(f).pixel_array, pydicom.dcmread(f))
    )


@pytest.mark.parametrize(
    "index",
    [(), (1,), (Ellipsis, slice(None, None, -1)), (slice(None, None, -1), Ellipsis, 2)],
    ids=str,
)
def test_multiframe_file(tmp_path, index):
    px = np.random.default_rng(2).integers(0, 4000, (3, 6, 5)).astype(np.uint16)
    check(write(tmp_path / "mf.dcm", px, RescaleSlope=ds(1.5), RescaleIntercept=ds(2)), index)


def test_read_into_fills_the_buffer_in_place(tmp_path):
    import torch

    folder = write_series(tmp_path / "s", RescaleSlope=ds(0.5), RescaleIntercept=ds(-1024))
    ref, ref_attrs = facade(folder, (slice(1, 5),))
    out = torch.empty(ref.shape, dtype=torch.float64)
    attrs = native.read_dicom_into(str(folder), out.numpy(), (slice(1, 5),))
    assert_same(out.numpy(), attrs, ref, ref_attrs, folder, full=False)


@pytest.mark.parametrize(
    "out", [np.empty((8, 12, 10), np.float32), np.empty((8, 12, 9))], ids=["dtype", "shape"]
)
def test_read_into_rejects_a_wrong_buffer(tmp_path, out):
    folder = write_series(tmp_path / "s", RescaleSlope=ds(0.5), RescaleIntercept=ds(-1024))
    with pytest.raises(ValueError, match="out must be"):
        native.read_dicom_into(str(folder), out)
