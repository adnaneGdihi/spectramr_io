"""Rust DICOM reader vs the standard: Enhanced MR functional groups (PS3.3 C.7.6.16), the image
pixel module (C.7.6.3), the attrs it exposes, and the public pydicom conformance files."""

import numpy as np
import pytest
from _dicom_oracle import check_world, expected_pixels, native_read, pydicom, sources
from spectramr_io.testing.dicom import ds, enhanced, stack, write


def test_enhanced_mr_per_frame_rescale(tmp_path):
    """Defect 2: rescale lives in the per-frame Pixel Value Transformation macro."""
    f = enhanced(tmp_path / "e.dcm", frame_rescale=lambda k: (0.5 + k, -10.0 * k))
    arr, attrs = native_read(f)
    assert arr.dtype == np.float64
    check_world(arr, attrs["affine"], sources(f))


def test_enhanced_mr_shared_rescale_and_frames_out_of_order(tmp_path):
    f = enhanced(tmp_path / "e.dcm", order=[3, 0, 4, 1, 2], shared_rescale=(2.5, -7.0))
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))
    assert attrs["spacing"] == pytest.approx((0.7, 1.1, 3.0), abs=1e-9)


def test_enhanced_mr_without_rescale_keeps_the_stored_type(tmp_path):
    f = enhanced(tmp_path / "e.dcm")
    arr, attrs = native_read(f)
    assert arr.dtype == np.uint16
    check_world(arr, attrs["affine"], sources(f))


def test_enhanced_mr_macro_in_both_groups_raises(tmp_path):
    f = enhanced(tmp_path / "e.dcm", both_groups=True)
    with pytest.raises(ValueError, match=r"PixelValueTransformation.*both"):
        native_read(f)


def test_enhanced_mr_frame_selection(tmp_path):
    f = enhanced(tmp_path / "e.dcm", order=[2, 0, 1, 4, 3], shared_rescale=(2.0, 1.0))
    arr, _ = native_read(f)
    np.testing.assert_array_equal(native_read(f, (slice(1, 4), 2))[0], arr[1:4, 2])


def test_high_bit_must_be_bits_stored_minus_one(tmp_path):
    f = write(tmp_path / "a.dcm", np.zeros((3, 3), np.uint16), bits_stored=12, HighBit=15)
    with pytest.raises(ValueError, match="HighBit 15"):
        native_read(f)


def test_monochrome1_values_unchanged_and_named(tmp_path):
    px = np.arange(12, dtype=np.uint16).reshape(3, 4)
    f = write(tmp_path / "a.dcm", px, PhotometricInterpretation="MONOCHROME1")
    arr, attrs = native_read(f)
    np.testing.assert_array_equal(arr, px)
    assert attrs["photometric"] == "MONOCHROME1"


def test_signed_twelve_bit_series_is_sign_extended(tmp_path):
    words = np.array([0x0FFF, 0x0800, 0x07FF, 0x0001], np.uint16).view(np.int16)
    f = write(tmp_path / "a.dcm", words.reshape(2, 2), bits_stored=12)
    arr, _ = native_read(f)
    np.testing.assert_array_equal(arr, [[-1, -2048], [2047, 1]])


@pytest.mark.parametrize(
    "tags",
    [
        {"ImageType": ["ORIGINAL", "PRIMARY", "M", "MOSAIC"]},
        {"PhotometricInterpretation": "PALETTE COLOR"},
    ],
    ids=["mosaic", "palette"],
)
def test_unsupported_images_raise(tmp_path, tags):
    f = write(tmp_path / "a.dcm", np.zeros((4, 4), np.uint16), **tags)
    with pytest.raises(ValueError, match=r"MOSAIC|PALETTE"):
        native_read(f)


def test_siemens_private_mosaic_count_raises(tmp_path):
    f = write(tmp_path / "a.dcm", np.zeros((4, 4), np.uint16))
    d = pydicom.dcmread(f)
    block = d.private_block(0x0019, "SIEMENS MR HEADER", create=True)
    block.add_new(0x0A, "US", 16)
    d.save_as(f)
    with pytest.raises(ValueError, match="NumberOfImagesInMosaic"):
        native_read(f)


def test_mr_acquisition_attrs(tmp_path):
    f = stack(
        tmp_path / "s",
        n=3,
        RepetitionTime=ds(2000),
        EchoTime=ds(30),
        FlipAngle=ds(90),
        MagneticFieldStrength=ds(3),
        InPlanePhaseEncodingDirection="ROW",
        DiffusionBValue=1000.0,
        DiffusionGradientOrientation=[0.0, 0.6, 0.8],
    )
    _, a = native_read(f)
    q = a["acquisition"]
    assert (q["repetition_time"], q["echo_time"], q["flip_angle"]) == (2000.0, 30.0, 90.0)
    assert q["magnetic_field_strength"] == 3.0 and q["phase_encode_direction"] == "ROW"
    assert q["diffusion_b_value"] == 1000.0
    assert q["diffusion_gradient_orientation"] == (0.0, 0.6, 0.8)
    assert a["frame"] == "LPS" and a["photometric"] == "MONOCHROME2"
    _, b = native_read(stack(tmp_path / "t", n=2))
    q = b["acquisition"]
    assert q["repetition_time"] is None and q["diffusion_gradient_orientation"] is None


def test_differing_acquisition_parameters_raise(tmp_path):
    f = stack(tmp_path / "s", n=3, per_file=lambda k: {"EchoTime": ds(10 + 10 * k)})
    with pytest.raises(ValueError, match="EchoTime"):
        native_read(f)


PUBLIC = ["MR_small.dcm", "MR_small_bigendian.dcm", "MR_small_implicit.dcm", "MR_small_padded.dcm"]


@pytest.mark.parametrize("name", PUBLIC)
def test_pydicom_conformance_files(name):
    """pydicom's bundled MR files (MIT): pixels bit-exact against pydicom plus the manual rescale,
    in-plane geometry against nibabel's single-file affine."""
    from pathlib import Path

    path = Path(pydicom.__file__).parent / "data" / "test_files" / name
    if not path.exists():
        pytest.skip(f"{name} is not bundled with this pydicom")
    arr, attrs = native_read(path)
    src = sources(path)[0]
    want = expected_pixels(src)
    want = want.astype(want.dtype.newbyteorder("="))
    assert arr.dtype == want.dtype and arr.tobytes() == want.tobytes()
    pytest.importorskip("nibabel")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        from nibabel.nicom.dicomwrappers import wrapper_from_file
    nib = wrapper_from_file(str(path)).affine
    assert np.abs(attrs["affine"][:3, [0, 1, 3]] - nib[:3, [0, 1, 3]]).max() <= 1e-6
    assert attrs["frame"] == "LPS"


def test_enhanced_mr_nibabel_cross_check(tmp_path):
    """nibabel's MultiframeWrapper agrees on frames stored in order. On frames stored out of
    order nibabel 5.4 indexes positions by order values and reports the wrong slice spacing
    (-6 mm for a 3 mm stack), so the per-voxel oracle above is the authority there."""
    pytest.importorskip("nibabel")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        from nibabel.nicom.dicomwrappers import wrapper_from_file

    f = enhanced(tmp_path / "e.dcm", frame_rescale=lambda k: (0.5 + k, -10.0 * k))
    arr, attrs = native_read(f)
    w = wrapper_from_file(str(f))
    vol = np.moveaxis(w.get_data(), -1, 0)
    # nibabel stacks along col x row, the opposite of row x col: its slice k is our N-1-k.
    flip = np.eye(4)
    flip[2, 2], flip[2, 3] = -1.0, len(vol) - 1
    assert np.abs(attrs["affine"] - w.affine @ flip).max() <= 1e-6
    np.testing.assert_array_equal(arr, vol[::-1])


def test_samples_per_pixel_above_one_raises(tmp_path):
    f = write(tmp_path / "a.dcm", np.zeros((4, 4), np.uint8), SamplesPerPixel=3)
    with pytest.raises(ValueError, match="SamplesPerPixel 3"):
        native_read(f)


def test_bytes_do_not_depend_on_the_thread_count(tmp_path):
    """The shared-samples multi-frame path and the per-file series path, at 1 and 4 threads."""
    import hashlib
    import os
    import subprocess
    import sys

    paths = [
        enhanced(tmp_path / "e.dcm", n=9, order=[4, 0, 8, 2, 6, 1, 7, 3, 5], shared_rescale=(2, 1)),
        stack(tmp_path / "s", n=9, instances=[9, 1, 8, 2, 7, 3, 6, 4, 5]),
    ]
    code = (
        "import hashlib, sys, spectramr_io as n\n"
        "for p in sys.argv[1:]:\n"
        "    a, m = n.read_dicom(p)\n"
        "    print(hashlib.sha256(a.tobytes() + m['affine'].tobytes()).hexdigest())\n"
    )
    digests = {}
    for threads in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": threads}
        out = subprocess.run(
            [sys.executable, "-c", code, *map(str, paths)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        digests[threads] = out.stdout.split()
    assert digests["1"] == digests["4"] and len(digests["1"]) == 2
    here = [native_read(p) for p in paths]
    assert digests["1"] == [
        hashlib.sha256(a.tobytes() + m["affine"].tobytes()).hexdigest() for a, m in here
    ]


def test_legacy_multiframe_has_no_per_frame_position(tmp_path):
    """Top-level IPP describes frame 0 only, so no slice axis is invented (the library reader
    builds one from SliceThickness)."""
    px = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    geo = {
        "ImageOrientationPatient": [ds(v) for v in (1, 0, 0, 0, 1, 0)],
        "ImagePositionPatient": [ds(0), ds(0), ds(0)],
        "PixelSpacing": [ds(0.5), ds(0.6)],
        "SliceThickness": ds(2),
    }
    arr, attrs = native_read(write(tmp_path / "mf.dcm", px, **geo))
    np.testing.assert_array_equal(arr, px)
    assert attrs["affine"] is None and attrs["spacing"] == (0.5, 0.6, None)


def test_pixel_spacing_without_position_keeps_the_in_plane_spacing(tmp_path):
    f = write(tmp_path / "a.dcm", np.zeros((3, 3), np.uint16), PixelSpacing=[ds(0.5), ds(0.6)])
    _, attrs = native_read(f)
    assert attrs["affine"] is None and attrs["spacing"] == (0.5, 0.6, None)


def test_a_folder_of_multiframe_files_raises(tmp_path):
    (tmp_path / "s").mkdir()
    for k in range(2):
        write(tmp_path / "s" / f"{k}.dcm", np.zeros((2, 3, 3), np.uint16), instance=k + 1)
    with pytest.raises(ValueError, match="multi-frame files"):
        native_read(tmp_path / "s")


def test_duplicate_instance_number_is_no_error_when_positions_order(tmp_path):
    f = stack(tmp_path / "s", n=4, instances=[1, 2, 2, 3])
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))


def test_missing_high_bit_raises(tmp_path):
    f = write(tmp_path / "a.dcm", np.zeros((3, 3), np.uint16))
    d = pydicom.dcmread(f)
    del d.HighBit
    d.save_as(f)
    with pytest.raises(ValueError, match="HighBit absent"):
        native_read(f)
