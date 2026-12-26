"""Siemens mosaics: the picture is cut into its slices, placed by the CSA header, or refused.

No real mosaic was at hand; the files are synthetic, and the affine is compared with nibabel's.
"""

import struct

import numpy as np
import pytest
from spectramr_io import _native
from spectramr_io.testing.dicom import ds, rotation, write

pydicom = pytest.importorskip("pydicom")

TILE, COUNT = (6, 4), 7


def csa2(**tags):
    """A CSA2 header (nibabel, "Siemens format DICOM with CSA header")."""
    out = b"SV10\4\3\2\1" + struct.pack("<II", len(tags), 77)
    for name, items in tags.items():
        out += name.encode().ljust(64, b"\0")
        vr = {"Acq": b"SH", "Num": b"US"}.get(name[:3], b"FD")
        out += struct.pack("<i4siii", len(items), vr, 4, len(items), 77)
        for item in items:
            text = str(item).encode()
            out += struct.pack("<4i", len(text), len(text), 77, len(text))
            out += text + b"\0" * (-len(text) % 4)
    return out


def mosaic(path, *, seed=3, spacing=2.5, count=COUNT, **tags):
    rot = rotation(seed)
    normal = np.cross(rot[0], rot[1])
    grid = int(np.ceil(np.sqrt(count)))
    px = np.random.default_rng(seed).integers(1, 4000, (count, *TILE)).astype(np.uint16)
    picture = np.zeros((grid * TILE[0], grid * TILE[1]), np.uint16)
    for k in range(count):
        r, c = divmod(k, grid)
        picture[r * TILE[0] : (r + 1) * TILE[0], c * TILE[1] : (c + 1) * TILE[1]] = px[k]
    write(
        path,
        picture,
        instance=1,
        ImageType=["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
        ImageOrientationPatient=[ds(v) for v in (*rot[0], *rot[1])],
        ImagePositionPatient=[ds(v) for v in (-100.0, 20.0, 3.0)],
        PixelSpacing=[ds(1.5), ds(2.0)],
        SliceThickness=ds(2.0),
        **({"SpacingBetweenSlices": ds(spacing)} if spacing else {}),
    )
    d = pydicom.dcmread(path)
    d.private_block(0x0019, "SIEMENS MR HEADER", create=True).add_new(0x0A, "US", count)
    header = {"NumberOfImagesInMosaic": [count], "SliceNormalVector": list(normal), **tags}
    # nibabel takes a file for a mosaic only when it also has this tag.
    header["AcquisitionMatrixText"] = ["6*4"]
    header = {k: v for k, v in header.items() if v is not None}
    d.private_block(0x0029, "SIEMENS CSA HEADER", create=True).add_new(0x10, "OB", csa2(**header))
    d.save_as(path)
    return px


@pytest.mark.parametrize("count", [1, 4, 7, 9])
def test_tiles_become_slices_and_the_affine_is_nibabels(tmp_path, count):
    px = mosaic(tmp_path / "m.dcm", count=count)
    array, attrs = _native.read_dicom(tmp_path / "m.dcm")
    np.testing.assert_array_equal(array.reshape(count, *TILE), px)
    if count == 1:
        return
    np.testing.assert_array_equal(
        _native.read_dicom(tmp_path / "m.dcm", selector=(5 % count,))[0], px[5 % count]
    )
    wrapper = pytest.importorskip("nibabel.nicom.dicomwrappers").wrapper_from_file(
        tmp_path / "m.dcm"
    )
    assert wrapper.is_mosaic
    np.testing.assert_allclose(attrs["affine"], wrapper.affine, atol=1e-6)
    np.testing.assert_array_equal(np.moveaxis(array, 0, 2), wrapper.get_unscaled_data())


def test_a_series_of_mosaics_is_a_time_series(tmp_path):
    folder = tmp_path / "s"
    folder.mkdir()
    for k in range(3):
        mosaic(folder / f"{k}.dcm")
        d = pydicom.dcmread(folder / f"{k}.dcm")
        d.InstanceNumber = d.AcquisitionNumber = k + 1
        d.PixelData = np.full((d.Rows, d.Columns), k, np.uint16).tobytes()
        d.save_as(folder / f"{k}.dcm")
    got = _native.read_dicom_volumes(folder)
    assert list(got) == ["t1", "t2", "t3"]
    for k, (array, _) in enumerate(got.values()):
        assert array.shape == (COUNT, *TILE) and (array == k).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"SliceNormalVector": None}, "SliceNormalVector"),
        ({"SliceNormalVector": [0, 0, 0]}, "SliceNormalVector"),
        ({"ProtocolSliceNumber": [1]}, "reversed"),
        ({"spacing": None}, "SpacingBetweenSlices"),
    ],
)
def test_a_mosaic_without_a_known_layout_is_refused(tmp_path, change, message):
    mosaic(tmp_path / "m.dcm", **change)
    with pytest.raises(ValueError, match=rf"MOSAIC.*{message}|NumberOfImagesInMosaic.*{message}"):
        _native.read_dicom(tmp_path / "m.dcm")
